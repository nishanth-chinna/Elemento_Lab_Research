print('Started')

import argparse
import json
import os
import sys

def lr_to_tag(value):
    """Canonical compact directory tag for a learning rate. Python's float repr writes 1e-05
    and 0.0001 while the runs are named 1e-5 and 1e-4, so the tag is derived from the parsed
    float rather than the string as typed: --lr 1e-5, 1e-05 and 0.00001 then all land in ONE
    directory instead of silently forking the grid into three.
    """
    mantissa, exponent = f"{float(value):e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


# Run-specific parameters, passed on the command line so one submit script drives the grid:
#   python perturbation_predict_GSE119450.py --condition nostim --lr 1e-5 [--scgenept]
# Conditions map to the GEARS datasets under data/GSE119450/ -- full (52,236 cells, stim and
# unstim combined), stim (29,645), nostim (22,591, the closest analogue to the CD4 "rest"
# domain, and needing its GEARS dataset built first).
ap = argparse.ArgumentParser(description="Score perturbation predictions on CD8 LUAD.")
ap.add_argument("--condition", default="nostim", choices=["full", "stim", "nostim"],
                help="which GSE119450 subset the model was trained on")
ap.add_argument("--lr", default="1e-5",
                help="learning rate of the fine-tuned model to load. Must be spelled the "
                     "same way it was passed to the fine-tune script, since it is part of "
                     "the directory name.")
ap.add_argument("--run-tag", default="",
                help="suffix for the run directory, used to score a separately trained copy "
                     "of a config without touching the original. Applies to BOTH the model "
                     "that is loaded and the results that are written.")
ap.add_argument("--scgenept", action="store_true",
                help="load the scGenePT model instead of plain scGPT")
ap.add_argument("--pretrained", action="store_true",
                help="score the un-fine-tuned base model instead of a fine-tuned one. "
                     "--lr is ignored. Writes to a separate *_pretrained_* directory.")
args = ap.parse_args()

# Canonicalised the same way the fine-tune script does, so this resolves to the directory
# that run created no matter which spelling of the learning rate was used for either.
try:
    float(args.lr)
except ValueError:
    ap.error(f"--lr must be a number, got {args.lr!r}")
lr_tag         = lr_to_tag(args.lr)
condition      = args.condition
using_scGenePT = args.scgenept
use_pretrained = args.pretrained
# Fast end-to-end validation: score only a few perturbations per split instead of all ~300,
# writing to a separate *_SMOKETEST directory. Set back to False for the production run.
SMOKE_TEST        = False
SMOKE_N_PER_SPLIT = 2
import time
import copy
from pathlib import Path
from typing import List, Dict, Optional
import warnings
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # required for deterministic cuBLAS matmuls
home = '/home/fs01/nic4030/.local/lib/python3.11/site-packages'
base = '/opt/ohpc/pub/software/anaconda3/2023.09-0/lib/python3.11/site-packages'
conda_env = '/athena/cayuga_0014/scratch/nic4030/scgpt_conda/lib/python3.11/site-packages'
if base in sys.path: sys.path.remove(base)
if home in sys.path: sys.path.remove(home)
if conda_env not in sys.path: sys.path.append(conda_env)
sys.path.append(home)
sys.path.append(base)

if using_scGenePT:
    scgenept_path = '/athena/cayuga_0014/scratch/nic4030/scGenePT'
    if scgenept_path not in sys.path:
        sys.path.insert(0, scgenept_path)
    # Deliberately not hoisted to the top: these are conditional on --scgenept, so a
    # plain scGPT run would import a package it does not need and fail outright where
    # the scGenePT checkout is absent. They also depend on the sys.path.insert two
    # lines above, which has not run yet at module scope.
    from models.scGenePT import scGenePT
    from utils.data_loading import initialize_go_embeddings, get_embs_to_include

import scanpy as sc
import torch
import numpy as np
from scipy.stats import mannwhitneyu
from torch import nn
from torchtext.vocab import Vocab, build_vocab_from_iterator
from torchtext._torchtext import Vocab as VocabPybind
from torch_geometric.loader import DataLoader
from gears import PertData
from gears.utils import create_cell_graph_for_prediction
import scgpt as scg
from scgpt.model import TransformerGenerator
from scgpt.loss import masked_mse_loss, masked_relative_error
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils import set_seed, map_raw_id_to_vocab_id

matplotlib.rcParams["savefig.transparent"] = False
warnings.filterwarnings("ignore")
set_seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

# =============================================================================
# CONFIGURATION, edit paths here
# =============================================================================
# Flat one-directory-per-run layout, matching the marson2025 (CD4) scripts, so a single
# evaluate_runs.py invocation can sweep both datasets. Replaces the old nested
# GSE119450_results/{arch}_{cond}/... convention.
arch_tag = "scgenept_" if using_scGenePT else ""
GEARS_DATASET = {"full": "gse119450", "stim": "gse119450_stim",
                 "nostim": "gse119450_nostim"}[condition]

# Suffix for the run directory. Finetune and predict share one directory per config, so a
# reproducibility re-run needs its own; the tag has to reach the model path as well as the
# output path, or predict would score the original weights and write them somewhere new.
run_suffix = ""
if args.run_tag:
    if not args.run_tag.replace("_", "").replace("-", "").isalnum():
        sys.exit(f"--run-tag must be alphanumeric with - or _ (got '{args.run_tag}')")
    run_suffix = f"_{args.run_tag}"

FINETUNED_MODEL_DIR  = Path(f"../../../results/GSE119450_{condition}_{arch_tag}perturbation_results_{lr_tag}{run_suffix}/models")
PRETRAINED_MODEL_DIR = Path("../../../scGPT_human")
GEARS_DATA_DIR       = Path("../../../data/GSE119450/")
CD8_LUAD_H5AD        = Path("../../../data/CD8_LUAD_data/CD8_raw_data.h5ad")
if use_pretrained:
    SAVE_DIR = Path(os.getcwd()) / f"../../../results/GSE119450_{condition}_{arch_tag}pretrained_perturbation_results{run_suffix}"
else:
    SAVE_DIR = Path(os.getcwd()) / f"../../../results/GSE119450_{condition}_{arch_tag}perturbation_results_{lr_tag}{run_suffix}"
if SMOKE_TEST:
    # Never write smoke-test output into a real results directory.
    SAVE_DIR = SAVE_DIR.parent / (SAVE_DIR.name + "_SMOKETEST")

pad_token          = "<pad>"
special_tokens     = [pad_token, "<cls>", "<eoc>"]
pad_value          = 0
pert_pad_id        = 2
include_zero_gene  = "all"
eval_batch_size    = 32
amp                = True
dropout            = 0.2
use_fast_transformer = False  # must match the finetune script for correct weight loading
MLM, CLS, CCE, MVC, ECS = True, False, False, False, False
cell_emb_style     = "cls"
mvc_decoder_style  = "inner product, detach"

# =============================================================================
# SIGNATURE GENE LISTS
# =============================================================================
cytotoxicity_signature = ["PRF1", "GNLY", "NKG7", "GZMB", "GZMH", "CTSW", "CST7"]
exhaustion_signature   = ["PDCD1", "HAVCR2", "LAG3", "TIGIT", "CTLA4",
                           "ENTPD1", "TOX", "CXCL13", "LAYN"]

# Reduced gene space written per cell for optimal transport. Union of the CD4 and CD8
# signature panels, spelled out as a literal in both predict scripts so the two write the
# same columns in the same order and a transported matrix from either side is directly
# comparable. CD8-only LAYN is kept on the CD4 side and the CD4-only panels on the CD8 side.
TRANSPORT_GENES = [
    "PRF1", "GNLY", "NKG7", "GZMB", "GZMA", "GZMH", "CST7", "CTSW", "IFNG",
    "IL7R", "CXCR3", "TBX21", "TNF", "CCL3", "CCL4", "GZMK", "CD40LG",
    "PDCD1", "CXCL13", "TOX", "CTLA4", "TIGIT", "HAVCR2", "LAG3", "ENTPD1",
    "TNFRSF9", "RGS1", "RGS2", "DUSP4", "BTLA", "CD200", "IL21",
    "CCR7", "TCF7", "LEF1", "SELL", "LTB",
    "FOXP3", "IL2RA", "IKZF2", "TNFRSF18",
    "LAYN",
]


# Reference regulators scored in every run regardless of whether the screen targeted them,
# so direction-of-change accuracy is measured on the same gene set across conditions. Mirrors
# PRIORITY_GENES in preprocess_GSE119450.py minus the two housekeeping baselines, which are
# references rather than candidates.
candidate_genes = [
    # Checkpoints and exhaustion transcription factors
    "PDCD1", "CTLA4", "LAG3", "TIGIT", "HAVCR2", "ENTPD1", "TOX", "TOX2",
    "NR4A1", "NR4A2", "NR4A3", "PRDM1", "BATF", "IRF4", "TCF7",
    # Brakes on effector function, KO expected to improve it
    "SOCS1", "PTPN2", "PTPN22", "DGKA", "DGKZ", "CD5", "MEF2D",
    "TNFAIP3", "CBLB", "RASA2", "TCEB2", "ELOB", "CUL5", "UBASH3A", "ZC3H12A",
    "ARID1A", "MED12", "TMEM222", "RNF20", "TET2", "SUV39H1", "FLI1",
    # Required for TCR signalling, costimulation, NF-kB, cytokine response, memory
    "ZAP70", "LAT", "VAV1", "RHOH", "ITK", "PLCG1", "GRAP2", "CD247", "LCK", "LCP2",
    "CD28", "ICOS", "CARD11", "BCL10", "MALT1", "RELA",
    "IL2RB", "IL2RG", "JAK1", "JAK3", "STAT5B", "MYB",
    # Screened here but absent from the v1 candidate list, so direction accuracy ignored 6 of
    # the 20 perturbations the screen targeted. preprocess retains perturbed genes via
    # isin(pert_genes) regardless, so adding them needs no re-preprocessing.
    "BTLA", "C10orf54", "CD3D", "TNFRSF9", ]
candidate_genes = list(dict.fromkeys(candidate_genes))
candidate_perts = [f"{g}+ctrl" for g in candidate_genes]

N_RANDOM_EXTERNAL = 250   # number of genes to randomly sample from pert_data gene space
RANDOM_SEED       = 42    # seed for reproducibility

# =============================================================================
# OUTPUT DIRECTORIES
# =============================================================================
plots_save_dir                = SAVE_DIR / "CD8_LUAD/plots"
signature_pert_results_save_dir = SAVE_DIR / "CD8_LUAD/signature_pert_results"
for d in [plots_save_dir, signature_pert_results_save_dir]:
    d.mkdir(parents=True, exist_ok=True)

gse_plots_save_dir                  = SAVE_DIR / "GSE119450_ctrl/plots"
gse_signature_pert_results_save_dir = SAVE_DIR / "GSE119450_ctrl/signature_pert_results"
for d in [gse_plots_save_dir, gse_signature_pert_results_save_dir]:
    d.mkdir(parents=True, exist_ok=True)

logger = scg.logger
scg.utils.add_file_handler(logger, SAVE_DIR / "run_LUAD_scoring.log")
logger.info(f"Running on {time.strftime('%Y-%m-%d %H:%M:%S')}")
logger.info(f"Saving to: {SAVE_DIR}")

# =============================================================================
# 1. LOAD GEARS PERT_DATA
# =============================================================================
logger.info("Loading GSE119450 pert_data...")
pert_data = PertData(str(GEARS_DATA_DIR))
pert_data.load(data_path=str(GEARS_DATA_DIR / GEARS_DATASET))
pert_data.prepare_split(split="simulation", seed=1)
pert_data.get_dataloader(batch_size=32, test_batch_size=eval_batch_size)

pert_gene_list = pert_data.gene_names.values.tolist()
n_pert_genes   = len(pert_gene_list)
gene2idx       = {gene: idx for idx, gene in enumerate(pert_gene_list)}
logger.info(f"pert_gene_list length: {n_pert_genes}")

# =============================================================================
# 2. LOAD CD8 LUAD CONTROL DATA
# =============================================================================
logger.info("Loading CD8 LUAD control data...")
CD8_ctrl_adata = sc.read_h5ad(CD8_LUAD_H5AD)
CD8_ctrl_adata.var['gene_name'] = CD8_ctrl_adata.var_names
logger.info(f"CD8 LUAD adata before filtering: {CD8_ctrl_adata.shape}")
sc.pp.filter_cells(CD8_ctrl_adata, min_genes=200)
sc.pp.filter_genes(CD8_ctrl_adata, min_cells=3)
sc.pp.normalize_total(CD8_ctrl_adata, target_sum=1e4)
sc.pp.log1p(CD8_ctrl_adata)

sig_genes   = cytotoxicity_signature + exhaustion_signature
genes_to_keep = [g for g in pert_gene_list if g in CD8_ctrl_adata.var["gene_name"].tolist()]
CD8_ctrl_adata = CD8_ctrl_adata[:, CD8_ctrl_adata.var["gene_name"].isin(genes_to_keep)].copy()
logger.info(f"CD8 LUAD adata after gene filter: {CD8_ctrl_adata.shape}")

avail = set(CD8_ctrl_adata.var["gene_name"].tolist())
logger.info(f"Sig genes present : {[g for g in sig_genes if g in avail]}")
logger.info(f"Sig genes missing : {[g for g in sig_genes if g not in avail]}")

# Print exact cell type names for reference
if 'cell_type' in CD8_ctrl_adata.obs.columns:
    logger.info(f"Cell types:\n{CD8_ctrl_adata.obs['cell_type'].value_counts().to_string()}")

# Align CD8 data to pert_data gene space
ctrl_var_names  = CD8_ctrl_adata.var["gene_name"].tolist()
ctrl_gene_to_idx = {g: i for i, g in enumerate(ctrl_var_names)}
common_genes    = [g for g in pert_gene_list if g in ctrl_gene_to_idx]
ctrl_indices    = [ctrl_gene_to_idx[g] for g in common_genes]
CD8_ctrl_aligned_full = CD8_ctrl_adata[:, ctrl_indices].copy()
logger.info(f"CD8 shape before alignment: {CD8_ctrl_adata.shape} | "
            f"Aligned CD8 shape: {CD8_ctrl_aligned_full.shape} | "
            f"Genes matched: {len(common_genes)}/{n_pert_genes}")

# Deliberately over ALL aligned control cells, not the fixed pool. It feeds the fill value
# for genes missing from LUAD, the ctrl_mean CSV column and the "raw" signature baseline, all
# of which want the lowest-variance estimate. Pairing it to the pool would help only the
# baseline, which is a per-group constant and never changes a ranking. Use REEP5/EMC7 for
# paired comparisons.
CD8_ctrl_df = CD8_ctrl_adata.to_df()
CD8_ctrl_df.columns = CD8_ctrl_adata.var["gene_name"].tolist()
ctrl_mean_pert_space = np.zeros(n_pert_genes, dtype=np.float32)
for i, gene in enumerate(pert_gene_list):
    if gene in CD8_ctrl_df.columns:
        ctrl_mean_pert_space[i] = CD8_ctrl_df[gene].mean()
logger.info(f"ctrl_mean_pert_space: shape={ctrl_mean_pert_space.shape}, "
            f"non-zero={np.count_nonzero(ctrl_mean_pert_space)}/{n_pert_genes}")

# =============================================================================
# 2b. PREPARE GSE119450 CONTROL CELLS (in-distribution)
# =============================================================================
logger.info("Preparing GSE119450 control cells (in-distribution)...")
gse_ctrl_mask_global      = pert_data.adata.obs['condition'] == 'ctrl'
GSE119450_ctrl_adata_full = pert_data.adata[gse_ctrl_mask_global].copy()
if 'gene_name' not in GSE119450_ctrl_adata_full.var.columns:
    GSE119450_ctrl_adata_full.var['gene_name'] = GSE119450_ctrl_adata_full.var_names
logger.info(f"GSE119450 ctrl cells: {GSE119450_ctrl_adata_full.n_obs}, genes: {GSE119450_ctrl_adata_full.n_vars}")
gse_ctrl_df_global         = GSE119450_ctrl_adata_full.to_df()
gse_ctrl_df_global.columns = GSE119450_ctrl_adata_full.var['gene_name'].tolist()
gse_ctrl_mean_global       = np.zeros(n_pert_genes, dtype=np.float32)
for i, gene in enumerate(pert_gene_list):
    if gene in gse_ctrl_df_global.columns:
        gse_ctrl_mean_global[i] = gse_ctrl_df_global[gene].mean()
logger.info(f"gse_ctrl_mean_global: non-zero={np.count_nonzero(gse_ctrl_mean_global)}/{n_pert_genes}")

# Cell type stratification groups
# NOTE: cell type strings must exactly match CD8_ctrl_adata.obs['cell_type'].
# If the run fails with KeyError, check the cell type names logged above and update.
CELL_TYPE_GROUPS = {
    "exhausted":  ["CD8.8: exhausted CD8"],
    "cytotoxic":  ["CD8.3: cytotoxic (FGFBP2 high)", "CD8.5: cytotoxic (GNLY high)"],
    #"naive_tcm":  ["CD8.2: CD8 na\"ive/TCM"],
    #"nkt":        ["CD8.7: NKT"],
    #"mem_eff chemokine": ["CD8.6: CD8 mem/eff chemokine (CCL4L2 high)", "CD8.10: CD8 mem/eff chemokine (CCL4 high)", "CD8.11: CD8 mem/eff chemokine (CCL3 high)"],
    "all":        None,   # use all cells
}

# =============================================================================
# 3. LOAD MODEL
# =============================================================================
logger.info("Loading model...")
model_config_file = PRETRAINED_MODEL_DIR / "args.json"
# args.json and vocab.json always come from the pretrained release; only the weights differ.
model_file        = (PRETRAINED_MODEL_DIR if use_pretrained else FINETUNED_MODEL_DIR) / "best_model.pt"
if use_pretrained:
    logger.info(f"PRETRAINED BASELINE: scoring the un-fine-tuned base model. --lr ({lr_tag}) is ignored.")
    if using_scGenePT:
        logger.warning("scGenePT + --pretrained: the GO-embedding layers are randomly "
                       "initialised, since the scGPT release contains no weights for them.")
else:
    logger.info(f"Fine-tuned model, condition={condition}, lr={lr_tag}")
if not model_file.exists():
    raise FileNotFoundError(f"No model checkpoint at {model_file}")
vocab_file        = PRETRAINED_MODEL_DIR / "vocab.json"

vocab = GeneVocab.from_file(vocab_file)
for s in special_tokens:
    if s not in vocab:
        vocab.append_token(s)

pert_data.adata.var["id_in_vocab"] = [
    1 if gene in vocab else -1 for gene in pert_data.adata.var["gene_name"]
]
gene_ids_in_vocab = np.array(pert_data.adata.var["id_in_vocab"])
logger.info(f"Vocab match: {np.sum(gene_ids_in_vocab >= 0)}/{len(gene_ids_in_vocab)} "
            f"genes in vocab of size {len(vocab)}")

genes    = pert_data.adata.var["gene_name"].tolist()
gene_ids = np.array([vocab[g] if g in vocab else vocab[pad_token] for g in genes], dtype=int)

with open(model_config_file, "r") as f:
    model_configs = json.load(f)
logger.info(
        f"Resume model from {model_file}, the model args will override the "
        f"config {model_config_file}."
)

embsize      = model_configs["embsize"]
nhead        = model_configs["nheads"]
d_hid        = model_configs["d_hid"]
nlayers      = model_configs["nlayers"]
n_layers_cls = model_configs["n_layers_cls"]
n_genes = len(genes)
ntokens      = len(vocab)

if using_scGenePT:
    models_dir = "/athena/cayuga_0014/scratch/nic4030/scGenePT/models/"
    model_type = "scgenept_go_c_gpt_concat"  # GO Cellular Component, concatenation mode

    dataset_genes = pert_data.adata.var["gene_name"].tolist()
    embs_to_include = get_embs_to_include(model_type)
    go_embs, go_emb_type, go_emb_dim, found_genes_go = initialize_go_embeddings(
        embs_to_include, dataset_genes, vocab, model_type, models_dir
    )
    logger.info(f"GO-C embedding coverage: {len(found_genes_go)}/{len(dataset_genes)} genes "
                f"({100*len(found_genes_go)/len(dataset_genes):.1f}%)")

    model = scGenePT(
        ntoken=ntokens, d_model=embsize, nhead=nhead, d_hid=d_hid, nlayers=nlayers,
        nlayers_cls=n_layers_cls, n_cls=1, vocab=vocab, n_perturbagens=2, dropout=dropout,
        pad_token=pad_token, pad_value=pad_value, pert_pad_id=pert_pad_id,
        use_fast_transformer=use_fast_transformer, embs_to_include=embs_to_include,
        genept_embs=None, genept_emb_type=None, genept_emb_size=None,
        go_embs_to_include=go_embs, go_emb_type=go_emb_type, go_emb_size=go_emb_dim,
    )
else:
    model = TransformerGenerator(
        ntokens, embsize, nhead, d_hid, nlayers,
        nlayers_cls=n_layers_cls, n_cls=1, vocab=vocab,
        dropout=dropout, pad_token=pad_token, pad_value=pad_value,
        pert_pad_id=pert_pad_id, do_mvc=MVC,
        cell_emb_style=cell_emb_style, mvc_decoder_style=mvc_decoder_style,
        use_fast_transformer=use_fast_transformer,
    )

def reconcile_qkv_naming(pretrained_dict, model_dict):
    """
    scGPT_human stores attention QKV as 'Wqkv.*'; standard nn.MultiheadAttention
    uses 'in_proj_*'. Without reconciling, every layer's query/key/value input
    projection silently fails the key match and does NOT load.
    """
    model_has_wqkv = any("Wqkv" in k for k in model_dict)
    ckpt_has_wqkv = any("Wqkv" in k for k in pretrained_dict)
    if ckpt_has_wqkv and not model_has_wqkv:
        pretrained_dict = {k.replace("Wqkv.", "in_proj_"): v for k, v in pretrained_dict.items()}
    elif model_has_wqkv and not ckpt_has_wqkv:
        pretrained_dict = {k.replace("in_proj_", "Wqkv."): v for k, v in pretrained_dict.items()}
    return pretrained_dict


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
try:
    model.load_state_dict(torch.load(model_file, map_location=device))
    logger.info(f"Loaded all model params from {model_file}")
except Exception:
    # Fine-tuned checkpoints match this model exactly and take the strict path above.
    # --pretrained loads scGPT_human, which names attention QKV 'Wqkv.*' where this model
    # (use_fast_transformer=False) uses 'in_proj_*'. Unreconciled, all 24 attention tensors fail
    # the `k in model_dict` filter and the pretrained baseline runs on random attention.
    model_dict      = model.state_dict()
    pretrained_dict = torch.load(model_file, map_location=device)
    pretrained_dict = reconcile_qkv_naming(pretrained_dict, model_dict)  # BEFORE the filter
    pretrained_dict = {k: v for k, v in pretrained_dict.items()
                       if k in model_dict and v.shape == model_dict[k].shape}
    assert any(("in_proj" in k) or ("Wqkv" in k) for k in pretrained_dict), \
        "Attention QKV weights did NOT load, checkpoint/model naming mismatch not resolved"
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict, strict=False)  # strict=False: scGenePT GO layers are new
    logger.info(f"Loaded {len(pretrained_dict)} tensors from {model_file} "
                f"(partial load; GO layers stay randomly initialised under scGenePT)")

model.to(device)
model.eval()

# =============================================================================
# 4. PREDICT FUNCTION
# NOTE: reads the module-level CD8_ctrl_pool / GSE_ctrl_pool, which are redrawn per group
# =============================================================================
def fixed_cell_sample(adata, pool_size: int, seed: int = RANDOM_SEED, label: str = ""):
    """Draw a fixed, duplicate-free control-cell pool. gears'
    create_cell_graph_dataset_for_prediction samples WITH replacement and redraws on every
    call, so the REEP5/EMC7 baselines and each perturbation would see different cells and
    sampling noise would add to every delta instead of cancelling; drawing once and reusing
    makes the comparison paired. Sampling without replacement also means a pool of n is
    really n distinct cells, where the gears default yields only ~63% unique.
    """
    n = adata.n_obs
    k = min(pool_size, n)
    idx = np.sort(np.random.default_rng(seed).choice(n, size=k, replace=False))
    logger.info(f"Fixed ctrl pool{' [' + label + ']' if label else ''}: "
                f"{k} distinct cells drawn from {n} (seed={seed})")
    return adata[idx].copy()


def cell_graphs_for(pert_gene, ctrl_adata, gene_names, device):
    """Cell graphs for every cell in ctrl_adata, in order. Deterministic counterpart to
    create_cell_graph_dataset_for_prediction: the pool is already fixed by fixed_cell_sample,
    so this consumes all of it rather than resampling.
    """
    gene_arr = np.array(gene_names)
    pert_idx = [int(np.where(gene_arr == p)[0][0]) for p in pert_gene]
    X = ctrl_adata.X
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    return [create_cell_graph_for_prediction(x, pert_idx, pert_gene).to(device) for x in X]


CD8_ctrl_aligned = CD8_ctrl_aligned_full   # default; overridden in the stratification loop
# Pools are drawn once and reused by every prediction so all deltas are paired. CD8_ctrl_pool
# is redrawn per cell-type group inside the stratification loop.
CD8_ctrl_pool = fixed_cell_sample(CD8_ctrl_aligned_full, 1000, label="CD8 LUAD (all)")
GSE_ctrl_pool = fixed_cell_sample(GSE119450_ctrl_adata_full, 1000, label="GSE119450 ctrl")

def predict_luad(pert_key: str) -> Optional[np.ndarray]:
    """Run model.pred_perturb for a single perturbation using the fixed CD8_ctrl_pool. The pool
    is drawn once per group so all perturbations and the REEP5/EMC7 baselines share the same
    cells; returns mean predicted expression in pert_data gene space, or None.
    """
    aligned_gene_list = CD8_ctrl_pool.var['gene_name'].tolist()
    pert_gene_only    = [pert_key.split('+')[0]]

    for g in pert_gene_only:
        if g not in aligned_gene_list:
            logger.warning(f"  '{g}' not in aligned gene list, skipping {pert_key}")
            return None

    # Vocab IDs for the aligned gene subset, must match the dataset gene space
    aligned_gene_ids = np.array(
        [vocab[g] if g in vocab else vocab[pad_token] for g in aligned_gene_list], dtype=int
    )

    try:
        dataset = cell_graphs_for(pert_gene_only, CD8_ctrl_pool, aligned_gene_list, device)
    except Exception as e:
        logger.warning(f"  cell graph construction failed for {pert_key}: {e}")
        return None

    loader = DataLoader(dataset, batch_size=eval_batch_size, shuffle=False)
    preds  = []
    with torch.no_grad():
        for batch_data in loader:
            batch_data.to(device)
            p = model.pred_perturb(batch_data, include_zero_gene,
                                   gene_ids=aligned_gene_ids, amp=amp)
            preds.append(p.cpu().numpy())

    if len(preds) == 0:
        return None

    cells = np.concatenate(preds, axis=0)          # (n_pool_cells, n_out_genes)
    raw_pred = cells.mean(axis=0)

    # Keep the per-CELL panel scores before the pool is averaged away. Mean-based scores
    # collapse the pool first, so a shift carried by a few cells looks like one the whole pool
    # made; d and AUC need the spread. Panel means rather than expression keeps this at
    # n_cells x n_panels floats.
    cell_panel_cache[pert_key] = cell_panel_scores(cells, pert_key.split("+")[0])
    cell_raw_cache[pert_key] = cells.astype(np.float32)
    if pert_key in ("REEP5+ctrl", "EMC7+ctrl"):
        # Keep the RAW per-cell matrix for the neutral baselines: Cohen's d needs a control
        # distribution on the same footing as the perturbed one, both model predictions on the same
        # pool. Against OBSERVED control cells it measures the model's smoothing instead, putting
        # all 538 perturbations at d +1.70..+2.83. Raw rather than panel scores, because
        # leave-one-out drops a different gene per comparison.
        baseline_cells[pert_key] = cells

    if raw_pred.shape[0] == len(common_genes):
        pred_full = ctrl_mean_pert_space.copy()
        for i, gene in enumerate(common_genes):
            pred_full[gene2idx[gene]] = raw_pred[i]
        return pred_full
    elif raw_pred.shape[0] == n_pert_genes:
        return raw_pred
    else:
        logger.warning(f"  Unexpected pred shape {raw_pred.shape} for {pert_key}")
        return None

def predict_gse(pert_key: str) -> Optional[np.ndarray]:
    """Run model.pred_perturb using the fixed GSE119450 ctrl pool (in-distribution). That pool
    is already in pert_data gene space, so output is always shape (n_pert_genes,) with no
    partial-vector remapping needed.
    """
    gse_gene_list  = GSE_ctrl_pool.var['gene_name'].tolist()
    pert_gene_only = [pert_key.split('+')[0]]
    for g in pert_gene_only:
        if g not in gse_gene_list:
            logger.warning(f"  '{g}' not in GSE119450 ctrl gene list, skipping {pert_key}")
            return None
    gse_gene_ids = np.array(
        [vocab[g] if g in vocab else vocab[pad_token] for g in gse_gene_list], dtype=int
    )
    try:
        dataset = cell_graphs_for(pert_gene_only, GSE_ctrl_pool, gse_gene_list, device)
    except Exception as e:
        logger.warning(f"  cell graph construction failed for {pert_key} (GSE): {e}")
        return None
    loader = DataLoader(dataset, batch_size=eval_batch_size, shuffle=False)
    preds  = []
    with torch.no_grad():
        for batch_data in loader:
            batch_data.to(device)
            p = model.pred_perturb(batch_data, include_zero_gene, gene_ids=gse_gene_ids, amp=amp)
            preds.append(p.cpu().numpy())
    if len(preds) == 0:
        return None
    cells = np.concatenate(preds, axis=0)          # (n_pool_cells, n_pert_genes)
    raw_pred = cells.mean(axis=0)
    if raw_pred.shape[0] == n_pert_genes:
        # Keep the pool in the reduced transport space. The mean is what scoring consumes,
        # but the individual cells are what optimal transport needs and the only thing a
        # run produces that cannot be recovered without another full prediction pass.
        transport_cells_cache[pert_key] = transport_slice(cells)
        return raw_pred
    else:
        logger.warning(f"  Unexpected GSE pred shape {raw_pred.shape} for {pert_key}")
        return None

# =============================================================================
# 5. SIGNATURE SCORING HELPERS
# =============================================================================
def get_sig_indices(gene_list):
    return [gene2idx[g] for g in gene_list if g in gene2idx]

# Per-cell panel scores, filled by predict_luad and consumed by the Cohen's d / AUC
# scoring. Cleared per group, since the control pool is redrawn.
cell_panel_cache = {}
baseline_cells = {}      # raw per-cell predictions for REEP5+ctrl / EMC7+ctrl
cell_raw_cache = {}      # raw per-cell predictions for the perturbation being scored
transport_cells_cache = {}   # per-cell TRANSPORT_GENES predictions from predict_gse()
PANEL_ORDER = ["cyto", "exhaust"]
NET_PAIRS = [("cyto", "exhaust")]


def cell_panel_scores(cells, ko_gene=None):
    """(n_cells, 2) panel means for a matrix of per-cell predictions, leave-one-out applied.
    `cells` arrives in whatever space the model emitted (common_genes or pert space) and the
    signature indices are in pert space, so a common_genes matrix is scattered first -- the
    same mapping the mean goes through, applied per cell.
    """
    if cells.shape[1] == len(common_genes):
        full = np.tile(ctrl_mean_pert_space, (cells.shape[0], 1))
        for i, gene in enumerate(common_genes):
            full[:, gene2idx[gene]] = cells[:, i]
        cells = full
    drop = gene2idx.get(ko_gene) if ko_gene else None
    out = np.empty((cells.shape[0], len(PANEL_ORDER)), dtype=np.float32)
    for j, idx in enumerate((cyto_idx, exhaust_idx)):
        keep = loo_indices(idx, drop)
        out[:, j] = cells[:, keep].mean(axis=1) if keep else np.nan
    return out


def to_pert_space(cells):
    """Scatter a common_genes matrix into pert space; pass a pert-space one through."""
    if cells.shape[1] == len(common_genes):
        full = np.tile(ctrl_mean_pert_space, (cells.shape[0], 1))
        for i, gene in enumerate(common_genes):
            full[:, gene2idx[gene]] = cells[:, i]
        return full
    return cells


def transport_slice(cells, gene_names=None):
    """(n_cells, len(TRANSPORT_GENES)) slice of a per-cell matrix, in TRANSPORT_GENES order.
    `gene_names` names the columns of `cells`; without it the matrix is taken to be in pert
    space, or in common_genes, which to_pert_space scatters first. A gene the source does not
    carry stays NaN rather than 0, so a missing column cannot be read as a measured zero.
    """
    if gene_names is None:
        cells = to_pert_space(cells)
        col = gene2idx
    else:
        col = {g: i for i, g in enumerate(gene_names)}
    out = np.full((cells.shape[0], len(TRANSPORT_GENES)), np.nan, dtype=np.float32)
    for j, gene in enumerate(TRANSPORT_GENES):
        i = col.get(gene)
        if i is not None:
            out[:, j] = cells[:, i]
    return out


def genewise_effect_sizes(pert_cells_raw, ctrl_cells_raw, ko_gene=None):
    """Cohen's d per gene, averaged within a panel, then panels subtracted -- the z-score's
    construction one level down, with each gene's shift divided by that gene's spread ACROSS
    CELLS rather than across perturbations. Distinct from the panel-level d also reported
    here, which standardises the panel MEAN: averaging per-gene d gives every gene equal say,
    while d of the panel mean lets high-variance genes dominate. That is the same asymmetry
    that makes raw and z-score rankings correlate at only +0.10 within the exhaustion panel,
    raw tracking LAG3/TNFRSF9/HAVCR2 while z tracks BTLA/IL21/ENTPD1.
    """
    P, C = to_pert_space(pert_cells_raw), to_pert_space(ctrl_cells_raw)
    n1, n2 = P.shape[0], C.shape[0]
    drop = gene2idx.get(ko_gene) if ko_gene else None
    out, per_panel = {}, {}
    for name, idx in zip(PANEL_ORDER, (cyto_idx, exhaust_idx)):
        keep = loo_indices(idx, drop)
        if not keep:
            per_panel[name] = np.nan
            continue
        a, b = P[:, keep], C[:, keep]
        sp = np.sqrt(((n1 - 1) * a.var(0, ddof=1) + (n2 - 1) * b.var(0, ddof=1)) / (n1 + n2 - 2))
        dg = np.where(sp > 0, (a.mean(0) - b.mean(0)) / np.maximum(sp, 1e-12), np.nan)
        per_panel[name] = float(np.nanmean(dg))
        out[f"dg_{name}"] = round(per_panel[name], 6)
    for fav, unf in NET_PAIRS:
        if not np.isnan(per_panel.get(fav, np.nan)) and not np.isnan(per_panel.get(unf, np.nan)):
            out[f"dg_{fav}_minus_{unf}"] = round(per_panel[fav] - per_panel[unf], 6)
    return out


def effect_size_scores(pert_cells, ctrl_cells):
    """Cohen's d and AUC per panel and per net axis, from the per-cell distributions. d =
    (mean_pert - mean_ctrl) / pooled SD, standardised by how much CELLS vary so it does not
    depend on which other perturbations were scored -- unlike the cross-perturbation z, whose
    reference a few extremes inflate (in GSE119450_full_5e-6, SGTA/DUS1L/RPL26L1/CBX6/RELA
    supply 13-15% of the per-gene SD and push the median of everything else to -0.28 while
    the mean sits at 0 by construction, which is where the 82%-negative offset comes from).
    AUC = P(a perturbed cell scores above a control cell), rank-based so extreme cells cannot
    move it, 0.5 meaning no separation. Deliberately not a t-statistic: at 300 cells per side
    the standard error is tiny and everything reads as significant.
    """
    out = {}
    n1, n2 = len(pert_cells), len(ctrl_cells)

    def pair(a, b, tag):
        sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
        out[f"d_{tag}"] = round(float((a.mean() - b.mean()) / sp), 6) if sp > 0 else np.nan
        out[f"auc_{tag}"] = round(float(
            mannwhitneyu(a, b, alternative="two-sided").statistic / (n1 * n2)), 6)

    for j, name in enumerate(PANEL_ORDER):
        pair(pert_cells[:, j], ctrl_cells[:, j], name)
    for fav, unf in NET_PAIRS:
        i, k = PANEL_ORDER.index(fav), PANEL_ORDER.index(unf)
        pair(pert_cells[:, i] - pert_cells[:, k],
             ctrl_cells[:, i] - ctrl_cells[:, k], f"{fav}_minus_{unf}")
    return out


cyto_idx    = get_sig_indices(cytotoxicity_signature)
exhaust_idx = get_sig_indices(exhaustion_signature)
logger.info(f"Sig indices, cytotoxicity: {len(cyto_idx)}, exhaustion: {len(exhaust_idx)}")

# get_sig_indices silently drops any signature gene not in the scoring space (gene2idx),
# which shrinks a signature's mean without warning. Report per signature exactly which
# genes are missing so partial scores are never silent.
for sig_label, sig_gene_list in [("cytotoxicity", cytotoxicity_signature),
                                 ("exhaustion", exhaustion_signature)]:
    missing = [g for g in sig_gene_list if g not in gene2idx]
    if missing:
        logger.warning(f"Signature '{sig_label}': {len(missing)}/{len(sig_gene_list)} genes NOT in "
                       f"scoring space, dropped from scoring: {missing}")
    else:
        logger.info(f"Signature '{sig_label}': all {len(sig_gene_list)} genes present in scoring space")

def loo_indices(idx_list, drop_idx):
    """Signature indices with the perturbed gene's own index removed. A knockout correctly
    drives its target gene's predicted expression toward zero, so a gene sitting inside the
    signature being scored drags that signature's mean down for purely arithmetic reasons; in
    v1 this dominated the rankings, with exhaustion-panel genes (HAVCR2, BTLA, LAG3, ENTPD1)
    holding ranks 1-4 and TBX21 and IFNG pinned near last. Dropping the gene from its own
    signature removes the artefact and leaves the other ~500 perturbations untouched.
    """
    if drop_idx is None:
        return idx_list
    return [i for i in idx_list if i != drop_idx]


def score_prediction(
    pred_vec: np.ndarray,
    ctrl_vec: np.ndarray,
    pert_gene: Optional[str] = None,
) -> dict:
    """Signature scores for one prediction against a baseline expression vector. `ctrl_vec`
    is the baseline in pert_data gene space -- an REEP5/EMC7 knockout prediction, or the raw
    control mean -- passed as a vector rather than pre-reduced scalars so leave-one-out can
    drop the perturbed gene from BOTH sides of the delta; reducing only the prediction would
    leave the baseline computed over a different gene set and make the delta incoherent.
    """
    drop = gene2idx.get(pert_gene) if pert_gene else None
    cyto_i    = loo_indices(cyto_idx,    drop)
    exhaust_i = loo_indices(exhaust_idx, drop)

    cyto_score    = float(np.mean(pred_vec[cyto_i]))    if cyto_i    else np.nan
    exhaust_score = float(np.mean(pred_vec[exhaust_i])) if exhaust_i else np.nan
    ctrl_cyto     = float(np.mean(ctrl_vec[cyto_i]))    if cyto_i    else np.nan
    ctrl_exhaust  = float(np.mean(ctrl_vec[exhaust_i])) if exhaust_i else np.nan

    delta_cyto    = cyto_score    - ctrl_cyto
    delta_exhaust = exhaust_score - ctrl_exhaust
    return {
        "cyto_score":               round(cyto_score,    6),
        "exhaust_score":            round(exhaust_score, 6),
        "delta_cyto":               round(delta_cyto,    6),
        "delta_exhaust":            round(delta_exhaust, 6),
        "cyto_minus_exhaust_delta": round(delta_cyto - delta_exhaust, 6),
    }

# =============================================================================
# PLOT FILING
# =============================================================================
# v1 wrote every PNG flat into one directory per run. route() re-files each plot as it is
# written, using the dimensions already encoded in its filename. Reorder or shorten
# PLOT_TREE to change the hierarchy. "axis" is left out because this script scores a single
# contrast, so it would add one folder with everything inside it; the axis is in the
# filename either way, and adding it back is a one-tuple edit if more contrasts are scored.
PLOT_TREE   = ("celltype", "correction", "geneset")
CORRECTIONS = ("zscore", "dscore", "emc7", "reep5", "raw")
CELLTYPES   = ("pre_exhausted", "exhausted", "cytotoxic", "naive", "memory", "all")
AXES        = ("cyto_vs_exhaust",)


def plot_facets(name: str) -> dict:
    """Pull the organising dimensions out of a plot filename. Every filename this script
    writes has the form LUAD_{celltype}_{plottype}_{axis}_{correction}[_candidate].png, or
    the Marson_ctrl / LUAD_vs_Marson equivalent, so each dimension reads straight off the
    name; CELLTYPES is ordered longest-first so "pre_exhausted" is not shadowed by
    "exhausted".
    """
    stem = name[:-4] if name.lower().endswith(".png") else name

    geneset = "candidates" if stem.endswith("_candidate") else "all_genes"
    if geneset == "candidates":
        stem = stem[: -len("_candidate")]

    correction = next((c for c in CORRECTIONS if f"_{c}" in stem), "uncorrected")

    if stem.startswith("GSE_ctrl"):
        celltype = "gse_ctrl"
    elif stem.startswith("LUAD_vs_GSE"):
        celltype = "luad_vs_gse"
    elif stem.startswith("LUAD_"):
        rest = stem[len("LUAD_"):]
        celltype = next((c for c in CELLTYPES if rest.startswith(c)), "all")
    else:
        celltype = "other"

    axis = next((a for a in AXES if a in stem), "cyto_vs_exhaust")
    return {"celltype": celltype, "correction": correction, "geneset": geneset, "axis": axis}


ROUTED_TOKENS = set(CORRECTIONS) | set(CELLTYPES) | set(AXES) | {
    "gse_ctrl", "luad_vs_gse", "other", "uncorrected", "all_genes", "candidates"}


def route(out_path):
    """Return the organised destination for a plot, creating the directory. Idempotent: a path
    already sitting inside a routed folder is returned unchanged.
    """
    out_path = Path(out_path)
    if out_path.parent.name in ROUTED_TOKENS:
        return out_path
    facets = plot_facets(out_path.name)
    dest = out_path.parent.joinpath(*(facets[level] for level in PLOT_TREE))
    dest.mkdir(parents=True, exist_ok=True)
    return dest / out_path.name


def candidates_only(df):
    """Rows whose perturbation is in candidate_perts, or an empty frame when there are none.
    Membership rather than split == "candidate": get_split() gives real split membership
    precedence, so reference regulators that are also screen perturbations are labelled
    train/val/test and a split-based filter would drop them from the candidate view -- which
    is exactly where they are wanted. One definition serves both the CSVs and the plots.
    """
    if df is None:
        return pd.DataFrame(columns=["perturbation", "split"])
    # Return the frame itself when empty, not a bare DataFrame: callers sort the result by a
    # score column straight away, and a column-less frame raises KeyError there.
    if df.empty:
        return df
    return df[df["perturbation"].isin(candidate_perts)]



def write_baseline_tables(frames, out_dir, prefix, sort_col):
    """One CSV per baseline, plus a candidate-only copy of each. raw / REEP5 / EMC7 rank
    identically since they differ only by a per-group constant, but the delta VALUES differ
    because each is measured against a different reference, so a shift's magnitude is only
    interpretable next to the baseline it came from -- hence three files rather than one wide
    table.
    """
    written = []
    for tag, df in frames.items():
        if df is None or df.empty:
            continue
        sort_by = sort_col if sort_col in df.columns else None
        full = df.sort_values(sort_by, ascending=False) if sort_by else df
        path = out_dir / f"{prefix}_{tag}.csv"
        full.to_csv(path, index=False)
        logger.info(f"Saved {tag} scores ({len(full)} perturbations) to {path}")
        written.append(path)

        cand = candidates_only(full)
        if not cand.empty:
            cpath = out_dir / f"{prefix}_{tag}_candidate.csv"
            cand.to_csv(cpath, index=False)
            logger.info(f"Saved {tag} candidate scores ({len(cand)} genes) to {cpath}")
            written.append(cpath)
    return written


def gene_type(gene: str) -> str:
    if gene in cytotoxicity_signature:
        return "Cytotoxicity"
    if gene in exhaustion_signature:
        return "Exhaustion"
    return "Other"


# =============================================================================
# 6. BUILD PERTURBATION LIST
# =============================================================================
all_perts_in_data = [
    p for p in pert_data.adata.obs["condition"].unique()
    if p != "ctrl" and "+ctrl" in p
]
adata_genes        = set(pert_data.adata.var["gene_name"].values)
aligned_genes_full = set(CD8_ctrl_aligned_full.var["gene_name"].tolist())

# Exclude baseline genes and the in-dataset train/val/test perturbations from the pool,
# then randomly sample N_RANDOM_EXTERNAL genes from what remains.
in_data_genes  = {p.split("+")[0] for p in all_perts_in_data}
exclude        = {"REEP5", "EMC7"} | in_data_genes
eligible_pool  = sorted(
    g for g in adata_genes
    if g in aligned_genes_full and g not in exclude
)
rng            = np.random.default_rng(RANDOM_SEED)
external_valid  = sorted(rng.choice(eligible_pool,
                                     size=min(N_RANDOM_EXTERNAL, len(eligible_pool)),
                                     replace=False).tolist())
logger.info(f"Eligible external gene pool: {len(eligible_pool)}, sampled: {len(external_valid)} (seed={RANDOM_SEED})")

external_perts = [f"{g}+ctrl" for g in external_valid
                  if f"{g}+ctrl" not in all_perts_in_data]

logger.info(f"In-dataset perturbations: {len(all_perts_in_data)}")
logger.info(f"External candidates (random): {len(external_perts)}")

# GEARS' subgroup pickle has no 'train_subgroup', so reading train membership from it
# produced an EMPTY set and every training perturbation fell through get_split() to
# "external" -- 13 of 20 here, plotting memorised training perturbations as novel.
# pert_data.set2conditions is the authoritative split (train / val / test).
set2cond    = getattr(pert_data, "set2conditions", None) or {}
train_perts = {p for p in set2cond.get("train", []) if p != "ctrl"}
val_perts   = {p for p in set2cond.get("val",   []) if p != "ctrl"}
test_perts  = {p for p in set2cond.get("test",  []) if p != "ctrl"}
if not train_perts:
    logger.warning("pert_data.set2conditions unavailable/empty, falling back to subgroup dict "
                   "(train will be unpopulated and those perturbations will read as 'external')")
    val_perts  = set(p for v in pert_data.subgroup.get("val_subgroup",  {}).values() for p in v)
    test_perts = set(p for v in pert_data.subgroup.get("test_subgroup", {}).values() for p in v)
logger.info(f"Split sizes, train: {len(train_perts)}, val: {len(val_perts)}, test: {len(test_perts)}")


def get_split(pk):
    # Real split membership takes precedence over the candidate list: many candidate genes
    # (PDCD1, HAVCR2, TCF7) are also perturbations in the screen, and labelling those
    # "candidate" would hide that they were trained on.
    if pk in test_perts:  return "test"
    if pk in val_perts:   return "val"
    if pk in train_perts: return "train"
    if pk in candidate_perts: return "candidate"
    return "external"

# Deduplicate while preserving order: candidate_perts overlaps both the in-dataset
# perturbations and the random external sample, and scoring a perturbation twice would
# duplicate its rows and double-weight it in the z-score statistics.
all_to_score = list(dict.fromkeys(all_perts_in_data + external_perts + candidate_perts))
n_raw = len(all_perts_in_data) + len(external_perts) + len(candidate_perts)
if n_raw != len(all_to_score):
    logger.info(f"Dropped {n_raw - len(all_to_score)} duplicate perturbations "
                f"({n_raw} -> {len(all_to_score)})")

# Explicitly include any training-set perturbations not already captured above
# (train_perts comes from subgroup splits; all_perts_in_data from adata conditions ,
# these can diverge if adata was filtered)
scored_set = set(all_to_score)
train_added = []
for p in sorted(train_perts):
    if p not in scored_set and "+ctrl" in p:
        all_to_score.append(p)
        scored_set.add(p)
        train_added.append(p)
if train_added:
    logger.info(f"Added {len(train_added)} train perturbations missing from all_perts_in_data: {train_added}")
else:
    logger.info("All train perturbations already present in all_to_score.")
logger.info(f"Total perturbations to score: {len(all_to_score)}")

if SMOKE_TEST:
    # Keep a few per split so every downstream frame (including the candidate-only ones) is
    # non-empty and every plot path is exercised.
    by_split = {}
    for pert in all_to_score:
        by_split.setdefault(get_split(pert), []).append(pert)
    all_to_score = [pert for split_name in ("train", "val", "test", "candidate", "external")
                    for pert in by_split.get(split_name, [])[:SMOKE_N_PER_SPLIT]]
    summary = ", ".join(f"{split_name}={len(by_split.get(split_name, [])[:SMOKE_N_PER_SPLIT])}"
                        for split_name in ("train", "val", "test", "candidate", "external"))
    logger.warning("*" * 70)
    logger.warning(f"SMOKE_TEST ACTIVE, scoring only {len(all_to_score)} perturbations ({summary})")
    logger.warning(f"Writing to {SAVE_DIR}")
    logger.warning("Set SMOKE_TEST = False for the production run.")
    logger.warning("*" * 70)

# Hoisted here so both the LUAD and GSE scatter plots can share it
split_style = {
    "train":     {"color": "#eeee22", "s": 40,  "marker": "o"},
    "val":       {"color": "#5599cc", "s": 60,  "marker": "s"},
    "test":      {"color": "#228833", "s": 80,  "marker": "D"},
    "candidate": {"color": "#ee7733", "s": 80,  "marker": "^"},
    "external":  {"color": "#cc3311", "s": 100, "marker": "*"},
}

def head_tail(df, n: int = 20):
    """Top and bottom n//2 rows, or the whole frame when it is no longer than n. The inline
    `head(min(20, len)//2) + tail(...)` idiom silently dropped the middle row of odd-length
    frames of 20 or fewer (15 rows -> 7 + 7 = 14 shown).
    """
    if len(df) <= n:
        return df
    return pd.concat([df.head(n // 2), df.tail(n // 2)])


def quad_labels(y_adj, x_adj="Exhausted"):
    return [
        (f"More {x_adj}\nMore {y_adj}",  (0.97, 0.97), "right", "top",    "#888888"),
        (f"Less {x_adj}\nMore {y_adj}",  (0.03, 0.97), "left",  "top",    "#228833"),
        (f"More {x_adj}\nLess {y_adj}",  (0.97, 0.03), "right", "bottom", "#cc3311"),
        (f"Less {x_adj}\nLess {y_adj}",  (0.03, 0.03), "left",  "bottom", "#888888"),
    ]


def plot_delta_scatter(df, x_col, y_col, xlabel, ylabel, title, out_path,
                       annotate_all=True, label_splits=None, y_adj="Cytotoxic",
                       x_adj="Exhausted"):
    """Scatter of delta_y vs delta_x (or z-scores) with split styling.
    y_adj/x_adj set the quadrant-corner adjectives.
    """
    if df is None or df.empty:
        logger.warning(f"Skipping empty scatter to {out_path}")
        return
    fig, ax = plt.subplots(figsize=(11, 8))
    for split, style in split_style.items():
        sub = df[df["split"] == split]
        if sub.empty:
            continue
        ax.scatter(sub[x_col], sub[y_col],
                   c=style["color"], s=style["s"], marker=style["marker"],
                   alpha=0.75, label=split.capitalize(),
                   edgecolors="white", linewidths=0.4, zorder=3)
    annot_df = df if annotate_all else df[df["split"].isin(label_splits or {"test", "external", "candidate"})]
    for _, r in annot_df.iterrows():
        gene = r["perturbation"].replace("+ctrl", "")
        ax.annotate(gene, (r[x_col], r[y_col]),
                    fontsize=7.5, ha="left", va="bottom",
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
    ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13)
    for txt, xy, ha, va, col in quad_labels(y_adj, x_adj):
        ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=col)
    handles = [mpatches.Patch(color=v["color"], label=k.capitalize()) for k, v in split_style.items()]
    ax.legend(handles=handles, title="Split", loc="center left",
              bbox_to_anchor=(1.01, 0.5), fontsize=9)
    plt.tight_layout()
    out_path = route(out_path)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved scatter to {out_path}")


def plot_net_bar(df, net_col, xlabel, title, out_path, top_n=None,
                 pos_label="Cytotoxicity-favoring", neg_label="Exhaustion-favoring"):
    """
    Horizontal bar chart of a net score column.
    """
    if df is None or df.empty or net_col not in df.columns:
        logger.warning(f"Skipping empty bar to {out_path}")
        return
    plot_df = df.sort_values(net_col, ascending=False)
    if top_n is not None:
        plot_df = head_tail(plot_df, top_n)
    colors = ["#228833" if v >= 0 else "#cc3311" for v in plot_df[net_col]]
    fig, ax = plt.subplots(figsize=(10, max(6, 0.28 * len(plot_df))))
    ax.barh(plot_df["perturbation"].str.replace("+ctrl", "", regex=False),
            plot_df[net_col], color=colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=[mpatches.Patch(color="#228833", label=pos_label),
                       mpatches.Patch(color="#cc3311", label=neg_label)],
              fontsize=9)
    plt.tight_layout()
    out_path = route(out_path)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved bar chart to {out_path}")


def make_cyto_plots(results_df, zscore_df, plots_dir, prefix, cell_label, pool_note,
                    dscore_df=None):
    """Cytotoxicity-vs-exhaustion scatters and net bars across REEP5 / EMC7 / raw / zscore.
    `results_df` is a dict {"reep5": df, "emc7": df, "raw": df}; each correction gets a
    scatter, a full net bar and a top-hits bar, each emitted twice -- once over all
    perturbations and once over candidates only. This replaces the ~300 lines of copy-pasted
    figure code that produced the all-gene versions alone, so the candidate views were never
    plotted even though the candidates were scored.
    """
    mode_meta = {
        "reep5":   ("REEP5 baseline",   "vs. REEP5 baseline"),
        "emc7": ("EMC7 baseline", "vs. EMC7 baseline"),
        "raw":    ("Raw baseline",    "vs. raw ctrl mean"),
    }
    for mode, (mode_title, vs_label) in mode_meta.items():
        df = results_df.get(mode)
        if df is None or df.empty:
            continue
        for tag, d, lab in (("", df, ""), ("_candidate", candidates_only(df), " (candidates)")):
            if d is None or d.empty:
                continue
            plot_delta_scatter(
                d, "delta_exhaust", "delta_cyto",
                f"delta Exhaustion Score ({vs_label})",
                f"delta Cytotoxicity Score ({vs_label})",
                f"Predicted Perturbation Effects - {cell_label}{lab}\n"
                f"(Cytotoxicity vs Exhaustion, {mode_title}, {pool_note})",
                plots_dir / f"{prefix}_cyto_vs_exhaust_scatter_{mode}{tag}.png",
            )
            plot_net_bar(
                d, "cyto_minus_exhaust_delta",
                "Net Score (delta cyto - delta exhaust)",
                f"Top Hits - {cell_label}{lab}\n(Cyto-Exhaust net, {mode_title}, {pool_note})",
                plots_dir / f"{prefix}_bar_cyto_vs_exhaust_{mode}{tag}.png",
            )
            plot_net_bar(
                d, "cyto_minus_exhaust_delta",
                "Net Score (delta cyto - delta exhaust)",
                f"Top Hits - {cell_label}{lab}\n(Cyto-Exhaust net, {mode_title}, {pool_note})",
                plots_dir / f"{prefix}_top_hits_bar_cyto_vs_exhaust_{mode}{tag}.png",
                top_n=20,
            )

    # Cohen's d plots, same shape as the z-score ones. d is per gene, standardised by
    # spread ACROSS CELLS and averaged within the panel, so it carries no
    # cross-perturbation reference -- the five extreme perturbations in this screen
    # (SGTA, DUS1L, RPL26L1, CBX6, RELA) cannot shift anyone else's score.
    if dscore_df is not None and not dscore_df.empty and "dg_cyto_minus_exhaust" in dscore_df.columns:
        for tag, d, lab in (("", dscore_df, ""),
                            ("_candidate", candidates_only(dscore_df), " (candidates)")):
            if d is None or d.empty:
                continue
            plot_delta_scatter(
                d, "dg_exhaust", "dg_cyto",
                "Exhaustion Cohen's d", "Cytotoxicity Cohen's d",
                f"Predicted Perturbation Effects - {cell_label}{lab}\n"
                f"(Cytotoxicity vs Exhaustion, Cohen's d)",
                plots_dir / f"{prefix}_cyto_vs_exhaust_scatter_dscore{tag}.png",
            )
            plot_net_bar(
                d, "dg_cyto_minus_exhaust",
                "Net Cohen's d (cyto_d - exhaust_d)",
                f"Top Hits - {cell_label}{lab}\n(Cyto-Exhaust net, Cohen's d)",
                plots_dir / f"{prefix}_bar_cyto_vs_exhaust_dscore{tag}.png",
            )
            plot_net_bar(
                d, "dg_cyto_minus_exhaust",
                "Net Cohen's d (cyto_d - exhaust_d)",
                f"Top Hits - {cell_label}{lab}\n(Cyto-Exhaust net, Cohen's d)",
                plots_dir / f"{prefix}_top_hits_bar_cyto_vs_exhaust_dscore{tag}.png",
                top_n=20,
            )

    if zscore_df is None or zscore_df.empty:
        return
    for tag, d, lab in (("", zscore_df, ""),
                        ("_candidate", candidates_only(zscore_df), " (candidates)")):
        if d is None or d.empty:
            continue
        plot_delta_scatter(
            d, "exhaust_zscore", "cyto_zscore",
            "Exhaustion Z-Score", "Cytotoxicity Z-Score",
            f"Predicted Perturbation Effects - {cell_label}{lab}\n"
            f"(Cytotoxicity vs Exhaustion, Z-score normalized)",
            plots_dir / f"{prefix}_cyto_vs_exhaust_scatter_zscore{tag}.png",
        )
        plot_net_bar(
            d, "cyto_minus_exhaust_zscore",
            "Net Z-Score (cyto_z - exhaust_z)",
            f"Top Hits - {cell_label}{lab}\n(Cyto-Exhaust net, Z-score normalized)",
            plots_dir / f"{prefix}_bar_cyto_vs_exhaust_zscore{tag}.png",
        )
        plot_net_bar(
            d, "cyto_minus_exhaust_zscore",
            "Net Z-Score (cyto_z - exhaust_z)",
            f"Top Hits - {cell_label}{lab}\n(Cyto-Exhaust net, Z-score normalized)",
            plots_dir / f"{prefix}_top_hits_bar_cyto_vs_exhaust_zscore{tag}.png",
            top_n=20,
        )


# =============================================================================
# 7. RUN SCORING LOOP, stratified by cell type
# =============================================================================

# Compute REEP5 and EMC7 baselines separately for GSE ctrl (in-distribution reference).
# Done once here, outside the LUAD loop, because GSE ctrl cells are constant.
# Observed expression of the pool cells in the transport space, and their obs_names. The
# names are the join key to the optimal-transport source set: every prediction below is a
# prediction FOR one of these measured cells, so the OT displacement is looked up at the
# cell's own full-dimensional position rather than at the prediction's.
gse_pool_X = GSE_ctrl_pool.X
gse_pool_X = gse_pool_X.toarray() if hasattr(gse_pool_X, "toarray") else np.asarray(gse_pool_X)
gse_pool_transport = transport_slice(gse_pool_X, GSE_ctrl_pool.var["gene_name"].tolist())
gse_pool_cell_ids = np.array(GSE_ctrl_pool.obs_names.tolist())
logger.info(f"Transport store: {gse_pool_transport.shape[0]} pool cells x "
            f"{len(TRANSPORT_GENES)} genes, "
            f"{int(np.isnan(gse_pool_transport).all(0).sum())} genes absent from the pool")

logger.info("Computing GSE ctrl REEP5 baseline (pre-loop, in-distribution)...")
gse_reep5_pred_global = predict_gse("REEP5+ctrl")
gse_reep5_cells_transport = transport_cells_cache.get("REEP5+ctrl")
if gse_reep5_pred_global is not None:
    gse_reep5_cyto_global    = float(np.mean(gse_reep5_pred_global[cyto_idx]))
    gse_reep5_exhaust_global = float(np.mean(gse_reep5_pred_global[exhaust_idx]))
    logger.info(f"GSE ctrl REEP5 baseline, cyto: {gse_reep5_cyto_global:.4f}, exhaust: {gse_reep5_exhaust_global:.4f}")
else:
    logger.warning("GSE REEP5 baseline failed, falling back to raw GSE ctrl mean")
    gse_reep5_cyto_global    = float(np.mean(gse_ctrl_mean_global[cyto_idx]))    if cyto_idx    else np.nan
    gse_reep5_exhaust_global = float(np.mean(gse_ctrl_mean_global[exhaust_idx])) if exhaust_idx else np.nan
    logger.info(f"GSE ctrl REEP5 baseline (fallback), cyto: {gse_reep5_cyto_global:.4f}, exhaust: {gse_reep5_exhaust_global:.4f}")

logger.info("Computing GSE ctrl EMC7 baseline (pre-loop, in-distribution)...")
gse_emc7_pred_global = predict_gse("EMC7+ctrl")
gse_emc7_cells_transport = transport_cells_cache.get("EMC7+ctrl")
if gse_emc7_pred_global is not None:
    gse_emc7_cyto_global    = float(np.mean(gse_emc7_pred_global[cyto_idx]))
    gse_emc7_exhaust_global = float(np.mean(gse_emc7_pred_global[exhaust_idx]))
    logger.info(f"GSE ctrl EMC7 baseline, cyto: {gse_emc7_cyto_global:.4f}, exhaust: {gse_emc7_exhaust_global:.4f}")
else:
    logger.warning("GSE EMC7 baseline failed, falling back to raw GSE ctrl mean")
    gse_emc7_cyto_global    = float(np.mean(gse_ctrl_mean_global[cyto_idx]))    if cyto_idx    else np.nan
    gse_emc7_exhaust_global = float(np.mean(gse_ctrl_mean_global[exhaust_idx])) if exhaust_idx else np.nan
    logger.info(f"GSE ctrl EMC7 baseline (fallback), cyto: {gse_emc7_cyto_global:.4f}, exhaust: {gse_emc7_exhaust_global:.4f}")

# =============================================================================
# GSE119450 CTRL REEP5 BASELINE, per-gene signature values
# =============================================================================
logger.info("\n" + "=" * 60)
logger.info("GSE119450 CTRL REEP5 BASELINE, per-gene signature values")
logger.info("=" * 60)
logger.info(f"  cyto_score    : {gse_reep5_cyto_global:.4f}")
logger.info(f"  exhaust_score : {gse_reep5_exhaust_global:.4f}")
if gse_reep5_pred_global is not None:
    for gene in cytotoxicity_signature + exhaustion_signature:
        if gene in gene2idx:
            logger.info(f"    {gene:10s} [{('Cyto' if gene in cytotoxicity_signature else 'Exh'):4s}]: "
                        f"{gse_reep5_pred_global[gene2idx[gene]]:.4f}")

    gse_reep5_gene_rows = []
    for gene in cytotoxicity_signature + exhaustion_signature:
        if gene not in gene2idx:
            continue
        idx      = gene2idx[gene]
        ctrl_val = gse_ctrl_mean_global[idx]
        pred_val = gse_reep5_pred_global[idx]
        delta    = pred_val - ctrl_val
        gse_reep5_gene_rows.append({
            "gene":      gene,
            "gene_type": gene_type(gene),
            "gse_ctrl_mean":  round(float(ctrl_val), 6),
            "reep5_pred_mean": round(float(pred_val), 6),
            "delta":          round(float(delta),    6),
        })
    gse_reep5_baseline_csv = gse_signature_pert_results_save_dir / "GSE_ctrl_REEP5_baseline_gene_scores.csv"
    pd.DataFrame(gse_reep5_gene_rows).to_csv(gse_reep5_baseline_csv, index=False)
    logger.info(f"Saved GSE ctrl REEP5 baseline gene scores to {gse_reep5_baseline_csv}")

# =============================================================================
# GSE119450 CTRL EMC7 BASELINE, per-gene signature values
# =============================================================================
logger.info("\n" + "=" * 60)
logger.info("GSE119450 CTRL EMC7 BASELINE, per-gene signature values")
logger.info("=" * 60)
logger.info(f"  cyto_score    : {gse_emc7_cyto_global:.4f}")
logger.info(f"  exhaust_score : {gse_emc7_exhaust_global:.4f}")
if gse_emc7_pred_global is not None:
    for gene in cytotoxicity_signature + exhaustion_signature:
        if gene in gene2idx:
            logger.info(f"    {gene:10s} [{('Cyto' if gene in cytotoxicity_signature else 'Exh'):4s}]: "
                        f"{gse_emc7_pred_global[gene2idx[gene]]:.4f}")

    gse_emc7_gene_rows = []
    for gene in cytotoxicity_signature + exhaustion_signature:
        if gene not in gene2idx:
            continue
        idx      = gene2idx[gene]
        ctrl_val = gse_ctrl_mean_global[idx]
        pred_val = gse_emc7_pred_global[idx]
        delta    = pred_val - ctrl_val
        gse_emc7_gene_rows.append({
            "gene":      gene,
            "gene_type": gene_type(gene),
            "gse_ctrl_mean":    round(float(ctrl_val), 6),
            "emc7_pred_mean": round(float(pred_val), 6),
            "delta":            round(float(delta),    6),
        })
    gse_emc7_baseline_csv = gse_signature_pert_results_save_dir / "GSE_ctrl_EMC7_baseline_gene_scores.csv"
    pd.DataFrame(gse_emc7_gene_rows).to_csv(gse_emc7_baseline_csv, index=False)
    logger.info(f"Saved GSE ctrl EMC7 baseline gene scores to {gse_emc7_baseline_csv}")

# Log raw GSE ctrl mean per signature gene (mirrors score_ctrl_baseline in LUAD section)
logger.info("\n=== GSE119450 ctrl mean baseline (raw) ===")
for gene in cytotoxicity_signature + exhaustion_signature:
    if gene in gene2idx:
        logger.info(f"  {gene:10s} [{('Cyto' if gene in cytotoxicity_signature else 'Exh'):4s}]: "
                    f"{gse_ctrl_mean_global[gene2idx[gene]]:.4f}")

# =============================================================================
# GSE119450 CTRL SCORING, in-distribution control comparison
# =============================================================================
logger.info("\n" + "=" * 60)
logger.info("GSE119450 CTRL SCORING (in-distribution)")
logger.info("=" * 60)
logger.info(f"GSE119450 ctrl cells: {GSE119450_ctrl_adata_full.n_obs}")

# score_prediction now takes the baseline as a vector so leave-one-out can drop the
# perturbed gene from both sides. Fall back to the raw ctrl mean vector when a housekeeping
# prediction failed, mirroring the scalar fallbacks logged above.
gse_reep5_ctrl_vec   = gse_reep5_pred_global   if gse_reep5_pred_global   is not None else gse_ctrl_mean_global
gse_emc7_ctrl_vec = gse_emc7_pred_global if gse_emc7_pred_global is not None else gse_ctrl_mean_global
gse_raw_ctrl_vec    = gse_ctrl_mean_global

# Reuse gse_reep5_pred_global computed above as the REEP5 baseline for scoring
if gse_reep5_pred_global is not None:
    gse_ctrl_cyto    = gse_reep5_cyto_global
    gse_ctrl_exhaust = gse_reep5_exhaust_global
    logger.info(f"GSE ctrl baseline (REEP5), cyto: {gse_ctrl_cyto:.4f}, exhaust: {gse_ctrl_exhaust:.4f}")
else:
    logger.warning("GSE REEP5 baseline unavailable, falling back to raw GSE ctrl mean")
    gse_ctrl_cyto    = float(np.mean(gse_ctrl_mean_global[cyto_idx]))    if cyto_idx    else np.nan
    gse_ctrl_exhaust = float(np.mean(gse_ctrl_mean_global[exhaust_idx])) if exhaust_idx else np.nan
    logger.info(f"GSE ctrl baseline (fallback), cyto: {gse_ctrl_cyto:.4f}, exhaust: {gse_ctrl_exhaust:.4f}")


# Scoring loop
gse_reep5_rows   = []
gse_emc7_rows = []
gse_raw_rows    = []
gse_pred_cache  = {}
gse_transport_store = {}
logger.info(f"Scoring {len(all_to_score)} perturbations with GSE ctrl...")
for i, pert_key in enumerate(all_to_score):
    logger.info(f"  [{i+1}/{len(all_to_score)}] {pert_key}")
    pred_vec = predict_gse(pert_key)
    if pred_vec is None:
        logger.warning(f"  Skipped {pert_key} (GSE)")
        continue
    gse_pred_cache[pert_key] = pred_vec
    transport_cells = transport_cells_cache.pop(pert_key, None)
    if transport_cells is not None:
        gse_transport_store[pert_key] = transport_cells
    pert_gene     = pert_key.split("+")[0]
    reep5_scores   = score_prediction(pred_vec, gse_reep5_ctrl_vec,   pert_gene)
    emc7_scores = score_prediction(pred_vec, gse_emc7_ctrl_vec, pert_gene)
    raw_scores    = score_prediction(pred_vec, gse_raw_ctrl_vec,    pert_gene)
    gse_reep5_rows.append(  {"perturbation": pert_key, "split": get_split(pert_key), **reep5_scores})
    gse_emc7_rows.append({"perturbation": pert_key, "split": get_split(pert_key), **emc7_scores})
    gse_raw_rows.append(   {"perturbation": pert_key, "split": get_split(pert_key), **raw_scores})

gse_reep5_results_df   = pd.DataFrame(gse_reep5_rows).sort_values("cyto_minus_exhaust_delta", ascending=False)
gse_emc7_results_df = pd.DataFrame(gse_emc7_rows).sort_values("cyto_minus_exhaust_delta", ascending=False)
gse_raw_results_df    = pd.DataFrame(gse_raw_rows).sort_values("cyto_minus_exhaust_delta", ascending=False)

# One file per baseline, each with a candidate-only companion. The candidate views are
# filtered by membership in candidate_perts rather than split == "candidate", so reference
# regulators that are ALSO screen perturbations (PDCD1, HAVCR2, TCF7) stay in the candidate
# view instead of being hidden by split precedence.
write_baseline_tables(
    {"reep5": gse_reep5_results_df, "emc7": gse_emc7_results_df, "raw": gse_raw_results_df},
    gse_signature_pert_results_save_dir, "GSE_ctrl_signature_scores",
    "cyto_minus_exhaust_delta")

# Per-cell predictions in the reduced transport space, the input to optimal transport.
# Deltas are formed per cell against ctrl_observed on the same row, so the OT displacement
# cancels where it is shared and only the perturbation effect is left.
if gse_transport_store:
    transport_names = list(gse_transport_store)
    empty = np.zeros((0, 0), np.float32)
    transport_npz = gse_signature_pert_results_save_dir / "per_cell_transport_genes.npz"
    np.savez_compressed(
        transport_npz,
        perturbations=np.array(transport_names),
        genes=np.array(TRANSPORT_GENES),
        cells=np.stack([gse_transport_store[k] for k in transport_names]),
        ctrl_observed=gse_pool_transport,
        ctrl_reep5=(gse_reep5_cells_transport
                    if gse_reep5_cells_transport is not None else empty),
        ctrl_emc7=(gse_emc7_cells_transport
                   if gse_emc7_cells_transport is not None else empty),
        pool_cell_ids=gse_pool_cell_ids)
    logger.info(f"Saved per-cell transport store for {len(transport_names)} perturbations x "
                f"{gse_pool_transport.shape[0]} cells x {len(TRANSPORT_GENES)} genes "
                f"({transport_npz.stat().st_size / 1e6:.1f} MB) -> {transport_npz.name}")

# Z-score normalization across all GSE predictions (computed after full cache is built)
if len(gse_pred_cache) >= 2:
    gse_keys       = list(gse_pred_cache.keys())
    gse_all_preds  = np.stack([gse_pred_cache[k] for k in gse_keys])  # (n_perts, n_genes)
    gse_mean_pred  = gse_all_preds.mean(axis=0)
    gse_std_pred   = gse_all_preds.std(axis=0)
    gse_zscore_rows = []
    for pk in gse_keys:
        # Leave-one-out here as well: the z-score path reduces the signatures with its own
        # inline code and does not go through score_prediction(), so applying LOO only there
        # would leave the z-score rankings still dominated by self-knockout.
        zdrop = gene2idx.get(pk.split("+")[0])
        zcyto_i, zexhaust_i = loo_indices(cyto_idx, zdrop), loo_indices(exhaust_idx, zdrop)
        z  = (gse_pred_cache[pk] - gse_mean_pred) / (gse_std_pred + 1e-9)
        cz = float(np.mean(z[zcyto_i]))    if zcyto_i    else np.nan
        ez = float(np.mean(z[zexhaust_i])) if zexhaust_i else np.nan
        gse_zscore_rows.append({
            "perturbation":              pk,
            "split":                     get_split(pk),
            "cyto_zscore":               round(cz,       6),
            "exhaust_zscore":            round(ez,       6),
            "cyto_minus_exhaust_zscore": round(cz - ez, 6),
        })
    gse_zscore_results_df = pd.DataFrame(gse_zscore_rows).sort_values(
        "cyto_minus_exhaust_zscore", ascending=False)
    gse_zscore_csv_path = gse_signature_pert_results_save_dir / "GSE_ctrl_signature_scores_zscore.csv"
    gse_zscore_results_df.to_csv(gse_zscore_csv_path, index=False)
    logger.info(f"Saved GSE z-score scores to {gse_zscore_csv_path}")
    gse_zscore_candidate_df = candidates_only(gse_zscore_results_df)
    if gse_zscore_candidate_df is not None:
        gse_zc_path = gse_signature_pert_results_save_dir / "GSE_ctrl_signature_scores_zscore_candidate.csv"
        gse_zscore_candidate_df.to_csv(gse_zc_path, index=False)
        logger.info(f"Saved GSE candidate z-scores to {gse_zc_path}")
else:
    gse_zscore_results_df = pd.DataFrame()
    logger.warning("Too few GSE predictions for z-score normalization")

# Log top hits
logger.info(f"\n=== GSE CTRL: TOP 10 CYTOTOXICITY-ENHANCING (REEP5 corrected) ===")
for _, r in gse_reep5_results_df.head(10).iterrows():
    logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                f"Δcyto={r['delta_cyto']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                f"net={r['cyto_minus_exhaust_delta']:+.4f}")
logger.info(f"\n=== GSE CTRL: TOP 10 EXHAUSTION-INDUCING (REEP5 corrected) ===")
for _, r in gse_reep5_results_df.tail(10).iterrows():
    logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                f"Δcyto={r['delta_cyto']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                f"net={r['cyto_minus_exhaust_delta']:+.4f}")
logger.info(f"\n=== GSE CTRL: TOP 10 CYTOTOXICITY-ENHANCING (EMC7 corrected) ===")
for _, r in gse_emc7_results_df.head(10).iterrows():
    logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                f"Δcyto={r['delta_cyto']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                f"net={r['cyto_minus_exhaust_delta']:+.4f}")
logger.info(f"\n=== GSE CTRL: TOP 10 EXHAUSTION-INDUCING (EMC7 corrected) ===")
for _, r in gse_emc7_results_df.tail(10).iterrows():
    logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                f"Δcyto={r['delta_cyto']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                f"net={r['cyto_minus_exhaust_delta']:+.4f}")
logger.info(f"\n=== GSE CTRL: TOP 10 CYTOTOXICITY-ENHANCING (RAW) ===")
for _, r in gse_raw_results_df.head(10).iterrows():
    logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                f"Δcyto={r['delta_cyto']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                f"net={r['cyto_minus_exhaust_delta']:+.4f}")
logger.info(f"\n=== GSE CTRL: TOP 10 EXHAUSTION-INDUCING (RAW) ===")
for _, r in gse_raw_results_df.tail(10).iterrows():
    logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                f"Δcyto={r['delta_cyto']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                f"net={r['cyto_minus_exhaust_delta']:+.4f}")
if not gse_zscore_results_df.empty:
    logger.info(f"\n=== GSE CTRL: TOP 10 CYTOTOXICITY-ENHANCING (Z-SCORE) ===")
    for _, r in gse_zscore_results_df.head(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"cyto_z={r['cyto_zscore']:+.4f}  exhaust_z={r['exhaust_zscore']:+.4f}  "
                    f"net_z={r['cyto_minus_exhaust_zscore']:+.4f}")
    logger.info(f"\n=== GSE CTRL: TOP 10 EXHAUSTION-INDUCING (Z-SCORE) ===")
    for _, r in gse_zscore_results_df.tail(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"cyto_z={r['cyto_zscore']:+.4f}  exhaust_z={r['exhaust_zscore']:+.4f}  "
                    f"net_z={r['cyto_minus_exhaust_zscore']:+.4f}")

# Per-perturbation gene CSVs
gse_gene_csv_dir = gse_signature_pert_results_save_dir / "gene_scores"
gse_gene_csv_dir.mkdir(parents=True, exist_ok=True)
for pert_key in all_to_score:
    pred_vec = gse_pred_cache.get(pert_key)
    if pred_vec is None:
        continue
    gene_rows = []
    for gene in cytotoxicity_signature + exhaustion_signature:
        if gene not in gene2idx:
            continue
        idx      = gene2idx[gene]
        ctrl_val = gse_ctrl_mean_global[idx]
        pred_val = pred_vec[idx]
        delta    = pred_val - ctrl_val
        gene_rows.append({
            "gene":      gene,
            "gene_type": gene_type(gene),
            "ctrl_mean": round(float(ctrl_val), 6),
            "pred_mean": round(float(pred_val), 6),
            "delta":     round(float(delta),    6),
        })
    pd.DataFrame(gene_rows).to_csv(
        gse_gene_csv_dir / f"{pert_key}_gene_scores.csv", index=False
    )

# =============================================================================
# GSE119450 CTRL PLOTS
# =============================================================================
# Every scatter and bar for the in-distribution control, across the four corrections and
# both gene sets. Replaces ~300 lines of copy-pasted figure code that emitted the all-gene
# versions only.
make_cyto_plots(
    {"reep5": gse_reep5_results_df, "emc7": gse_emc7_results_df, "raw": gse_raw_results_df},
    gse_zscore_results_df,
    gse_plots_save_dir, "GSE_ctrl", "GSE119450 Ctrl Cells", "pool_size=1000",
)


all_group_results = {}

for group_name, cell_types in CELL_TYPE_GROUPS.items():

    # Subset CD8_ctrl_aligned for this group
    if cell_types is not None:
        if 'cell_type' not in CD8_ctrl_aligned_full.obs.columns:
            logger.warning(f"  No 'cell_type' column, skipping group '{group_name}'")
            continue
        mask = CD8_ctrl_aligned_full.obs["cell_type"].isin(cell_types)
        CD8_ctrl_aligned = CD8_ctrl_aligned_full[mask].copy()
        if CD8_ctrl_aligned.n_obs == 0:
            logger.warning(f"  No cells matched for group '{group_name}' "
                           f"with types {cell_types}, skipping. "
                           f"Available types: {CD8_ctrl_aligned_full.obs['cell_type'].unique().tolist()}")
            continue
    else:
        CD8_ctrl_aligned = CD8_ctrl_aligned_full.copy()

    # ctrl_mean_pert_space (used for gene-level CSV fallback only)
    CD8_ctrl_df_subset = CD8_ctrl_aligned.to_df()
    CD8_ctrl_df_subset.columns = CD8_ctrl_aligned.var["gene_name"].tolist()
    ctrl_mean_pert_space = np.zeros(n_pert_genes, dtype=np.float32)
    for i, gene in enumerate(pert_gene_list):
        if gene in CD8_ctrl_df_subset.columns:
            ctrl_mean_pert_space[i] = CD8_ctrl_df_subset[gene].mean()
    logger.info(f"ctrl_mean_pert_space: shape={ctrl_mean_pert_space.shape}, "
                f"non-zero={np.count_nonzero(ctrl_mean_pert_space)}/{n_pert_genes}")
    
    gse_ctrl_mask = pert_data.adata.obs['condition'] == 'ctrl'
    gse_ctrl_adata = pert_data.adata[gse_ctrl_mask].copy()
    logger.info(f"GSE119450 ctrl cells: {gse_ctrl_adata.shape[0]}")
    gse_ctrl_df = gse_ctrl_adata.to_df()
    gse_ctrl_df.columns = gse_ctrl_adata.var['gene_name'].tolist()
    gse_ctrl_mean_pert_space = np.zeros(n_pert_genes, dtype=np.float32)
    for i, gene in enumerate(pert_gene_list):
        if gene in gse_ctrl_df.columns:
            gse_ctrl_mean_pert_space[i] = gse_ctrl_df[gene].mean()
    logger.info(f"gse_ctrl_mean_pert_space: shape={gse_ctrl_mean_pert_space.shape}, "
                f"non-zero={np.count_nonzero(gse_ctrl_mean_pert_space)}/{n_pert_genes}")

    logger.info(f"\n{'='*60}")
    logger.info(f"GROUP: {group_name}  ({CD8_ctrl_aligned.n_obs} cells)")
    logger.info(f"{'='*60}")

    # REEP5 baseline
    # Redraw the pool for this cell-type subset, then reuse it for the baselines and every
    # perturbation in the group.
    CD8_ctrl_pool = fixed_cell_sample(CD8_ctrl_aligned, 1000, label=f"CD8 LUAD [{group_name}]")

    # Observed per-cell expression for the pool, the control side of Cohen's d / AUC.
    # Same cells the predictions are made on, so the comparison is paired by construction.
    # Leave-one-out is applied per perturbation on BOTH sides inside the scoring loop.
    cell_panel_cache.clear()          # the pool is redrawn per group
    baseline_cells.clear()
    pool_matrix = CD8_ctrl_pool.X
    pool_matrix = pool_matrix.toarray() if hasattr(pool_matrix, "toarray") else np.asarray(pool_matrix)
    ctrl_cell_panels_full = np.zeros((pool_matrix.shape[0], n_pert_genes), dtype=np.float32)
    pool_col_index = {g: i for i, g in enumerate(CD8_ctrl_pool.var["gene_name"].tolist())}
    for gene_idx, gene_sym in enumerate(pert_gene_list):
        if gene_sym in pool_col_index:
            ctrl_cell_panels_full[:, gene_idx] = pool_matrix[:, pool_col_index[gene_sym]]
    logger.info(f"Per-cell control panel source: {ctrl_cell_panels_full.shape[0]} cells "
                f"mapped into pert space for Cohen's d / AUC")

    # Detection rate of every PERTURBED gene in this group's control cells. A knockout of
    # a gene the cells do not express cannot do anything, yet 21.6% of this screen's pool
    # is detected in <1% of LUAD CD8 cells, and such genes take 6 of the all-genes top 20.
    # Recorded as a column, not applied as a filter, so nothing is silently dropped.
    ctrl_matrix = CD8_ctrl_aligned.X
    ctrl_matrix = ctrl_matrix.toarray() if hasattr(ctrl_matrix, "toarray") else np.asarray(ctrl_matrix)
    ctrl_col_index = {g: i for i, g in enumerate(CD8_ctrl_aligned.var["gene_name"].tolist())}
    pert_gene_expr_frac = {g: float((ctrl_matrix[:, i] > 0).mean()) for g, i in ctrl_col_index.items()}
    n_unexpressed = sum(1 for g in pert_gene_list if pert_gene_expr_frac.get(g, 0.0) < 0.01)
    logger.info(f"Perturbed-gene expression: {n_unexpressed}/{len(pert_gene_list)} genes "
                f"detected in <1% of this group's control cells")
    del ctrl_matrix
    logger.info("Computing REEP5 ctrl baseline...")
    reep5_pred = predict_luad("REEP5+ctrl")
    if reep5_pred is not None:
        ctrl_cyto    = float(np.mean(reep5_pred[cyto_idx]))
        ctrl_exhaust = float(np.mean(reep5_pred[exhaust_idx]))
        logger.info(f"Ctrl baseline (REEP5), cyto: {ctrl_cyto:.4f}, exhaust: {ctrl_exhaust:.4f}")
    else:
        logger.warning("REEP5 baseline failed, falling back to raw CD8 expression mean")
        ctrl_cyto    = float(np.mean(ctrl_mean_pert_space[cyto_idx]))    if cyto_idx    else np.nan
        ctrl_exhaust = float(np.mean(ctrl_mean_pert_space[exhaust_idx])) if exhaust_idx else np.nan
        logger.info(f"Ctrl baseline (REEP5 fallback), cyto: {ctrl_cyto:.4f}, exhaust: {ctrl_exhaust:.4f}")

    # EMC7 baseline
    logger.info("Computing EMC7 ctrl baseline...")
    emc7_pred = predict_luad("EMC7+ctrl")
    if emc7_pred is not None:
        emc7_ctrl_cyto    = float(np.mean(emc7_pred[cyto_idx]))
        emc7_ctrl_exhaust = float(np.mean(emc7_pred[exhaust_idx]))
        logger.info(f"Ctrl baseline (EMC7), cyto: {emc7_ctrl_cyto:.4f}, exhaust: {emc7_ctrl_exhaust:.4f}")
    else:
        logger.warning("EMC7 baseline failed, falling back to raw CD8 expression mean")
        emc7_ctrl_cyto    = float(np.mean(ctrl_mean_pert_space[cyto_idx]))    if cyto_idx    else np.nan
        emc7_ctrl_exhaust = float(np.mean(ctrl_mean_pert_space[exhaust_idx])) if exhaust_idx else np.nan
        logger.info(f"Ctrl baseline (EMC7 fallback), cyto: {emc7_ctrl_cyto:.4f}, exhaust: {emc7_ctrl_exhaust:.4f}")

    actual_ctrl_cyto    = float(np.mean(ctrl_mean_pert_space[cyto_idx]))    if cyto_idx    else np.nan
    actual_ctrl_exhaust = float(np.mean(ctrl_mean_pert_space[exhaust_idx])) if exhaust_idx else np.nan
    logger.info(f"Ctrl baseline (raw mean), cyto: {actual_ctrl_cyto:.4f}, exhaust: {actual_ctrl_exhaust:.4f}")

    # Baseline vectors for leave-one-out scoring, with the same fallbacks as the scalars.
    reep5_ctrl_vec   = reep5_pred   if reep5_pred   is not None else ctrl_mean_pert_space
    emc7_ctrl_vec = emc7_pred if emc7_pred is not None else ctrl_mean_pert_space
    raw_ctrl_vec    = ctrl_mean_pert_space

    def score_ctrl_baseline(ctrl_vec, label):
        cyto_vals, exhaust_vals = [], []
        for gene in cytotoxicity_signature:
            if gene in gene2idx:
                cyto_vals.append(ctrl_vec[gene2idx[gene]])
        for gene in exhaustion_signature:
            if gene in gene2idx:
                exhaust_vals.append(ctrl_vec[gene2idx[gene]])
        cyto = np.mean(cyto_vals) if cyto_vals else np.nan
        exhaust = np.mean(exhaust_vals) if exhaust_vals else np.nan
        logger.info(f"=== {label} baseline ===")
        logger.info(f"  cyto_score    : {cyto:.4f}")
        logger.info(f"  exhaust_score : {exhaust:.4f}")
        for gene in cytotoxicity_signature + exhaustion_signature:
            if gene in gene2idx:
                logger.info(f"    {gene:10s}: {ctrl_vec[gene2idx[gene]]:.4f}")
    score_ctrl_baseline(gse_ctrl_mean_pert_space, "GSE119450 perturb-seq ctrl")

    # Scoring loop
    logger.info(f"Scoring {len(all_to_score)} perturbations...")
    reep5_rows   = []
    emc7_rows = []
    raw_rows    = []
    effect_rows = []
    # Per-cell panel scores kept for the whole group and written to disk: the one output a
    # predict run produces that cannot be recovered later without another ~20 h/run.
    cell_panel_store = {}
    pred_cache  = {}
    for i, pert_key in enumerate(all_to_score):
        logger.info(f"  [{i+1}/{len(all_to_score)}] {pert_key}")
        pred_vec = predict_luad(pert_key)
        if pred_vec is None:
            logger.warning(f"  Skipped {pert_key}")
            continue
        pred_cache[pert_key] = pred_vec
        pert_gene     = pert_key.split("+")[0]
        reep5_scores   = score_prediction(pred_vec, reep5_ctrl_vec,   pert_gene)
        emc7_scores = score_prediction(pred_vec, emc7_ctrl_vec, pert_gene)
        raw_scores    = score_prediction(pred_vec, raw_ctrl_vec,    pert_gene)
        reep5_rows.append(  {"perturbation": pert_key, "split": get_split(pert_key), **reep5_scores})
        emc7_rows.append({"perturbation": pert_key, "split": get_split(pert_key), **emc7_scores})
        raw_rows.append(   {"perturbation": pert_key, "split": get_split(pert_key), **raw_scores})

        # Cohen's d / AUC from the per-cell distributions. Both sides get the same
        # leave-one-out, so the knocked-out gene is absent from the panel in the perturbed
        # cells AND the control cells.
        pc = cell_panel_cache.pop(pert_key, None)
        if pc is not None:
            cell_panel_store[pert_key] = pc.astype(np.float32)
            baseline_pool = baseline_cells.get("REEP5+ctrl", baseline_cells.get("EMC7+ctrl"))
            cc = (cell_panel_scores(baseline_pool, pert_gene) if baseline_pool is not None
                  else cell_panel_scores(ctrl_cell_panels_full, pert_gene))
            pert_raw_cells = cell_raw_cache.pop(pert_key, None)
            genewise_cols = (genewise_effect_sizes(pert_raw_cells, baseline_pool if baseline_pool is not None else ctrl_cell_panels_full,
                                         pert_gene)
                   if pert_raw_cells is not None else {})
            effect_rows.append({"perturbation": pert_key, "split": get_split(pert_key),
                                "n_pert_cells": int(pc.shape[0]),
                                "n_ctrl_cells": int(cc.shape[0]),
                                "ctrl_baseline": ("REEP5" if "REEP5+ctrl" in baseline_cells
                                                  else ("EMC7" if "EMC7+ctrl" in baseline_cells
                                                        else "observed")),
                                **effect_size_scores(pc, cc), **genewise_cols})

    results_df        = pd.DataFrame(reep5_rows).sort_values("cyto_minus_exhaust_delta", ascending=False)
    emc7_results_df = pd.DataFrame(emc7_rows).sort_values("cyto_minus_exhaust_delta", ascending=False)
    raw_results_df    = pd.DataFrame(raw_rows).sort_values("cyto_minus_exhaust_delta", ascending=False)

    # Z-score normalization across all LUAD predictions for this group
    if len(pred_cache) >= 2:
        luad_keys      = list(pred_cache.keys())
        luad_all_preds = np.stack([pred_cache[k] for k in luad_keys])  # (n_perts, n_genes)
        luad_mean_pred = luad_all_preds.mean(axis=0)
        luad_std_pred  = luad_all_preds.std(axis=0)
        # Robust centring, written to a SECOND table; the mean/SD version above stays primary.
        # The z reference is the mean and SD ACROSS perturbations, so a few extremes move everyone:
        # in GSE119450_full_5e-6, SGTA/DUS1L/RPL26L1/CBX6/RELA supply 13-15% of the per-gene SD and
        # leave the median at -0.28 while the mean is 0. Median/MAD took %negative from 69% to 50%
        # with the candidate rho unchanged (+0.421 -> +0.427), so it is a location artefact.
        luad_med_pred  = np.median(luad_all_preds, axis=0)
        luad_mad_pred  = np.median(np.abs(luad_all_preds - luad_med_pred), axis=0) * 1.4826
        zscore_rows = []
        zscore_robust_rows = []
        for pk in luad_keys:
            # Leave-one-out here as well, for the same reason as the GSE block above.
            zdrop = gene2idx.get(pk.split("+")[0])
            zcyto_i, zexhaust_i = loo_indices(cyto_idx, zdrop), loo_indices(exhaust_idx, zdrop)
            z  = (pred_cache[pk] - luad_mean_pred) / (luad_std_pred + 1e-9)
            cz = float(np.mean(z[zcyto_i]))    if zcyto_i    else np.nan
            ez = float(np.mean(z[zexhaust_i])) if zexhaust_i else np.nan
            zr = (pred_cache[pk] - luad_med_pred) / (luad_mad_pred + 1e-9)
            czr = float(np.mean(zr[zcyto_i]))    if zcyto_i    else np.nan
            ezr = float(np.mean(zr[zexhaust_i])) if zexhaust_i else np.nan
            zscore_robust_rows.append({
                "perturbation":              pk,
                "split":                     get_split(pk),
                "cyto_zscore":               round(czr,       6),
                "exhaust_zscore":            round(ezr,       6),
                "cyto_minus_exhaust_zscore": round(czr - ezr, 6),
            })
            zscore_rows.append({
                "perturbation":              pk,
                "split":                     get_split(pk),
                "cyto_zscore":               round(cz,       6),
                "exhaust_zscore":            round(ez,       6),
                "cyto_minus_exhaust_zscore": round(cz - ez, 6),
            })
        zscore_results_df = pd.DataFrame(zscore_rows).sort_values(
            "cyto_minus_exhaust_zscore", ascending=False)
        zscore_robust_results_df = pd.DataFrame(zscore_robust_rows).sort_values(
            "cyto_minus_exhaust_zscore", ascending=False)
        for score_frame in (zscore_results_df, zscore_robust_results_df):
            if not score_frame.empty:
                score_frame.insert(2, "pert_gene_expr_frac", [
                    pert_gene_expr_frac.get(p.split("+")[0], np.nan)
                    for p in score_frame.perturbation])
    else:
        zscore_robust_results_df = pd.DataFrame()
        zscore_results_df = pd.DataFrame()
        logger.warning(f"Too few predictions for z-score normalization in group '{group_name}'")

    all_group_results[group_name] = {
        "reep5": results_df, "emc7": emc7_results_df,
        "raw": raw_results_df, "zscore": zscore_results_df,
    }

    write_baseline_tables(
        {"reep5": results_df, "emc7": emc7_results_df, "raw": raw_results_df},
        signature_pert_results_save_dir, f"LUAD_signature_scores_{group_name}",
        "cyto_minus_exhaust_delta")

    # Cohen's d / AUC table. Same primary axis as the z-score readout so the two are
    # directly comparable; unlike the z-score it needs no cross-perturbation reference,
    # so the extreme perturbations cannot shift everyone else's score.
    if cell_panel_store:
        cached_pert_names = list(cell_panel_store)
        np.savez_compressed(
            signature_pert_results_save_dir / f"per_cell_panel_scores_{group_name}.npz",
            perturbations=np.array(cached_pert_names), panels=np.array(["cyto", "exhaust"]),
            scores=np.stack([cell_panel_store[k] for k in cached_pert_names]),
            ctrl_observed=cell_panel_scores(ctrl_cell_panels_full, None),
            ctrl_reep5=(cell_panel_scores(baseline_cells["REEP5+ctrl"], None)
                        if "REEP5+ctrl" in baseline_cells else np.zeros((0, 0), np.float32)),
            ctrl_emc7=(cell_panel_scores(baseline_cells["EMC7+ctrl"], None)
                       if "EMC7+ctrl" in baseline_cells else np.zeros((0, 0), np.float32)))
        logger.info(f"Saved per-cell panel scores for {len(cached_pert_names)} perturbations -> "
                    f"per_cell_panel_scores_{group_name}.npz")

    if effect_rows:
        effect_sort_col = ("dg_cyto_minus_exhaust"
                 if "dg_cyto_minus_exhaust" in pd.DataFrame(effect_rows).columns
                 else "d_cyto_minus_exhaust")
        effect_df = pd.DataFrame(effect_rows).sort_values(effect_sort_col, ascending=False)
        effect_df.insert(2, "pert_gene_expr_frac", [
            pert_gene_expr_frac.get(p.split("+")[0], np.nan) for p in effect_df.perturbation])
        # Candidate-median centring. d has no fixed zero: it is measured against the REEP5
        # neutral-knockout prediction, which carries a systematic offset (76% of CD8 perturbations
        # read d>0, 27% of CD4), so a raw d's SIGN is not interpretable. Subtracting the labelled
        # candidates' median puts that middle at zero; ranking, rho and AUC are untouched. Mildly
        # circular if sign accuracy is then scored on those same candidates, so the unlabelled
        # median is recorded as the non-circular alternative.
        cand_rows = candidates_only(effect_df)
        for d_col in [c for c in effect_df.columns if c.startswith(("d_", "dg_"))]:
            cand_median = float(cand_rows[d_col].median()) if cand_rows is not None and not cand_rows.empty else np.nan
            if np.isfinite(cand_median):
                effect_df[f"{d_col}_centred"] = effect_df[d_col] - cand_median
                effect_df.attrs[f"shift_{d_col}"] = cand_median
        unlabelled_rows = effect_df[~effect_df.perturbation.isin(
            cand_rows.perturbation if cand_rows is not None else [])]
        logger.info(
            f"  centred d on the candidate median ({len(cand_rows) if cand_rows is not None else 0} genes); "
            f"shift for {effect_sort_col} = {float(cand_rows[effect_sort_col].median()) if cand_rows is not None and not cand_rows.empty else float('nan'):+.4f}"
            f"  (unlabelled median {float(unlabelled_rows[effect_sort_col].median()) if not unlabelled_rows.empty else float('nan'):+.4f})")
        p_eff = signature_pert_results_save_dir / f"LUAD_signature_scores_{group_name}_effect_size.csv"
        effect_df.to_csv(p_eff, index=False)
        logger.info(f"Saved Cohen's d / AUC scores -> {p_eff}")
        cand_eff = candidates_only(effect_df)
        if cand_eff is not None and not cand_eff.empty:
            p_eff_c = signature_pert_results_save_dir / f"LUAD_signature_scores_{group_name}_effect_size_candidate.csv"
            cand_eff.sort_values(effect_sort_col, ascending=False).to_csv(p_eff_c, index=False)
            logger.info(f"Saved Cohen's d / AUC candidate scores -> {p_eff_c}")
        d = effect_df["d_cyto_minus_exhaust"]
        a = effect_df["auc_cyto_minus_exhaust"]
        logger.info(f"  d(cyto-exhaust):   median {d.median():+.3f}, "
                    f"range {d.min():+.3f}..{d.max():+.3f}, "
                    f"|d|>0.2 for {int((d.abs() > 0.2).sum())}/{len(d)} perturbations")
        logger.info(f"  AUC(cyto-exhaust): median {a.median():.3f}, "
                    f"range {a.min():.3f}..{a.max():.3f}, "
                    f"|AUC-0.5|>0.05 for {int(((a - 0.5).abs() > 0.05).sum())}/{len(a)}")
        logger.info("  NOTE: this AUC is per perturbation -- P(a perturbed cell scores "
                    "above a control cell). The RANKING AUC (does the model put known "
                    "favourable genes above unfavourable ones) needs EXPECTED_DIRECTION "
                    "and is computed afterwards by "
                    "marson2025_scripts/analysis/candidate_spearman_by_run.py.")

    if not zscore_robust_results_df.empty:
        p_rob = signature_pert_results_save_dir / f"LUAD_signature_scores_{group_name}_zscore_robust.csv"
        zscore_robust_results_df.to_csv(p_rob, index=False)
        logger.info(f"Saved robust (median/MAD) z-score scores -> {p_rob}")
        robust_candidates = candidates_only(zscore_robust_results_df)
        if robust_candidates is not None and not robust_candidates.empty:
            robust_candidates.sort_values("cyto_minus_exhaust_zscore", ascending=False).to_csv(
                signature_pert_results_save_dir /
                f"LUAD_signature_scores_{group_name}_zscore_robust_candidate.csv", index=False)
        net_zscores = zscore_results_df["cyto_minus_exhaust_zscore"]
        net_zscores_robust = zscore_robust_results_df["cyto_minus_exhaust_zscore"]
        logger.info(f"  z-score offset check: %negative mean/SD {100*(net_zscores<0).mean():.0f}% "
                    f"vs robust {100*(net_zscores_robust<0).mean():.0f}%; median net "
                    f"{net_zscores.median():+.3f} vs {net_zscores_robust.median():+.3f}")

    if not zscore_results_df.empty:
        csv_path = signature_pert_results_save_dir / f"LUAD_signature_scores_{group_name}_zscore.csv"
        zscore_results_df.to_csv(csv_path, index=False)
        logger.info(f"Saved z-score scores to {csv_path}")
        zscore_candidate_df = candidates_only(zscore_results_df)
        if zscore_candidate_df is not None:
            csv_path = signature_pert_results_save_dir / f"LUAD_signature_scores_{group_name}_zscore_candidate.csv"
            zscore_candidate_df.to_csv(csv_path, index=False)
            logger.info(f"Saved candidate z-scores to {csv_path}")

    # =========================================================================
    # 8. LOG TOP HITS
    # =========================================================================
    logger.info(f"\n=== TOP 10 CYTOTOXICITY-ENHANCING [{group_name}] (REEP5 corrected) ===")
    for _, r in results_df.head(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"Δcyto={r['delta_cyto']:+.4f}  "
                    f"Δexhaust={r['delta_exhaust']:+.4f}  "
                    f"net={r['cyto_minus_exhaust_delta']:+.4f}")

    logger.info(f"\n=== TOP 10 EXHAUSTION-INDUCING [{group_name}] (REEP5 corrected) ===")
    for _, r in results_df.tail(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"Δcyto={r['delta_cyto']:+.4f}  "
                    f"Δexhaust={r['delta_exhaust']:+.4f}  "
                    f"net={r['cyto_minus_exhaust_delta']:+.4f}")

    logger.info(f"\n=== TOP 10 CYTOTOXICITY-ENHANCING [{group_name}] (EMC7 corrected) ===")
    for _, r in emc7_results_df.head(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"Δcyto={r['delta_cyto']:+.4f}  "
                    f"Δexhaust={r['delta_exhaust']:+.4f}  "
                    f"net={r['cyto_minus_exhaust_delta']:+.4f}")

    logger.info(f"\n=== TOP 10 EXHAUSTION-INDUCING [{group_name}] (EMC7 corrected) ===")
    for _, r in emc7_results_df.tail(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"Δcyto={r['delta_cyto']:+.4f}  "
                    f"Δexhaust={r['delta_exhaust']:+.4f}  "
                    f"net={r['cyto_minus_exhaust_delta']:+.4f}")

    logger.info(f"\n=== TOP 10 CYTOTOXICITY-ENHANCING [{group_name}] (RAW) ===")
    for _, r in raw_results_df.head(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"Δcyto={r['delta_cyto']:+.4f}  "
                    f"Δexhaust={r['delta_exhaust']:+.4f}  "
                    f"net={r['cyto_minus_exhaust_delta']:+.4f}")

    logger.info(f"\n=== TOP 10 EXHAUSTION-INDUCING [{group_name}] (RAW) ===")
    for _, r in raw_results_df.tail(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"Δcyto={r['delta_cyto']:+.4f}  "
                    f"Δexhaust={r['delta_exhaust']:+.4f}  "
                    f"net={r['cyto_minus_exhaust_delta']:+.4f}")
    if not zscore_results_df.empty:
        if effect_rows and "dg_cyto_minus_exhaust" in effect_df.columns:
            # Same layout as the Z-SCORE block, one standardiser down: each gene's shift
            # divided by its spread ACROSS CELLS, averaged within the panel, then subtracted.
            panel_d_col = effect_df.sort_values("dg_cyto_minus_exhaust", ascending=False)
            logger.info(f"\n=== TOP 10 CYTOTOXICITY-ENHANCING [{group_name}] (COHEN'S D) ===")
            for _, r in panel_d_col.head(10).iterrows():
                logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                            f"cyto_d={r['dg_cyto']:+.4f}  "
                            f"exhaust_d={r['dg_exhaust']:+.4f}  "
                            f"net_d={r['dg_cyto_minus_exhaust']:+.4f}")
            logger.info(f"\n=== TOP 10 EXHAUSTION-INDUCING [{group_name}] (COHEN'S D) ===")
            for _, r in panel_d_col.tail(10).iterrows():
                logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                            f"cyto_d={r['dg_cyto']:+.4f}  "
                            f"exhaust_d={r['dg_exhaust']:+.4f}  "
                            f"net_d={r['dg_cyto_minus_exhaust']:+.4f}")

        logger.info(f"\n=== TOP 10 CYTOTOXICITY-ENHANCING [{group_name}] (Z-SCORE) ===")
        for _, r in zscore_results_df.head(10).iterrows():
            logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                        f"cyto_z={r['cyto_zscore']:+.4f}  "
                        f"exhaust_z={r['exhaust_zscore']:+.4f}  "
                        f"net_z={r['cyto_minus_exhaust_zscore']:+.4f}")
        logger.info(f"\n=== TOP 10 EXHAUSTION-INDUCING [{group_name}] (Z-SCORE) ===")
        for _, r in zscore_results_df.tail(10).iterrows():
            logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                        f"cyto_z={r['cyto_zscore']:+.4f}  "
                        f"exhaust_z={r['exhaust_zscore']:+.4f}  "
                        f"net_z={r['cyto_minus_exhaust_zscore']:+.4f}")

    # =========================================================================
    # 9. PER-PERTURBATION GENE-LEVEL CSV (signature genes only)
    # =========================================================================
    logger.info(f"Generating per-perturbation gene CSVs for group '{group_name}'...")
    gene_csv_dir = signature_pert_results_save_dir / f"gene_scores_{group_name}"
    gene_csv_dir.mkdir(parents=True, exist_ok=True)
    for pert_key in all_to_score:
        pred_vec = pred_cache.get(pert_key)
        if pred_vec is None:
            continue
        gene_rows = []
        for gene in cytotoxicity_signature + exhaustion_signature:
            if gene not in gene2idx:
                continue
            idx      = gene2idx[gene]
            ctrl_val = ctrl_mean_pert_space[idx]
            pred_val = pred_vec[idx]
            delta    = pred_val - ctrl_val
            gene_rows.append({
                "gene":      gene,
                "gene_type": gene_type(gene),
                "ctrl_mean": round(float(ctrl_val), 6),
                "pred_mean": round(float(pred_val), 6),
                "delta":     round(float(delta),    6),
            })
        pd.DataFrame(gene_rows).to_csv(
            gene_csv_dir / f"{pert_key}_gene_scores.csv", index=False
        )

    # =========================================================================
    # 10. PLOTS
    # =========================================================================
    # Every scatter and bar for this group, across the four corrections and both gene sets.
    make_cyto_plots(
        {"reep5": results_df, "emc7": emc7_results_df, "raw": raw_results_df},
        zscore_results_df,
        plots_save_dir, f"LUAD_{group_name}", f"CD8 LUAD ({group_name})", "pool_size=1000",
        dscore_df=(effect_df if effect_rows else None),
    )

# Cross-dataset comparison: LUAD "all" vs GSE ctrl, once per correction.
# Previously this ran only on the ACTB frame, so the raw / RPL13A / z-score agreements were
# never written even though every input was already in memory. The z-score row is the one
# worth reading: it is the only correction whose ranking is not a monotone shift of the raw.
if "all" in all_group_results:
    cmp_specs = [
        ("reep5",   "cyto_minus_exhaust_delta",  "REEP5 baseline"),
        ("emc7", "cyto_minus_exhaust_delta",  "EMC7 baseline"),
        ("raw",    "cyto_minus_exhaust_delta",  "Raw baseline"),
        ("zscore", "cyto_minus_exhaust_zscore", "Z-score"),
    ]
    gse_dfs = {
        "reep5":   gse_reep5_results_df,
        "emc7": gse_emc7_results_df,
        "raw":    gse_raw_results_df,
        "zscore": gse_zscore_results_df,
    }
    for mode, net_col, mode_label in cmp_specs:
        luad_df = all_group_results["all"].get(mode)
        gse_df  = gse_dfs.get(mode)
        if luad_df is None or gse_df is None or luad_df.empty or gse_df.empty:
            logger.warning(f"Skipping comparison for {mode_label}, missing data")
            continue
        if net_col not in luad_df.columns or net_col not in gse_df.columns:
            logger.warning(f"Skipping comparison for {mode_label}, missing column {net_col}")
            continue
        # Canonical axis token so the scatters file alongside everything else.
        tag = f"{mode}_cyto_vs_exhaust"
        luad_idx = (luad_df.set_index("perturbation")[[net_col]]
                    .rename(columns={net_col: "luad_net"}))
        gse_idx  = (gse_df.set_index("perturbation")[[net_col, "split"]]
                    .rename(columns={net_col: "gse_net"}))
        comparison_df = luad_idx.join(gse_idx, how="inner").reset_index()
        if comparison_df.empty:
            logger.warning(f"Skipping comparison for {mode_label}, no shared perturbations")
            continue
        comparison_df["rank_luad"] = comparison_df["luad_net"].rank(ascending=False)
        comparison_df["rank_gse"]  = comparison_df["gse_net"].rank(ascending=False)
        comparison_df["rank_diff"] = comparison_df["rank_luad"] - comparison_df["rank_gse"]
        comp_path = gse_signature_pert_results_save_dir / f"LUAD_vs_GSE_comparison_{tag}.csv"
        comparison_df.sort_values("gse_net", ascending=False).to_csv(comp_path, index=False)
        logger.info(f"Saved cross-dataset comparison ({mode_label}) to {comp_path}")

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(comparison_df["luad_net"], comparison_df["gse_net"], alpha=0.7, s=50, zorder=3)
        label_mask = comparison_df["split"].isin({"test", "external", "candidate"})
        for _, row in comparison_df[label_mask].iterrows():
            gene = row["perturbation"].replace("+ctrl", "")
            ax.annotate(gene, (row["luad_net"], row["gse_net"]),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, color="gray", lw=0.7, ls="--", alpha=0.5)
        ax.axvline(0, color="gray", lw=0.7, ls="--", alpha=0.5)
        lims = [min(comparison_df[["luad_net", "gse_net"]].min()),
                max(comparison_df[["luad_net", "gse_net"]].max())]
        ax.plot(lims, lims, color="gray", lw=0.8, ls=":", alpha=0.5, label="y=x")
        ax.set_xlabel(f"Net Score (LUAD ctrl, all cells, {mode_label})", fontsize=12)
        ax.set_ylabel(f"Net Score (GSE119450 ctrl, {mode_label})", fontsize=12)
        ax.set_title(f"Cross-Dataset Comparison: LUAD vs GSE119450 ctrl\n({mode_label})", fontsize=12)
        ax.legend(fontsize=9)
        plt.tight_layout()
        comp_scatter_path = route(gse_plots_save_dir / f"LUAD_vs_GSE_comparison_scatter_{tag}.png")
        fig.savefig(comp_scatter_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved comparison scatter ({mode_label}) to {comp_scatter_path}")

logger.info(f"\nDone. All results in: {signature_pert_results_save_dir}")