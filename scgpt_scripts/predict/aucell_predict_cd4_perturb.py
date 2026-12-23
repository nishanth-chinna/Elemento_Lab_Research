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


# Run-specific parameters. Passed on the command line so one submit script can drive the
# whole grid; the defaults reproduce the previous hardcoded values.
#   python perturbation_predict_cd4_perturb.py --condition rest --lr 1e-5 [--scgenept]
ap = argparse.ArgumentParser(description="Score perturbation predictions on CD4 LUAD.")
ap.add_argument("--condition", default="rest", choices=["rest", "stim8hr", "stim48hr"],
                 help="stimulation condition / GEARS dataset the model was trained on")
ap.add_argument("--lr", default="1e-5",
                 help="learning rate of the fine-tuned model to load. Must be spelled the "
                      "same way it was passed to the fine-tune script, since it is part of "
                      "the directory name.")
ap.add_argument("--seed", type=int, default=42,
                help="evaluation seed. Controls the two draws predict makes: the fixed "
                     "cell pool and the N_RANDOM_EXTERNAL external gene sample. 42 "
                     "reproduces every run made before this flag existed. Inference itself "
                     "is deterministic (model.eval + no_grad), so this changes WHICH cells "
                     "and WHICH cohort a model is scored against, not the forward pass.")
ap.add_argument("--data-tag", default="",
                help="Selects which FILTERED dataset to use, and is carried into BOTH the "
                     "GEARS data path and the output directory name. Empty (default) "
                     "reproduces v1 exactly: data/cd4_perturb_data/cd4_perturb_<cond> and "
                     "results/cd4_perturb/scgpt/<v1|v2|v3>/cd4_perturb_<cond>_perturbation_results_<lr>. --data-tag v2 "
                     "uses cd4_perturb_<cond>_v2 (311 perturbations incl. the curated "
                     "signature arm) and writes to a SEPARATE results dir, so no v1 run is "
                     "overwritten. This matters for the candidate rho: in v1 only 6 of the "
                     "58 expected-direction candidates are in the dataset at all (2 train, "
                     "4 test) and 52 are absent, so rho measures literature agreement for "
                     "genes that were never measured. v2 raises that to ~31.")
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

# Must match the finetune run exactly: the tag selects the GEARS dataset AND the
# results directory the fine-tuned weights were written to.
_dtag = args.data_tag.strip()
DATA_NAME = f"cd4_perturb_{args.condition}" + (f"_{_dtag}" if _dtag else "")


# Canonicalised the same way the fine-tune script does, so this resolves to the directory
# that run created no matter which spelling of the learning rate was used for either.
try:
    float(args.lr)
except ValueError:
    ap.error(f"--lr must be a number, got {args.lr!r}")
lr_tag            = lr_to_tag(args.lr)
condition         = args.condition
using_scGenePT    = args.scgenept
use_pretrained    = args.pretrained
# Fast end-to-end validation: score only a few perturbations per split instead of all ~500,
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
home = os.path.expanduser('~/.local/lib/python3.11/site-packages')
base = '/opt/ohpc/pub/software/anaconda3/2023.09-0/lib/python3.11/site-packages'
conda_env = '" + os.environ.get("PROJECT_ROOT", ".") + "/scgpt_conda/lib/python3.11/site-packages'
if base in sys.path: sys.path.remove(base)
if home in sys.path: sys.path.remove(home)
if conda_env not in sys.path: sys.path.append(conda_env)
sys.path.append(home)
sys.path.append(base)

if using_scGenePT:
    scgenept_path = '" + os.environ.get("PROJECT_ROOT", ".") + "/scGenePT'
    if scgenept_path not in sys.path:
        sys.path.insert(0, scgenept_path)
    # Deliberately not hoisted to the top: these are conditional on --scgenept, so a
    # plain scGPT run would import a package it does not need and fail outright where
    # the scGenePT checkout is absent. They also depend on the sys.path.insert two
    # lines above, which has not run yet at module scope.
    from models.scGenePT import scGenePT          # was: scgenept.models.scGenePT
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
set_seed(args.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

# =============================================================================
# CONFIGURATION: edit paths here
# =============================================================================

# Suffix for the run directory. Finetune and predict share one directory per config, so a
# reproducibility re-run needs its own; the tag has to reach the model path as well as the
# output path, or predict would score the original weights and write them somewhere new.
run_suffix = ""
if args.run_tag:
    if not args.run_tag.replace("_", "").replace("-", "").isalnum():
        sys.exit(f"--run-tag must be alphanumeric with - or _ (got '{args.run_tag}')")
    run_suffix = f"_{args.run_tag}"

# Group dir must match the analysis globs: results/cd4_perturb/scgpt/{v1,v2,v3,seeds,scgenept}/
_grp = "scgenept" if using_scGenePT else ("seeds" if run_suffix else (_dtag or "v1"))
_res = f"../../../results/cd4_perturb/scgpt/{_grp}"
if using_scGenePT:
    FINETUNED_MODEL_DIR = Path(f"{_res}/{DATA_NAME}_scgenept_perturbation_results_{lr_tag}{run_suffix}/models")
else:
    FINETUNED_MODEL_DIR = Path(f"{_res}/{DATA_NAME}_perturbation_results_{lr_tag}{run_suffix}/models")
PRETRAINED_MODEL_DIR = Path("../../../scGPT_human")
GEARS_DATA_DIR       = Path("../../../data/cd4_perturb_data/")
CD4_LUAD_H5AD        = Path("../../../data/CD4_LUAD_data/CD4_raw_data.h5ad")
# The pretrained baseline answers the control question nothing else here does: fine-tuning
# clearly improves the held-out metric, but nobody has checked whether it improves the
# DOWNSTREAM LUAD ranking, which is the thing being used. It has no learning rate, so the
# directory is named without one and cannot collide with a fine-tuned run.
arch_tag = "scgenept_" if using_scGenePT else ""
if use_pretrained:
    SAVE_DIR = Path(os.getcwd()) / f"{_res}/{DATA_NAME}_{arch_tag}pretrained_perturbation_results{run_suffix}"
else:
    SAVE_DIR = Path(os.getcwd()) / f"{_res}/{DATA_NAME}_{arch_tag}perturbation_results_{lr_tag}{run_suffix}"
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
use_fast_transformer = False
MLM, CLS, CCE, MVC, ECS = True, False, False, False, False
cell_emb_style     = "cls"
mvc_decoder_style  = "inner product, detach"

# obs column holding the CD4 LUAD cluster labels used for stratification.
# 'cell_type' holds coarse labels ('Exh', 'Tregs', ...); 'cell_type_fine' holds
# the 'CD4.N | label' cluster names that CELL_TYPE_GROUPS is keyed on.
CELL_TYPE_COL = "cell_type_fine"

# Control cells per perturbation. The pool is drawn ONCE per group without replacement and
# reused for the REEP5/EMC7 baselines and every perturbation, so deltas are paired and shared
# composition noise cancels -- a small fixed pool beats a large resampled one.
POOL_SIZE = 300

# =============================================================================
# SIGNATURE GENE LISTS
# =============================================================================

cytotoxicity_signature = ["PRF1", "GNLY", "NKG7", "GZMB", "GZMA", "GZMH", "CST7", "CTSW", "IFNG"]
mem_eff_signature = ["IL7R", "CXCR3", "TBX21", "IFNG", "TNF", "CCL3", "CCL4", "GZMK", "CD40LG"]
exhaustion_signature = ["PDCD1", "CXCL13", "TOX", "CTLA4", "TIGIT", "HAVCR2", "LAG3", "ENTPD1", "TNFRSF9", "RGS1", "RGS2", "DUSP4", "BTLA", "CD200", "IL21"]
naive_cm_signature = ["CCR7", "TCF7", "LEF1", "SELL", "IL7R", "LTB"]
treg_signature = ["FOXP3", "IL2RA", "CTLA4", "IKZF2", "TNFRSF18", "TIGIT"]
signature_genes = list(dict.fromkeys(
    cytotoxicity_signature + mem_eff_signature + exhaustion_signature + naive_cm_signature + treg_signature
))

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

N_RANDOM_EXTERNAL = 250   # number of genes to randomly sample from pert_data gene space
RANDOM_SEED       = args.seed   # evaluation seed; see --seed

candidate_genes = [
    # CD4 T cell biology (transcription factors, checkpoints, signaling)
    'TBX21', 'FOXP3', 'BCL6', 'TOX', 'TCF7',
    'NR4A1', 'NR4A2', 'NR4A3', 'PRDM1', 'IRF4', 'BATF',
    'PTPN2', 'PTPN22', 'PDCD1', 'CTLA4', 'LAG3', 'TIGIT',
    'TOX2', 'ENTPD1', 'HAVCR2', 'ICOS', 'CD28',
    # CD4 exhaustion / dysfunction markers
    'SOCS1', 'LCP2', 'CD5', 'DGKZ', 'MEF2D',

    # Brakes on effector function -- KO expected FAVOURABLE
    'TNFAIP3', 'CBLB', 'RASA2', 'TCEB2', 'ELOB', 'CUL5', 'ARID1A', 'MED12',
    'TMEM222', 'RNF20', 'UBASH3A', 'DGKA', 'TET2', 'SUV39H1', 'FLI1', 'ZC3H12A',

    # Required for TCR signalling / costimulation / memory -- KO expected UNFAVOURABLE
    'ZAP70', 'LAT', 'VAV1', 'RHOH', 'ITK', 'PLCG1', 'GRAP2', 'CD247', 'LCK',
    'CARD11', 'BCL10', 'MALT1', 'RELA',
    'IL2RB', 'IL2RG', 'JAK1', 'JAK3', 'STAT5B', 'MYB',
]
# REEP5 and EMC7 are deliberately NOT candidates -- they are scored separately as the
# housekeeping baselines.
candidate_genes = list(dict.fromkeys(candidate_genes))
candidate_perts = [f"{g}+ctrl" for g in candidate_genes]

# =============================================================================
# OUTPUT DIRECTORIES
# =============================================================================
plots_save_dir                = SAVE_DIR / "CD4_LUAD/plots"
signature_pert_results_save_dir = SAVE_DIR / "CD4_LUAD/signature_pert_results"
for d in [plots_save_dir, signature_pert_results_save_dir]:
    d.mkdir(parents=True, exist_ok=True)

screen_plots_save_dir                  = SAVE_DIR / "cd4_perturb_ctrl/plots"
screen_signature_pert_results_save_dir = SAVE_DIR / "cd4_perturb_ctrl/signature_pert_results"
for d in [screen_plots_save_dir, screen_signature_pert_results_save_dir]:
    d.mkdir(parents=True, exist_ok=True)

logger = scg.logger
scg.utils.add_file_handler(logger, SAVE_DIR / "run_LUAD_scoring.log")
logger.info(f"Running on {time.strftime('%Y-%m-%d %H:%M:%S')}")
logger.info(f"Saving to: {SAVE_DIR}")

# =============================================================================
# 1. LOAD GEARS PERT_DATA
# =============================================================================
logger.info("Loading cd4_perturb pert_data...")
pert_data = PertData(str(GEARS_DATA_DIR))
pert_data.load(data_path=str(GEARS_DATA_DIR / DATA_NAME))
pert_data.prepare_split(split="simulation", seed=1)
pert_data.get_dataloader(batch_size=32, test_batch_size=eval_batch_size)

pert_gene_list = pert_data.gene_names.values.tolist()
n_pert_genes   = len(pert_gene_list)
gene2idx       = {gene: idx for idx, gene in enumerate(pert_gene_list)}

# A candidate only gets scored if it survived preprocessing into the model's gene space.
# In v1 this failed silently for RPL13A; log it here so a missing gene is visible up front.
missing_candidates = [g for g in candidate_genes if g not in gene2idx]
logger.info(f"Candidate genes: {len(candidate_genes)} requested, "
            f"{len(candidate_genes) - len(missing_candidates)} present in the gene space")
if missing_candidates:
    logger.warning(f"Candidates NOT in the gene space, will be skipped "
                   f"({len(missing_candidates)}): {sorted(missing_candidates)}")
logger.info(f"pert_gene_list length: {n_pert_genes}")

# =============================================================================
# 2. LOAD CD4 LUAD CONTROL DATA
# =============================================================================
logger.info("Loading CD4 LUAD control data...")
CD4_ctrl_adata = sc.read_h5ad(CD4_LUAD_H5AD)
CD4_ctrl_adata.var['gene_name'] = CD4_ctrl_adata.var_names
logger.info(f"CD4 LUAD adata before filtering: {CD4_ctrl_adata.shape}")
sc.pp.filter_cells(CD4_ctrl_adata, min_genes=200)
sc.pp.filter_genes(CD4_ctrl_adata, min_cells=3)
sc.pp.normalize_total(CD4_ctrl_adata, target_sum=1e4)
sc.pp.log1p(CD4_ctrl_adata)

sig_genes   = signature_genes
genes_to_keep = [g for g in pert_gene_list if g in CD4_ctrl_adata.var["gene_name"].tolist()]
CD4_ctrl_adata = CD4_ctrl_adata[:, CD4_ctrl_adata.var["gene_name"].isin(genes_to_keep)].copy()
logger.info(f"CD4 LUAD adata after gene filter: {CD4_ctrl_adata.shape}")

avail = set(CD4_ctrl_adata.var["gene_name"].tolist())
logger.info(f"Sig genes present : {[g for g in sig_genes if g in avail]}")
logger.info(f"Sig genes missing : {[g for g in sig_genes if g not in avail]}")

# Print exact cell type names for reference
if CELL_TYPE_COL in CD4_ctrl_adata.obs.columns:
    logger.info(f"Cell types ({CELL_TYPE_COL}):\n"
                f"{CD4_ctrl_adata.obs[CELL_TYPE_COL].value_counts().to_string()}")
else:
    logger.warning(f"'{CELL_TYPE_COL}' not in obs, cell-type stratification will be skipped. "
                   f"Available obs columns: {CD4_ctrl_adata.obs.columns.tolist()}")

# Align CD4 data to pert_data gene space
ctrl_var_names  = CD4_ctrl_adata.var["gene_name"].tolist()
ctrl_gene_to_idx = {g: i for i, g in enumerate(ctrl_var_names)}
common_genes    = [g for g in pert_gene_list if g in ctrl_gene_to_idx]
ctrl_indices    = [ctrl_gene_to_idx[g] for g in common_genes]
CD4_ctrl_aligned_full = CD4_ctrl_adata[:, ctrl_indices].copy()
logger.info(f"CD4 shape before alignment: {CD4_ctrl_adata.shape} | "
            f"Aligned CD4 shape: {CD4_ctrl_aligned_full.shape} | "
            f"Genes matched: {len(common_genes)}/{n_pert_genes}")

# Raw observed control expression in pert_data gene space, over ALL cells rather than the
# fixed pool. It feeds the fill value for genes missing from LUAD, the ctrl_mean CSV column
# and the "raw" signature baseline, all of which want the lowest-variance estimate. Pairing
# it to the pool would help only the baseline, which is a per-group constant and never
# changes a ranking. Use REEP5/EMC7 for paired comparisons.
CD4_ctrl_df = CD4_ctrl_adata.to_df()
CD4_ctrl_df.columns = CD4_ctrl_adata.var["gene_name"].tolist()
ctrl_mean_pert_space = np.zeros(n_pert_genes, dtype=np.float32)
for i, gene in enumerate(pert_gene_list):
    if gene in CD4_ctrl_df.columns:
        ctrl_mean_pert_space[i] = CD4_ctrl_df[gene].mean()
logger.info(f"ctrl_mean_pert_space: shape={ctrl_mean_pert_space.shape}, "
            f"non-zero={np.count_nonzero(ctrl_mean_pert_space)}/{n_pert_genes}")

# =============================================================================
# 2b. PREPARE CD4 SCREEN CONTROL CELLS (in-distribution)
# =============================================================================
logger.info("Preparing CD4 screen control cells (in-distribution)...")
screen_ctrl_mask_global      = pert_data.adata.obs['condition'] == 'ctrl'
screen_ctrl_adata_full = pert_data.adata[screen_ctrl_mask_global].copy()
if 'gene_name' not in screen_ctrl_adata_full.var.columns:
    screen_ctrl_adata_full.var['gene_name'] = screen_ctrl_adata_full.var_names
logger.info(f"CD4 screen ctrl cells: {screen_ctrl_adata_full.n_obs}, genes: {screen_ctrl_adata_full.n_vars}")
screen_ctrl_df_global         = screen_ctrl_adata_full.to_df()
screen_ctrl_df_global.columns = screen_ctrl_adata_full.var['gene_name'].tolist()
screen_ctrl_mean_global       = np.zeros(n_pert_genes, dtype=np.float32)
for i, gene in enumerate(pert_gene_list):
    if gene in screen_ctrl_df_global.columns:
        screen_ctrl_mean_global[i] = screen_ctrl_df_global[gene].mean()
logger.info(f"screen_ctrl_mean_global: non-zero={np.count_nonzero(screen_ctrl_mean_global)}/{n_pert_genes}")

# Cell type stratification groups. Values must match CD4_ctrl_adata.obs[CELL_TYPE_COL]
# exactly, verified against the 13 clusters in CD4_raw_data.h5ad; trailing counts are pre-QC.
# This atlas has no NKT and no FGFBP2/GNLY cytotoxic cluster.
CELL_TYPE_GROUPS = {
    "exhausted": ['CD4.10 | Exh'],                        #  1,390 cells
    # Kept separate from "exhausted": progenitor cells retain proliferative capacity and are
    # the checkpoint-blockade-responsive pool, so a hit here differs from one on terminal cells.
    "pre_exhausted": ['CD4.9 | Pre-exh'],                 #  1,612 cells
    "mem_eff":   ['CD4.2 | CCL5+ mem/eff',                # 19,356
                  'CD4.7 | CCL4+ mem/eff',                #  3,224
                  'CD4.8 | GZMB+ mem/eff'],               #  1,700  (24,280 total)
    "treg":      ['CD4.4 | Tregs'],                       # 10,249 cells
    "all":       None,   # use all cells                  # 79,854 cells
}


# =============================================================================
# 3. LOAD MODEL
# =============================================================================
logger.info("Loading model...")
model_config_file = PRETRAINED_MODEL_DIR / "args.json"
vocab_file        = PRETRAINED_MODEL_DIR / "vocab.json"
# args.json and vocab.json always come from the pretrained release; only the weights differ.
model_file        = (PRETRAINED_MODEL_DIR if use_pretrained else FINETUNED_MODEL_DIR) / "best_model.pt"
if use_pretrained:
    logger.info("PRETRAINED BASELINE: scoring the un-fine-tuned base model. "
                f"--lr ({lr_tag}) is ignored.")
    if using_scGenePT:
        # scGenePT's GO-embedding layers do not exist in the scGPT release, so they stay at
        # their random initialisation here. This baseline is therefore "scGPT weights inside
        # the scGenePT architecture", not a pretrained scGenePT -- no such checkpoint exists.
        logger.warning("scGenePT + --pretrained: the GO-embedding layers are randomly "
                       "initialised, since the scGPT release contains no weights for them.")
else:
    logger.info(f"Fine-tuned model, condition={condition}, lr={lr_tag}")
if not model_file.exists():
    raise FileNotFoundError(f"No model checkpoint at {model_file}")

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

embsize      = model_configs["embsize"]
nhead        = model_configs["nheads"]
d_hid        = model_configs["d_hid"]
nlayers      = model_configs["nlayers"]
n_layers_cls = model_configs["n_layers_cls"]
ntokens      = len(vocab)

if using_scGenePT:
    logger.info("Using scGenePT model with GO-C embeddings...")
    models_dir = "" + os.environ.get("PROJECT_ROOT", ".") + "/scGenePT/models/"
    model_type = "scgenept_go_c_gpt_concat"  # GO Cellular Component, concatenation mode
    dataset_genes = pert_data.adata.var["gene_name"].tolist()
    embs_to_include = get_embs_to_include(model_type)
    go_embs, go_emb_type, go_emb_dim, found_genes_go = initialize_go_embeddings(
        embs_to_include, dataset_genes, vocab, model_type, models_dir
    )
    logger.info(f"GO-C embedding coverage: {len(found_genes_go)}/{len(dataset_genes)} genes "
                f"({100*len(found_genes_go)/len(dataset_genes):.1f}%)")
    model = scGenePT(
        ntoken=ntokens,
        d_model=embsize,
        nhead=nhead,
        d_hid=d_hid,
        nlayers=nlayers,
        nlayers_cls=n_layers_cls,
        n_cls=1,
        vocab=vocab,
        n_perturbagens=2,
        dropout=dropout,
        pad_token=pad_token,
        pad_value=pad_value,
        pert_pad_id=pert_pad_id,
        use_fast_transformer=use_fast_transformer,
        embs_to_include=embs_to_include,
        genept_embs=None,
        genept_emb_type=None,
        genept_emb_size=None,
        go_embs_to_include=go_embs,
        go_emb_type=go_emb_type,
        go_emb_size=go_emb_dim,
    )
else:
    logger.info("Using standard TransformerGenerator model...")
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
# NOTE: uses the module-level CD4_ctrl_aligned, which is swapped per group below
# =============================================================================
CD4_ctrl_aligned       = CD4_ctrl_aligned_full        # default; overridden in stratification loop
screen_ctrl_aligned = screen_ctrl_adata_full    # used by predict_screen()

# Fixed control-cell pools. Built once per group (see fixed_cell_sample) and read
# by predict_luad()/predict_screen(); assigned below before any prediction runs.
CD4_ctrl_pool    = None
screen_ctrl_pool = None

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

def predict_luad(pert_key: str) -> Optional[np.ndarray]:
    """
    Run model.pred_perturb for a single perturbation using the fixed CD4_ctrl_pool.
    The pool is drawn once per group, so all perturbations and the REEP5/EMC7
    baselines share the same cells.
    Returns mean predicted expression in pert_data gene space, or None.
    """
    aligned_gene_list = CD4_ctrl_pool.var['gene_name'].tolist()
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
        dataset = cell_graphs_for(pert_gene_only, CD4_ctrl_pool, aligned_gene_list, device)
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

def predict_screen(pert_key: str) -> Optional[np.ndarray]:
    """
    Run model.pred_perturb using the fixed CD4 screen ctrl pool (in-distribution).
    CD4 screen ctrl is already in pert_data gene space, so output is always
    shape (n_pert_genes,) with no partial-vector remapping needed.
    """
    screen_gene_list  = screen_ctrl_pool.var['gene_name'].tolist()
    pert_gene_only = [pert_key.split('+')[0]]
    for g in pert_gene_only:
        if g not in screen_gene_list:
            logger.warning(f"  '{g}' not in CD4 screen ctrl gene list, skipping {pert_key}")
            return None
    screen_gene_ids = np.array(
        [vocab[g] if g in vocab else vocab[pad_token] for g in screen_gene_list], dtype=int
    )
    try:
        dataset = cell_graphs_for(pert_gene_only, screen_ctrl_pool, screen_gene_list, device)
    except Exception as e:
        logger.warning(f"  cell graph construction failed for {pert_key} (CD4 screen): {e}")
        return None
    loader = DataLoader(dataset, batch_size=eval_batch_size, shuffle=False)
    preds  = []
    with torch.no_grad():
        for batch_data in loader:
            batch_data.to(device)
            p = model.pred_perturb(batch_data, include_zero_gene, gene_ids=screen_gene_ids, amp=amp)
            preds.append(p.cpu().numpy())
    if len(preds) == 0:
        return None
    cells = np.concatenate(preds, axis=0)          # (n_pool_cells, n_pert_genes)
    raw_pred = cells.mean(axis=0)
    if raw_pred.shape[0] == n_pert_genes:
        # Keep the pool in the reduced transport space. The mean is what scoring consumes,
        # but the individual cells are what optimal transport needs and the only thing a
        # run produces that cannot be recovered without another 14 h of prediction.
        transport_cells_cache[pert_key] = transport_slice(cells)
        return raw_pred
    else:
        logger.warning(f"  Unexpected CD4 screen pred shape {raw_pred.shape} for {pert_key}")
        return None

# =============================================================================
# 5. AUCELL SCORING  (this script's only scoring; no z-scores, no d-scores)
# =============================================================================
# Why this script exists, and what it deliberately does NOT do.
#
# The original predict script scores panels as MEANS of panel-gene expression and then
# normalises those means -- z-scores across perturbations, Cohen's d, net axes. Three
# problems with that, all measured on the real data:
#   * A mean over panel genes is dominated by its best-expressed members. In the measured
#     CD4 data LAG3/HAVCR2/CTLA4 (86/77/72% detection) set the score and TOX/LAYN (2/3%)
#     contribute almost nothing, so a "panel" is really two or three genes.
#   * z-scoring divides by a spread estimate that COLLAPSES for a sparse panel. On the
#     measured data clean3 had a MAD of exactly 0 in one file and max |z| of 1590, and its
#     top hits were keratin and HOX genes -- divide-by-near-zero artefacts.
#   * Those normalisations are across perturbations, so a perturbation's score depends on
#     which other perturbations were in the run.
#
# AUCell has none of those properties: it is computed per cell, independently of every
# other cell and every other perturbation, by ranking the signature genes WITHIN that
# cell's own profile. Nothing is divided by a spread, and a lowly-expressed gene
# contributes on equal terms with a highly-expressed one because only rank matters.
#
# CD4 SCREEN PREDICTIONS ONLY, not LUAD. scGPT ignores the LUAD basal cells and emits the
# training profile -- 99.7% of a LUAD delta is a constant shared across perturbations --
# so AUCell over LUAD predictions would score one profile several hundred times. The
# CD4 screen ctrl pool is in-distribution and is where perturbation-specific variation lives.
#
# TWO DIFFERENCES FROM THE MEASURED-DATA SCORER (aucell_exhaustion.py), both forced by the
# data and both of which make the VALUES incomparable between the two while leaving the
# RANKINGS comparable:
#   1. Measured counts are integers, so that scorer ranks via an integer histogram. Model
#      output is continuous log-normalised expression (min 0.002, median 0.14, max 4.58);
#      rounding it to integers would leave ~5 distinct levels and destroy rank resolution.
#      Here ranking is by argsort, which is exact and cheap at POOL_SIZE cells.
#   2. Measured data is sparse and AUCell ranks within DETECTED genes. Predictions are
#      dense -- every gene has a nonzero value -- so maxRank is 5% of the whole gene space.

# maxRank as a fraction of the gene space. 0.05 is the AUCell default and is what the
# measured-data scorer uses, but it is WRONG for model predictions: a smoke test showed
# every exhaustion panel without LAG3 scoring exactly 0, because LAG3 at rank ~203 of
# 5,177 is the only exhaustion gene the model ever places inside the top 5%. The model
# ranks these genes far lower than the observed data does. Set from the rank diagnostic
# printed below rather than inherited.
AUCELL_MAX_RANK_FRAC = float(os.environ.get("AUCELL_MAX_RANK_FRAC", "0.05"))

AUCELL_SIGS = {
    "core6":       ["PDCD1", "TIGIT", "CTLA4", "HAVCR2", "ENTPD1", "TOX"],
    "exh8e":       ["LAG3", "PDCD1", "CTLA4", "HAVCR2", "TIGIT", "TOX", "LAYN", "ENTPD1"],
    "cd4_lit6":    ["CTLA4", "PDCD1", "CD200", "BTLA", "ENTPD1", "TIGIT"],
    "cd4_wide9":   ["CTLA4", "PDCD1", "CD200", "BTLA", "ENTPD1", "TIGIT", "CXCR6",
                    "LAYN", "TOX"],
    "mid6":        ["PDCD1", "ENTPD1", "CXCR6", "CD200", "BTLA", "TIGIT"],
    "checkpoint5": ["PDCD1", "CTLA4", "TIGIT", "HAVCR2", "LAG3"],
    # positive control: must separate conditions and respond to perturbation, or the
    # scoring is not working. Never interpreted as exhaustion.
    "activation":  ["IL2RA", "CD69", "MYC", "TNFRSF4", "IL2", "LTA", "CD38"],
    # kept ONLY as the negative control: NTC mean 0.0020 on measured data, so the floor
    # (-100%) is reachable by sampling and its rankings are noise. If it ever looks like
    # the best panel, something is wrong.
    "clean3":      ["PDCD1", "ENTPD1", "TIGIT"],
}


def aucell_dense(cells: np.ndarray, sig_cols: List[int],
                 max_rank_frac: float = AUCELL_MAX_RANK_FRAC) -> np.ndarray:
    """AUCell for a dense (n_cells, n_genes) matrix of continuous predictions.

    AUC = sum over signature genes inside the top maxRank of (maxRank - rank + 1),
    divided by maxRank * n_sig, so it lies in [0, 1] and is comparable across
    perturbations scored on the same signature.

    Ties are given their midpoint rank. Predictions are continuous so exact ties are rare,
    but the ctrl pool can repeat values and a tie-break by column order would make the
    score depend on gene ordering.
    """
    n_cells, n_genes = cells.shape
    nsig = len(sig_cols)
    out = np.zeros(n_cells, dtype=np.float32)
    if nsig == 0 or n_cells == 0:
        return out
    # Real AUCell ranks within DETECTED genes, and so does the measured-data scorer, which
    # works on CSR and never sees a zero. Ranking zeros too puts every undetected gene in
    # one huge tied block at the bottom and drags the signature genes down with it: in the
    # observed ctrl cells that reported PDCD1 at median rank 4,674 of 5,177, which mostly
    # means "zero in most cells" rather than "lowly expressed among what was detected".
    # Predictions are dense so this changes nothing for them; it matters for the observed
    # baseline, which must be computed the same way the measured pipeline computes it.
    n_det = (cells > 0).sum(axis=1)
    max_rank_per_cell = np.maximum(1, np.rint(max_rank_frac * n_det)).astype(np.int64)
    max_rank = max(1, int(round(max_rank_frac * n_genes)))
    order = np.argsort(-cells, axis=1, kind="stable")        # descending
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order,
                      np.broadcast_to(np.arange(1, n_genes + 1), cells.shape).copy(),
                      axis=1)
    # midpoint rank within each tied block, per cell
    for i in range(n_cells):
        v = cells[i]
        uniq, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        if len(uniq) < n_genes:
            r = ranks[i].astype(np.float64)
            sums = np.bincount(inv, weights=r, minlength=len(uniq))
            ranks_f = sums[inv] / cnt[inv]
        else:
            ranks_f = ranks[i].astype(np.float64)
        mr = int(max_rank_per_cell[i])
        sr = ranks_f[sig_cols]
        inside = sr <= mr
        if inside.any():
            out[i] = float((mr - sr[inside] + 1.0).sum() / (mr * nsig))
    return out


# Random gene sets of matched size, drawn ONCE so every perturbation is scored against
# the same null. Needed because the raw full-rank score turned out to be confounded: in a
# smoke test every panel ranked 8 perturbations in the identical order -- including
# clean3, the known-broken negative control, which had the LARGEST spread of all, and
# activation, which is meant to be a different axis. That is one global factor (how much a
# perturbation shifts the whole predicted profile), not panel-specific biology. Subtracting
# a size-matched random-set score removes it; what survives is what the panel adds over
# any arbitrary set of the same size.
N_NULL_SETS = 30
_null_rng = np.random.default_rng(RANDOM_SEED)
_NULL_SETS: Dict[int, List[List[int]]] = {}


def null_sets_for(size: int, n_genes: int) -> List[List[int]]:
    if size not in _NULL_SETS:
        _NULL_SETS[size] = [sorted(_null_rng.choice(n_genes, size=size, replace=False).tolist())
                            for _ in range(N_NULL_SETS)]
    return _NULL_SETS[size]


def aucell_for_cells(cells: np.ndarray, gene_list: List[str],
                     ko_gene: Optional[str] = None) -> Dict[str, float]:
    """Mean AUCell per signature for one perturbation's cell pool.

    LEAVE-ONE-OUT: if the knocked-out gene is itself a member of a signature it is dropped
    from that signature, exactly as loo_indices does for the panel means. Without it the
    panel scores its own knockdown -- on the measured data LAG3 knockout ranked 6th on
    exh8e, a panel containing LAG3.
    """
    idx = {g: i for i, g in enumerate(gene_list)}
    res = {}
    for name, genes in AUCELL_SIGS.items():
        members = [g for g in genes if g in idx and g != ko_gene]
        dropped = (ko_gene in genes) if ko_gene else False
        if not members:
            res[name] = np.nan
            res[f"{name}_n"] = 0
            continue
        cols_ = [idx[g] for g in members]
        v = aucell_dense(cells, cols_, AUCELL_MAX_RANK_FRAC)
        res[name] = float(v.mean())
        res[f"{name}_sd"] = float(v.std())
        res[f"{name}_n"] = len(members)
        res[f"{name}_loo"] = bool(dropped)
        # Full-ranking variant: maxRank = every gene, so the score is exactly
        # 1 - (mean percentile rank of the panel genes). Still per-cell and rank-based --
        # no z-scoring, no domination by the best-expressed member -- but without the
        # top-k cut, which does not apply here: in predicted cells only LAG3 of the
        # eleven exhaustion genes falls inside the top 5% (median ranks PDCD1 2,012,
        # TIGIT 2,584, TOX 3,082 of 5,177), so the strict score is 0 for every panel
        # that lacks LAG3. THIS is the column to rank on for predictions.
        vf = aucell_dense(cells, cols_, 1.0)
        res[f"{name}_full"] = float(vf.mean())
        # size-matched random-set null, same cells, same statistic
        nulls = [float(aucell_dense(cells, ns, 1.0).mean())
                 for ns in null_sets_for(len(members), cells.shape[1])]
        mu = float(np.mean(nulls))
        res[f"{name}_null"] = mu
        res[f"{name}_vsnull"] = res[f"{name}_full"] - mu
        # NON-PARAMETRIC, no z-score: how many of the N_NULL_SETS random sets the panel
        # beats, and the one-sided empirical p. A z here would divide by the null SD,
        # which is the kind of spread-denominator this project has been burned by; the
        # count answers the same question (is the panel better than an arbitrary set of
        # the same size?) without one, and is exact for 30 draws.
        res[f"{name}_beats"] = int(sum(res[f"{name}_full"] > n for n in nulls))
        res[f"{name}_p_emp"] = (1 + sum(n >= res[f"{name}_full"] for n in nulls)) / (
            len(nulls) + 1)
    return res


# =============================================================================
# 6. BUILD THE CELL POOL AND THE PERTURBATION LIST
# =============================================================================
# The pool is drawn ONCE, exactly as the original script does, so every perturbation and
# every baseline is predicted on the same cells and the deltas are paired.
screen_ctrl_pool = fixed_cell_sample(screen_ctrl_aligned, POOL_SIZE, label="CD4 screen ctrl")
pool_screen      = screen_ctrl_pool.n_obs
screen_gene_list = screen_ctrl_pool.var["gene_name"].tolist()
logger.info(f"CD4 screen ctrl pool: {pool_screen} cells x {len(screen_gene_list)} genes")
logger.info(f"AUCell maxRank fraction: {AUCELL_MAX_RANK_FRAC} "
            f"(= top {int(round(AUCELL_MAX_RANK_FRAC*len(screen_gene_list)))} genes)")

all_perts_in_data = [p for p in pert_data.adata.obs["condition"].unique()
                     if p != "ctrl" and "+ctrl" in p]
# MAX_PERTS caps the loop for a smoke test. Set as an environment variable rather than a
# flag because argparse already ran, inside the setup copied verbatim from the original
# predict script -- adding a flag there would mean diverging from it.
_cap = int(os.environ.get("MAX_PERTS", "0"))
if _cap:
    all_perts_in_data = all_perts_in_data[:_cap]
    logger.info(f"MAX_PERTS={_cap}: smoke test, scoring only the first {_cap}")
logger.info(f"In-dataset perturbations: {len(all_perts_in_data)}")


def predict_screen_cells(pert_key: str) -> Optional[np.ndarray]:
    """Per-cell predictions for the CD4 screen ctrl pool: (n_cells, n_pert_genes).

    Identical to predict_screen() except that it returns the FULL per-cell matrix instead
    of collapsing it to a mean. That matrix already existed inside predict_screen and was
    discarded; AUCell needs it, because the score is a rank taken within each cell.
    """
    gene = pert_key.split("+")[0]
    if gene not in screen_gene_list:
        logger.warning(f"  '{gene}' not in CD4 screen ctrl gene list, skipping {pert_key}")
        return None
    gene_ids = np.array([vocab[g] if g in vocab else vocab[pad_token]
                         for g in screen_gene_list], dtype=int)
    try:
        dataset = cell_graphs_for([gene], screen_ctrl_pool, screen_gene_list, device)
    except Exception as e:
        logger.warning(f"  cell graph construction failed for {pert_key}: {e}")
        return None
    loader = DataLoader(dataset, batch_size=eval_batch_size, shuffle=False)
    preds = []
    with torch.no_grad():
        for batch_data in loader:
            batch_data.to(device)
            preds.append(model.pred_perturb(batch_data, include_zero_gene,
                                            gene_ids=gene_ids, amp=amp).cpu().numpy())
    if not preds:
        return None
    return np.concatenate(preds, axis=0)


# =============================================================================
# 7. SCORE
# =============================================================================
out_dir = SAVE_DIR / "cd4_perturb_ctrl" / "aucell"
out_dir.mkdir(parents=True, exist_ok=True)

def rank_diagnostic(cells: np.ndarray, gene_list: List[str], label: str) -> None:
    """Where do the panel genes actually rank? Decides maxRank instead of assuming it.

    AUCell only counts a gene if it falls inside the top maxRank of the cell's profile, so
    a panel whose members all rank below that threshold scores exactly 0 for every
    perturbation and is silently useless.
    """
    idx = {g: i for i, g in enumerate(gene_list)}
    want = sorted({g for v in AUCELL_SIGS.values() for g in v})
    order = np.argsort(-cells, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order,
                      np.broadcast_to(np.arange(1, cells.shape[1] + 1), cells.shape).copy(),
                      axis=1)
    n_genes = cells.shape[1]
    logger.info(f"  median rank of each panel gene in {label} "
                f"(of {n_genes:,}; maxRank at 5% = {int(round(0.05*n_genes))}):")
    out = []
    for g in want:
        if g not in idx:
            out.append((g, None)); continue
        out.append((g, float(np.median(ranks[:, idx[g]]))))
    for g, r in sorted(out, key=lambda t: (t[1] is None, t[1] if t[1] else 0)):
        if r is None:
            logger.info(f"      {g:9} NOT IN GENE SPACE")
        else:
            logger.info(f"      {g:9} median rank {r:8.0f}   "
                        f"({100*r/n_genes:5.1f}% of the gene space)")
    inside = [r for _, r in out if r is not None and r <= 0.05 * n_genes]
    logger.info(f"      -> {len(inside)} of {sum(1 for _, r in out if r is not None)} "
                f"panel genes fall inside the default 5% cut")


rows = []

# Observed expression of the same pool: the model-free reference. A perturbation effect
# that does not clear this is not a model prediction of anything.
obs_X = screen_ctrl_pool.X
obs_X = np.asarray(obs_X.todense() if hasattr(obs_X, "todense") else obs_X, dtype=np.float32)
rank_diagnostic(obs_X, screen_gene_list, "OBSERVED ctrl cells")
rows.append(dict(pert="__observed_ctrl__", kind="observed", n_cells=obs_X.shape[0],
                 **aucell_for_cells(obs_X, screen_gene_list)))
logger.info(f"observed ctrl pool: " +
            "  ".join(f"{k} {rows[-1][k]:.4f}" for k in AUCELL_SIGS if k in rows[-1]))

# Model-side baselines. REEP5 and EMC7 are the script's established stand-ins for an
# unperturbed prediction: deliberately not candidates, and predicted through the same
# forward pass as everything else, so the delta is model-vs-model rather than
# model-vs-observed and does not absorb the model's overall bias.
for bk in ("REEP5+ctrl", "EMC7+ctrl"):
    cells = predict_screen_cells(bk)
    if cells is None:
        logger.warning(f"baseline {bk} failed")
        continue
    if bk == "REEP5+ctrl":
        rank_diagnostic(cells, screen_gene_list, "PREDICTED cells (REEP5 baseline)")
    rows.append(dict(pert=bk, kind="baseline", n_cells=cells.shape[0],
                     **aucell_for_cells(cells, screen_gene_list, ko_gene=bk.split("+")[0])))
    logger.info(f"baseline {bk}: " +
                "  ".join(f"{k} {rows[-1][k]:.4f}" for k in AUCELL_SIGS if k in rows[-1]))

t0 = time.time()
for i, pk in enumerate(all_perts_in_data, 1):
    cells = predict_screen_cells(pk)
    if cells is None:
        continue
    r = dict(pert=pk, kind="perturbation", n_cells=cells.shape[0],
             **aucell_for_cells(cells, screen_gene_list, ko_gene=pk.split("+")[0]))
    rows.append(r)
    if i % 25 == 0 or i == len(all_perts_in_data):
        el = time.time() - t0
        logger.info(f"  {i}/{len(all_perts_in_data)}  {el/60:.1f} min elapsed, "
                    f"~{el/i*(len(all_perts_in_data)-i)/60:.1f} min left")

df = pd.DataFrame(rows)

# Deltas against each baseline. Reported for all three so a hit that depends on the choice
# of baseline is visible rather than hidden behind one of them.
for base_name, base_key in (("obs", "__observed_ctrl__"), ("reep5", "REEP5+ctrl"),
                            ("emc7", "EMC7+ctrl")):
    b = df[df.pert == base_key]
    if not len(b):
        continue
    for sig in AUCELL_SIGS:
        for col in (sig, f"{sig}_full", f"{sig}_vsnull"):
            if col in df.columns:
                df[f"{col}_d_{base_name}"] = df[col] - float(b[col].iloc[0])

tag = f"{DATA_NAME}_{'pretrained' if use_pretrained else lr_tag}"
path = out_dir / f"aucell_screen_{tag}.csv"
df.to_csv(path, index=False)
logger.info(f"\nwrote {len(df):,} rows -> {path}")

keep = [c for c in df.columns if c.endswith("_vsnull") or c.endswith("_vsnull_d_reep5")]
top = df[df.kind == "perturbation"].nsmallest(15, "core6_vsnull_d_reep5") if \
    "core6_vsnull_d_reep5" in df.columns else df.head(0)
if len(top):
    logger.info("\nmost exhaustion-reducing by core6 NULL-CORRECTED score vs REEP5:")
    logger.info(top[["pert"] + keep].round(4).to_string(index=False))
