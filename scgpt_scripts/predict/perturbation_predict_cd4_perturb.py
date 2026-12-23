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
# 5. SIGNATURE SCORING HELPERS
# =============================================================================
def get_sig_indices(gene_list):
    return [gene2idx[g] for g in gene_list if g in gene2idx]


# Per-cell panel scores, filled by predict_luad/predict_screen and consumed by the
# Cohen's d / AUC scoring. Cleared per group, since the control pool is redrawn.
cell_panel_cache = {}
baseline_cells = {}      # raw per-cell predictions for REEP5+ctrl / EMC7+ctrl
cell_raw_cache = {}      # raw per-cell predictions for the perturbation being scored
transport_cells_cache = {}   # per-cell TRANSPORT_GENES predictions from predict_screen()


def cell_panel_scores(cells, ko_gene=None):
    """(n_cells, 5) panel means for a matrix of per-cell predictions, leave-one-out applied.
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
    out = np.empty((cells.shape[0], 5), dtype=np.float32)
    for j, idx in enumerate((cyto_idx, mem_eff_idx, exhaust_idx, treg_idx, naive_cm_idx)):
        keep = loo_indices(idx, drop)
        out[:, j] = cells[:, keep].mean(axis=1) if keep else np.nan
    return out


PANEL_ORDER = ["cyto", "mem_eff", "exhaust", "treg", "naive_cm"]
NET_PAIRS = [("cyto", "exhaust"), ("mem_eff", "exhaust"), ("naive_cm", "exhaust"),
             ("mem_eff", "treg"), ("naive_cm", "treg")]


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
    out = {}
    per_panel = {}
    # Paired counterpart, reported alongside rather than replacing dg_*. Both matrices are
    # predictions on the SAME fixed pool, row i the same cell in each, so the per-cell
    # difference is the paired contrast and its SD is the right denominator. The unpaired
    # pooled SD above treats them as independent samples, which keeps the between-cell
    # variation the pairing removes and so understates d. Measured at ~1.5x on
    # dg_mem_eff_minus_exhaust. Kept as separate columns because changing dg_* in place
    # would make this run incomparable with every earlier one.
    paired_ok = (n1 == n2)
    per_panel_paired = {}
    for name, idx in zip(PANEL_ORDER, (cyto_idx, mem_eff_idx, exhaust_idx, treg_idx, naive_cm_idx)):
        keep = loo_indices(idx, drop)
        if not keep:
            per_panel[name] = np.nan
            per_panel_paired[name] = np.nan
            continue
        a, b = P[:, keep], C[:, keep]
        sp = np.sqrt(((n1 - 1) * a.var(0, ddof=1) + (n2 - 1) * b.var(0, ddof=1)) / (n1 + n2 - 2))
        dg = np.where(sp > 0, (a.mean(0) - b.mean(0)) / np.maximum(sp, 1e-12), np.nan)
        per_panel[name] = float(np.nanmean(dg))
        out[f"dg_{name}"] = round(per_panel[name], 6)
        if paired_ok:
            dif = a - b
            sd = dif.std(0, ddof=1)
            dgp = np.where(sd > 0, dif.mean(0) / np.maximum(sd, 1e-12), np.nan)
            per_panel_paired[name] = float(np.nanmean(dgp))
            out[f"dgp_{name}"] = round(per_panel_paired[name], 6)
        else:
            per_panel_paired[name] = np.nan
    for fav, unf in NET_PAIRS:
        if not np.isnan(per_panel.get(fav, np.nan)) and not np.isnan(per_panel.get(unf, np.nan)):
            out[f"dg_{fav}_minus_{unf}"] = round(per_panel[fav] - per_panel[unf], 6)
        if (not np.isnan(per_panel_paired.get(fav, np.nan))
                and not np.isnan(per_panel_paired.get(unf, np.nan))):
            out[f"dgp_{fav}_minus_{unf}"] = round(per_panel_paired[fav] - per_panel_paired[unf], 6)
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
        sa, sb = a.var(ddof=1), b.var(ddof=1)
        sp = np.sqrt(((n1 - 1) * sa + (n2 - 1) * sb) / (n1 + n2 - 2))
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
mem_eff_idx = get_sig_indices(mem_eff_signature)
exhaust_idx = get_sig_indices(exhaustion_signature)
naive_cm_idx = get_sig_indices(naive_cm_signature)
treg_idx     = get_sig_indices(treg_signature)
logger.info(
    f"Sig indices, cytotoxicity: {len(cyto_idx)}, mem/eff: {len(mem_eff_idx)}, "
    f"exhaustion: {len(exhaust_idx)}, naive/cm: {len(naive_cm_idx)}, treg: {len(treg_idx)}"
)

# get_sig_indices silently drops any signature gene not in the scoring space (gene2idx),
# which shrinks a signature's mean without warning. Report per signature exactly which
# genes are missing so partial scores are never silent.
for sig_label, sig_gene_list in [("cytotoxicity", cytotoxicity_signature), ("mem/eff", mem_eff_signature),
                      ("exhaustion", exhaustion_signature), ("naive/cm", naive_cm_signature),
                      ("treg", treg_signature)]:
    missing = [g for g in sig_gene_list if g not in gene2idx]
    if missing:
        logger.warning(f"Signature '{sig_label}': {len(missing)}/{len(sig_gene_list)} genes NOT in scoring "
                       f"space, dropped from scoring: {missing}")
    else:
        logger.info(f"Signature '{sig_label}': all {len(sig_gene_list)} genes present in scoring space")

SCORE_SIG_GENES = list(dict.fromkeys(
    cytotoxicity_signature + mem_eff_signature + exhaustion_signature
    + naive_cm_signature + treg_signature
))

# =============================================================================
# PLOT FILING
# =============================================================================
# v1 wrote ~580 PNGs flat per run. route() re-files each as it is written, from the
# dimensions already in its filename. Reorder or shorten PLOT_TREE to change the hierarchy:
# all four levels give ~250 folders of ~3 files, dropping "axis" gives ~50 of ~14.
PLOT_TREE = ("celltype", "axis", "correction", "geneset")
CORRECTIONS = ("zscore", "dscore", "emc7", "reep5", "raw")
CELLTYPES   = ("pre_exhausted", "exhausted", "mem_eff", "treg", "all")
AXES = ("mem_eff_vs_treg", "naive_cm_vs_treg", "mem_eff_vs_exhaust",
        "naive_cm_vs_exhaust", "cyto_vs_exhaust")


def plot_facets(name: str) -> dict:
    """Pull the organising dimensions out of a plot filename. Every filename this script
    writes has the form LUAD_{celltype}_{plottype}_{axis}_{correction}[_candidate].png, or
    the Screen_ctrl / LUAD_vs_Screen equivalent, so each dimension reads straight off the
    name; CELLTYPES is ordered longest-first so "pre_exhausted" is not shadowed by
    "exhausted".
    """
    stem = name[:-4] if name.lower().endswith(".png") else name

    geneset = "candidates" if stem.endswith("_candidate") else "all_genes"
    if geneset == "candidates":
        stem = stem[: -len("_candidate")]

    correction = next((c for c in CORRECTIONS if f"_{c}" in stem), "uncorrected")

    if stem.startswith("Screen_ctrl"):
        celltype = "screen_ctrl"
    elif stem.startswith("LUAD_vs_Screen"):
        celltype = "luad_vs_screen"
    elif stem.startswith("LUAD_"):
        rest = stem[len("LUAD_"):]
        celltype = next((c for c in CELLTYPES if rest.startswith(c)), "all")
    else:
        celltype = "other"

    axis = next((a for a in AXES if a in stem), "other")
    return {"celltype": celltype, "correction": correction, "geneset": geneset, "axis": axis}


ROUTED_TOKENS = set(CORRECTIONS) | set(CELLTYPES) | {
    "screen_ctrl", "luad_vs_screen", "other", "uncorrected", "all_genes", "candidates"}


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
    if gene in mem_eff_signature:
        return "Mem/Eff"
    if gene in exhaustion_signature:
        return "Exhaustion"
    if gene in naive_cm_signature:
        return "Naive/CM"
    if gene in treg_signature:
        return "Treg"
    return "Other"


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
    cyto_i     = loo_indices(cyto_idx,     drop)
    mem_eff_i  = loo_indices(mem_eff_idx,  drop)
    exhaust_i  = loo_indices(exhaust_idx,  drop)
    treg_i     = loo_indices(treg_idx,     drop)
    naive_cm_i = loo_indices(naive_cm_idx, drop)

    cyto_score     = float(np.mean(pred_vec[cyto_i]))     if cyto_i     else np.nan
    mem_eff_score  = float(np.mean(pred_vec[mem_eff_i]))  if mem_eff_i  else np.nan
    exhaust_score  = float(np.mean(pred_vec[exhaust_i]))  if exhaust_i  else np.nan
    treg_score     = float(np.mean(pred_vec[treg_i]))     if treg_i     else np.nan
    naive_cm_score = float(np.mean(pred_vec[naive_cm_i])) if naive_cm_i else np.nan

    ctrl_cyto      = float(np.mean(ctrl_vec[cyto_i]))     if cyto_i     else np.nan
    ctrl_mem_eff   = float(np.mean(ctrl_vec[mem_eff_i]))  if mem_eff_i  else np.nan
    ctrl_exhaust   = float(np.mean(ctrl_vec[exhaust_i]))  if exhaust_i  else np.nan
    ctrl_treg      = float(np.mean(ctrl_vec[treg_i]))     if treg_i     else np.nan
    ctrl_naive_cm  = float(np.mean(ctrl_vec[naive_cm_i])) if naive_cm_i else np.nan

    delta_cyto     = cyto_score     - ctrl_cyto
    delta_mem_eff  = mem_eff_score  - ctrl_mem_eff
    delta_exhaust  = exhaust_score  - ctrl_exhaust
    delta_treg     = treg_score     - ctrl_treg
    delta_naive_cm = naive_cm_score - ctrl_naive_cm
    return {
        "cyto_score":                   round(cyto_score,     6),
        "mem_eff_score":                round(mem_eff_score,  6),
        "exhaust_score":                round(exhaust_score,  6),
        "treg_score":                   round(treg_score,     6),
        "naive_cm_score":               round(naive_cm_score, 6),
        "delta_cyto":                   round(delta_cyto,     6),
        "delta_mem_eff":                round(delta_mem_eff,  6),
        "delta_exhaust":                round(delta_exhaust,  6),
        "delta_treg":                   round(delta_treg,     6),
        "delta_naive_cm":               round(delta_naive_cm, 6),
        "cyto_minus_exhaust_delta":     round(delta_cyto     - delta_exhaust, 6),
        "mem_eff_minus_exhaust_delta":  round(delta_mem_eff  - delta_exhaust, 6),
        "naive_cm_minus_exhaust_delta": round(delta_naive_cm - delta_exhaust, 6),
        "mem_eff_minus_treg_delta":     round(delta_mem_eff  - delta_treg, 6),
        "naive_cm_minus_treg_delta":    round(delta_naive_cm - delta_treg, 6),
    }

# =============================================================================
# 6. BUILD PERTURBATION LIST
# =============================================================================
all_perts_in_data = [
    p for p in pert_data.adata.obs["condition"].unique()
    if p != "ctrl" and "+ctrl" in p
]
adata_genes        = set(pert_data.adata.var["gene_name"].values)
aligned_genes_full = set(CD4_ctrl_aligned_full.var["gene_name"].tolist())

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

# GEARS' subgroup pickle carries only 'test_subgroup' and 'val_subgroup' -- there is
# no 'train_subgroup' -- so reading train membership from it silently produced an
# EMPTY set, and every training perturbation fell through get_split() to "external".
# That plotted memorised training perturbations as novel out-of-dataset predictions.
# pert_data.set2conditions is the authoritative split (keys: train / val / test).
set2cond   = getattr(pert_data, "set2conditions", None) or {}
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
    # Real split membership takes precedence over the candidate list: several
    # candidate genes (e.g. BATF, HAVCR2) are also perturbations in the dataset,
    # and labelling those "candidate" would hide that they were trained on.
    if pk in test_perts:  return "test"
    if pk in val_perts:   return "val"
    if pk in train_perts: return "train"
    if pk in candidate_perts: return "candidate"
    return "external"

# Deduplicate while preserving order: candidate_perts overlaps both the in-dataset
# perturbations and the random external sample, and scoring a perturbation twice
# would duplicate its rows/points and double-weight it in the z-score statistics.
all_to_score = list(dict.fromkeys(all_perts_in_data + external_perts + candidate_perts))
n_raw = len(all_perts_in_data) + len(external_perts) + len(candidate_perts)
if n_raw != len(all_to_score):
    logger.info(f"Dropped {n_raw - len(all_to_score)} duplicate perturbations "
                f"({n_raw} -> {len(all_to_score)})")

# Explicitly include any training-set perturbations not already captured above
# (train_perts comes from subgroup splits; all_perts_in_data from adata conditions - 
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
    # Keep a few per split so every downstream frame (including the candidate-only
    # ones) is non-empty and every plot path is exercised.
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

# Hoisted here so both the LUAD and CD4 screen scatter plots can share it
split_style = {
    "train":    {"color": "#eeee22", "s": 40,  "marker": "o"},
    "val":      {"color": "#5599cc", "s": 60,  "marker": "s"},
    "test":     {"color": "#228833", "s": 80,  "marker": "D"},
    "candidate": {"color": "#ee7733", "s": 80,  "marker": "^"},
    "external": {"color": "#cc3311", "s": 100, "marker": "*"},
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
                       annotate_all=True, label_splits=None, y_adj=None, x_adj=None):
    """Scatter of delta_y vs delta_x (or z-scores) with split styling. y_adj/x_adj set the
    quadrant-corner adjectives (e.g. 'Stem-like', 'Treg-high'); when omitted they fall back to
    the original exhaustion-vs-cyto/mem-eff inference, so existing callers are unchanged.
    """
    if df is None or df.empty:
        logger.warning(f"Skipping empty scatter → {out_path}")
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
    # quadrant adjectives: explicit if given, else infer (legacy exhaustion-axis behavior)
    y_adjective = y_adj if y_adj is not None else ("Mem/Eff" if "mem/eff" in ylabel.lower() else "Cytotoxic")
    x_adjective = x_adj if x_adj is not None else "Exhausted"
    for txt, xy, ha, va, col in quad_labels(y_adjective, x_adjective):
        ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=col)
    handles = [mpatches.Patch(color=v["color"], label=k.capitalize()) for k, v in split_style.items()]
    ax.legend(handles=handles, title="Split", loc="center left",
              bbox_to_anchor=(1.01, 0.5), fontsize=9)
    plt.tight_layout()
    out_path = route(out_path)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved scatter → {out_path}")

def plot_net_bar(df, net_col, xlabel, title, out_path, top_n=None,
                 pos_label="Favorable net", neg_label="Unfavorable net"):
    """
    Horizontal bar chart of a net score column.
    """
    if df is None or df.empty or net_col not in df.columns:
        logger.warning(f"Skipping empty bar → {out_path}")
        return
    plot_df = df.sort_values(net_col, ascending=False)
    if top_n is not None and len(plot_df) > top_n:
        plot_df = pd.concat([plot_df.head(top_n // 2), plot_df.tail(top_n // 2)])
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
    logger.info(f"Saved bar chart → {out_path}")

def make_mem_eff_plots(results_df, candidate_df, zscore_df, zscore_candidate_df,
                       plots_dir, prefix, cell_label, pool_note,
                       dscore_df=None, dscore_candidate_df=None):
    """
    Mirror cyto-vs-exhaust plots for mem/eff-vs-exhaust across REEP5 / EMC7 / raw / zscore.
    `results_df` etc. should be dicts: {"reep5": df, "emc7": df, "raw": df}.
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
        # all-pert scatter
        plot_delta_scatter(
            df, "delta_exhaust", "delta_mem_eff",
            f"Δ Exhaustion Score ({vs_label})",
            f"Δ Mem/Eff Score ({vs_label})",
            f"Predicted Perturbation Effects - {cell_label}\n"
            f"(Mem/Eff vs Exhaustion, {mode_title}, {pool_note})",
            plots_dir / f"{prefix}_mem_eff_vs_exhaust_scatter_{mode}.png",
            annotate_all=True,
        )
        # candidate scatter
        cdf = candidate_df.get(mode) if candidate_df else None
        if cdf is not None and not cdf.empty:
            plot_delta_scatter(
                cdf, "delta_exhaust", "delta_mem_eff",
                f"Δ Exhaustion Score ({vs_label})",
                f"Δ Mem/Eff Score ({vs_label})",
                f"Predicted Perturbation Effects - {cell_label} (candidates)\n"
                f"(Mem/Eff vs Exhaustion, {mode_title}, {pool_note})",
                plots_dir / f"{prefix}_mem_eff_vs_exhaust_scatter_{mode}_candidate.png",
                annotate_all=True,
            )
        # bars (full + top hits)
        plot_net_bar(
            df, "mem_eff_minus_exhaust_delta",
            "Net Score (Δmem/eff − Δexhaust)",
            f"Top Hits - {cell_label}\n(Mem/Eff−Exhaust net, {mode_title}, {pool_note})",
            plots_dir / f"{prefix}_bar_mem_eff_vs_exhaust_{mode}.png",
            pos_label="Mem/Eff-favoring", neg_label="Exhaustion-favoring",
        )
        plot_net_bar(
            df, "mem_eff_minus_exhaust_delta",
            "Net Score (Δmem/eff − Δexhaust)",
            f"Top Hits - {cell_label}\n(Mem/Eff−Exhaust net, {mode_title}, {pool_note})",
            plots_dir / f"{prefix}_top_hits_bar_mem_eff_vs_exhaust_{mode}.png",
            top_n=20,
            pos_label="Mem/Eff-favoring", neg_label="Exhaustion-favoring",
        )
        if cdf is not None and not cdf.empty:
            plot_net_bar(
                cdf, "mem_eff_minus_exhaust_delta",
                "Net Score (Δmem/eff − Δexhaust)",
                f"Top Hits - {cell_label} (candidates)\n(Mem/Eff−Exhaust net, {mode_title}, {pool_note})",
                plots_dir / f"{prefix}_bar_mem_eff_vs_exhaust_{mode}_candidate.png",
                pos_label="Mem/Eff-favoring", neg_label="Exhaustion-favoring",
            )
            plot_net_bar(
                cdf, "mem_eff_minus_exhaust_delta",
                "Net Score (Δmem/eff − Δexhaust)",
                f"Top Hits - {cell_label} (candidates)\n(Mem/Eff−Exhaust net, {mode_title}, {pool_note})",
                plots_dir / f"{prefix}_top_hits_bar_mem_eff_vs_exhaust_{mode}_candidate.png",
                top_n=20,
                pos_label="Mem/Eff-favoring", neg_label="Exhaustion-favoring",
            )

    # z-score mem/eff plots
    # Cohen's d plots, same shape as the z-score ones. The d score is per gene,
    # standardised by spread ACROSS CELLS, averaged within the panel -- so unlike the
    # z-score it has no cross-perturbation reference and a few extreme perturbations
    # cannot shift everyone else.
    for score_frame, file_suffix, _what in ((dscore_df, "", ""),
                                (dscore_candidate_df, "_candidate", " (candidates)")):
        if score_frame is None or score_frame.empty or "dg_mem_eff_minus_exhaust" not in score_frame.columns:
            continue
        plot_delta_scatter(
            score_frame, "dg_exhaust", "dg_mem_eff",
            "Exhaustion Cohen's d", "Mem/Eff Cohen's d",
            f"Predicted Perturbation Effects - {cell_label}{_what}\n"
            f"(Mem/Eff vs Exhaustion, Cohen's d)",
            plots_dir / f"{prefix}_mem_eff_vs_exhaust_scatter_dscore{file_suffix}.png",
            annotate_all=True,
        )
        plot_net_bar(
            score_frame, "dg_mem_eff_minus_exhaust",
            "Net Cohen's d (mem_eff_d - exhaust_d)",
            f"Top Hits - {cell_label}{_what}\n(Mem/Eff-Exhaust net, Cohen's d)",
            plots_dir / f"{prefix}_bar_mem_eff_vs_exhaust_dscore{file_suffix}.png",
            pos_label="Mem/Eff-favoring", neg_label="Exhaustion-favoring",
        )
        plot_net_bar(
            score_frame, "dg_mem_eff_minus_exhaust",
            "Net Cohen's d (mem_eff_d - exhaust_d)",
            f"Top Hits - {cell_label}{_what}\n(Mem/Eff-Exhaust net, Cohen's d)",
            plots_dir / f"{prefix}_top_hits_bar_mem_eff_vs_exhaust_dscore{file_suffix}.png",
            top_n=20, pos_label="Mem/Eff-favoring", neg_label="Exhaustion-favoring",
        )

    if zscore_df is not None and not zscore_df.empty:
        plot_delta_scatter(
            zscore_df, "exhaust_zscore", "mem_eff_zscore",
            "Exhaustion Z-Score", "Mem/Eff Z-Score",
            f"Predicted Perturbation Effects - {cell_label}\n"
            f"(Mem/Eff vs Exhaustion, Z-score normalized)",
            plots_dir / f"{prefix}_mem_eff_vs_exhaust_scatter_zscore.png",
            annotate_all=True,
        )
        plot_net_bar(
            zscore_df, "mem_eff_minus_exhaust_zscore",
            "Net Z-Score (mem_eff_z − exhaust_z)",
            f"Top Hits - {cell_label}\n(Mem/Eff−Exhaust net, Z-score normalized)",
            plots_dir / f"{prefix}_bar_mem_eff_vs_exhaust_zscore.png",
            pos_label="Mem/Eff-favoring", neg_label="Exhaustion-favoring",
        )
        plot_net_bar(
            zscore_df, "mem_eff_minus_exhaust_zscore",
            "Net Z-Score (mem_eff_z − exhaust_z)",
            f"Top Hits - {cell_label}\n(Mem/Eff−Exhaust net, Z-score normalized)",
            plots_dir / f"{prefix}_top_hits_bar_mem_eff_vs_exhaust_zscore.png",
            top_n=20,
            pos_label="Mem/Eff-favoring", neg_label="Exhaustion-favoring",
        )
    if zscore_candidate_df is not None and not zscore_candidate_df.empty:
        plot_delta_scatter(
            zscore_candidate_df, "exhaust_zscore", "mem_eff_zscore",
            "Exhaustion Z-Score", "Mem/Eff Z-Score",
            f"Predicted Perturbation Effects - {cell_label} (candidates)\n"
            f"(Mem/Eff vs Exhaustion, Z-score normalized)",
            plots_dir / f"{prefix}_mem_eff_vs_exhaust_scatter_zscore_candidate.png",
            annotate_all=True,
        )
        plot_net_bar(
            zscore_candidate_df, "mem_eff_minus_exhaust_zscore",
            "Net Z-Score (mem_eff_z − exhaust_z)",
            f"Top Hits - {cell_label} (candidates)\n(Mem/Eff−Exhaust net, Z-score normalized)",
            plots_dir / f"{prefix}_bar_mem_eff_vs_exhaust_zscore_candidate.png",
            pos_label="Mem/Eff-favoring", neg_label="Exhaustion-favoring",
        )


# Per-signature plotting metadata: (delta col, z-score col, axis label, quadrant adjective).
NET_AXIS = {
    "cyto":     ("delta_cyto",     "cyto_zscore",     "Cytotoxicity", "Cytotoxic"),
    "mem_eff":  ("delta_mem_eff",  "mem_eff_zscore",  "Mem/Eff",      "Mem/Eff"),
    "exhaust":  ("delta_exhaust",  "exhaust_zscore",  "Exhaustion",   "Exhausted"),
    "treg":     ("delta_treg",     "treg_zscore",     "Treg",         "Treg-high"),
    "naive_cm": ("delta_naive_cm", "naive_cm_zscore", "Stemness",     "Stem-like"),
}

def make_net_plots(fav_key, unfav_key, results_df, candidate_df, zscore_df,
                   zscore_candidate_df, plots_dir, prefix, cell_label, pool_note,
                   dscore_df=None, dscore_candidate_df=None):
    """
    Generic favorable-vs-unfavorable scatter + net-bar plots for any signature pair,
    mirroring make_mem_eff_plots. Scatter plots Δfav (y) vs Δunfav (x); the net score
    fav_minus_unfav is high when favorable, low when unfavorable.
    """
    fav_d,   fav_z,   fav_lbl,   fav_adj   = NET_AXIS[fav_key]
    unfav_d, unfav_z, unfav_lbl, unfav_adj = NET_AXIS[unfav_key]
    net_d = f"{fav_key}_minus_{unfav_key}_delta"
    net_z = f"{fav_key}_minus_{unfav_key}_zscore"
    tag   = f"{fav_key}_vs_{unfav_key}"
    pair  = f"{fav_lbl} vs {unfav_lbl}"
    pos_label, neg_label = f"{fav_lbl}-favoring", f"{unfav_lbl}-favoring"
    d_xlabel = f"Net Score (Δ{fav_lbl} − Δ{unfav_lbl})"
    z_xlabel = f"Net Z-Score ({fav_key}_z − {unfav_key}_z)"

    mode_meta = {
        "reep5":   ("REEP5 baseline",   "vs. REEP5 baseline"),
        "emc7": ("EMC7 baseline", "vs. EMC7 baseline"),
        "raw":    ("Raw baseline",    "vs. raw ctrl mean"),
    }
    for mode, (mode_title, vs_label) in mode_meta.items():
        df = results_df.get(mode)
        if df is None or df.empty:
            continue
        # all-pert scatter
        plot_delta_scatter(
            df, unfav_d, fav_d,
            f"Δ {unfav_lbl} Score ({vs_label})", f"Δ {fav_lbl} Score ({vs_label})",
            f"Predicted Perturbation Effects - {cell_label}\n({pair}, {mode_title}, {pool_note})",
            plots_dir / f"{prefix}_{tag}_scatter_{mode}.png",
            annotate_all=True, y_adj=fav_adj, x_adj=unfav_adj,
        )
        # candidate scatter
        cdf = candidate_df.get(mode) if candidate_df else None
        if cdf is not None and not cdf.empty:
            plot_delta_scatter(
                cdf, unfav_d, fav_d,
                f"Δ {unfav_lbl} Score ({vs_label})", f"Δ {fav_lbl} Score ({vs_label})",
                f"Predicted Perturbation Effects - {cell_label} (candidates)\n({pair}, {mode_title}, {pool_note})",
                plots_dir / f"{prefix}_{tag}_scatter_{mode}_candidate.png",
                annotate_all=True, y_adj=fav_adj, x_adj=unfav_adj,
            )
        # bars (full + top hits)
        plot_net_bar(
            df, net_d, d_xlabel,
            f"Top Hits - {cell_label}\n({fav_lbl}−{unfav_lbl} net, {mode_title}, {pool_note})",
            plots_dir / f"{prefix}_bar_{tag}_{mode}.png",
            pos_label=pos_label, neg_label=neg_label,
        )
        plot_net_bar(
            df, net_d, d_xlabel,
            f"Top Hits - {cell_label}\n({fav_lbl}−{unfav_lbl} net, {mode_title}, {pool_note})",
            plots_dir / f"{prefix}_top_hits_bar_{tag}_{mode}.png",
            top_n=20, pos_label=pos_label, neg_label=neg_label,
        )
        if cdf is not None and not cdf.empty:
            plot_net_bar(
                cdf, net_d, d_xlabel,
                f"Top Hits - {cell_label} (candidates)\n({fav_lbl}−{unfav_lbl} net, {mode_title}, {pool_note})",
                plots_dir / f"{prefix}_bar_{tag}_{mode}_candidate.png",
                pos_label=pos_label, neg_label=neg_label,
            )
            plot_net_bar(
                cdf, net_d, d_xlabel,
                f"Top Hits - {cell_label} (candidates)\n({fav_lbl}−{unfav_lbl} net, {mode_title}, {pool_note})",
                plots_dir / f"{prefix}_top_hits_bar_{tag}_{mode}_candidate.png",
                top_n=20, pos_label=pos_label, neg_label=neg_label,
            )

    # Cohen's d plots for this axis, same shape as the z-score ones below
    net_dg = f"dg_{fav_key}_minus_{unfav_key}"
    for score_frame, file_suffix, _what in ((dscore_df, "", ""),
                                (dscore_candidate_df, "_candidate", " (candidates)")):
        if score_frame is None or score_frame.empty or net_dg not in score_frame.columns:
            continue
        plot_delta_scatter(
            score_frame, f"dg_{unfav_key}", f"dg_{fav_key}",
            f"{unfav_lbl} Cohen's d", f"{fav_lbl} Cohen's d",
            f"Predicted Perturbation Effects - {cell_label}{_what}\n({pair}, Cohen's d)",
            plots_dir / f"{prefix}_{tag}_scatter_dscore{file_suffix}.png",
            annotate_all=True, y_adj=fav_adj, x_adj=unfav_adj,
        )
        plot_net_bar(
            score_frame, net_dg, f"Net Cohen's d ({fav_key}panel_d_col - {unfav_key}panel_d_col)",
            f"Top Hits - {cell_label}{_what}\n({fav_lbl}-{unfav_lbl} net, Cohen's d)",
            plots_dir / f"{prefix}_bar_{tag}_dscore{file_suffix}.png",
            pos_label=pos_label, neg_label=neg_label,
        )
        plot_net_bar(
            score_frame, net_dg, f"Net Cohen's d ({fav_key}panel_d_col - {unfav_key}panel_d_col)",
            f"Top Hits - {cell_label}{_what}\n({fav_lbl}-{unfav_lbl} net, Cohen's d)",
            plots_dir / f"{prefix}_top_hits_bar_{tag}_dscore{file_suffix}.png",
            top_n=20, pos_label=pos_label, neg_label=neg_label,
        )

    # z-score plots
    if zscore_df is not None and not zscore_df.empty:
        plot_delta_scatter(
            zscore_df, unfav_z, fav_z,
            f"{unfav_lbl} Z-Score", f"{fav_lbl} Z-Score",
            f"Predicted Perturbation Effects - {cell_label}\n({pair}, Z-score normalized)",
            plots_dir / f"{prefix}_{tag}_scatter_zscore.png",
            annotate_all=True, y_adj=fav_adj, x_adj=unfav_adj,
        )
        plot_net_bar(
            zscore_df, net_z, z_xlabel,
            f"Top Hits - {cell_label}\n({fav_lbl}−{unfav_lbl} net, Z-score normalized)",
            plots_dir / f"{prefix}_bar_{tag}_zscore.png",
            pos_label=pos_label, neg_label=neg_label,
        )
        plot_net_bar(
            zscore_df, net_z, z_xlabel,
            f"Top Hits - {cell_label}\n({fav_lbl}−{unfav_lbl} net, Z-score normalized)",
            plots_dir / f"{prefix}_top_hits_bar_{tag}_zscore.png",
            top_n=20, pos_label=pos_label, neg_label=neg_label,
        )
    if zscore_candidate_df is not None and not zscore_candidate_df.empty:
        plot_delta_scatter(
            zscore_candidate_df, unfav_z, fav_z,
            f"{unfav_lbl} Z-Score", f"{fav_lbl} Z-Score",
            f"Predicted Perturbation Effects - {cell_label} (candidates)\n({pair}, Z-score normalized)",
            plots_dir / f"{prefix}_{tag}_scatter_zscore_candidate.png",
            annotate_all=True, y_adj=fav_adj, x_adj=unfav_adj,
        )
        plot_net_bar(
            zscore_candidate_df, net_z, z_xlabel,
            f"Top Hits - {cell_label} (candidates)\n({fav_lbl}−{unfav_lbl} net, Z-score normalized)",
            plots_dir / f"{prefix}_bar_{tag}_zscore_candidate.png",
            pos_label=pos_label, neg_label=neg_label,
        )


# The three 2x2 axes without dedicated plots (cyto-exhaust and mem_eff-exhaust are
# already plotted inline / by make_mem_eff_plots).
NET_PAIRS_TO_PLOT = [("naive_cm", "exhaust"), ("mem_eff", "treg"), ("naive_cm", "treg")]

def make_all_net_plots(results_df, candidate_df, zscore_df, zscore_candidate_df,
                       plots_dir, prefix, cell_label, pool_note,
                       dscore_df=None, dscore_candidate_df=None):
    for fav, unfav in NET_PAIRS_TO_PLOT:
        make_net_plots(fav, unfav, results_df, candidate_df, zscore_df,
                       zscore_candidate_df, plots_dir, prefix, cell_label, pool_note,
                       dscore_df=dscore_df, dscore_candidate_df=dscore_candidate_df)


# =============================================================================
# 7. RUN SCORING LOOP, stratified by cell type
# =============================================================================

# Compute REEP5 and EMC7 baselines separately for CD4 screen ctrl (in-distribution reference).
# Done once here, outside the LUAD loop, because CD4 screen ctrl cells are constant.
screen_ctrl_pool = fixed_cell_sample(screen_ctrl_aligned, POOL_SIZE, label="CD4 screen ctrl")
pool_screen = screen_ctrl_pool.n_obs

# Observed expression of the pool cells in the transport space, and their obs_names. The
# names are the join key to the optimal-transport source set: every prediction below is a
# prediction FOR one of these measured cells, so the OT displacement is looked up at the
# cell's own full-dimensional position rather than at the prediction's.
screen_pool_X = screen_ctrl_pool.X
screen_pool_X = (screen_pool_X.toarray() if hasattr(screen_pool_X, "toarray")
                 else np.asarray(screen_pool_X))
screen_pool_transport = transport_slice(screen_pool_X,
                                        screen_ctrl_pool.var["gene_name"].tolist())
screen_pool_cell_ids = np.array(screen_ctrl_pool.obs_names.tolist())
logger.info(f"Transport store: {screen_pool_transport.shape[0]} pool cells x "
            f"{len(TRANSPORT_GENES)} genes, "
            f"{int(np.isnan(screen_pool_transport).all(0).sum())} genes absent from the pool")
logger.info("Computing CD4 screen ctrl REEP5 baseline (pre-loop, in-distribution)...")
screen_reep5_pred_global = predict_screen("REEP5+ctrl")
if screen_reep5_pred_global is not None:
    screen_reep5_ctrl_cyto     = float(np.mean(screen_reep5_pred_global[cyto_idx]))
    screen_reep5_ctrl_mem_eff  = float(np.mean(screen_reep5_pred_global[mem_eff_idx]))
    screen_reep5_ctrl_exhaust  = float(np.mean(screen_reep5_pred_global[exhaust_idx]))
    logger.info(f"CD4 screen ctrl REEP5 baseline, cyto: {screen_reep5_ctrl_cyto:.4f}, "
                f"mem/eff: {screen_reep5_ctrl_mem_eff:.4f}, exhaust: {screen_reep5_ctrl_exhaust:.4f}")
else:
    logger.warning("CD4 screen REEP5 baseline failed, falling back to raw CD4 screen ctrl mean")
    screen_reep5_ctrl_cyto     = float(np.mean(screen_ctrl_mean_global[cyto_idx]))     if cyto_idx     else np.nan
    screen_reep5_ctrl_mem_eff  = float(np.mean(screen_ctrl_mean_global[mem_eff_idx]))  if mem_eff_idx  else np.nan
    screen_reep5_ctrl_exhaust  = float(np.mean(screen_ctrl_mean_global[exhaust_idx]))  if exhaust_idx  else np.nan
    logger.info(f"CD4 screen ctrl REEP5 baseline (fallback), cyto: {screen_reep5_ctrl_cyto:.4f}, "
                f"mem/eff: {screen_reep5_ctrl_mem_eff:.4f}, exhaust: {screen_reep5_ctrl_exhaust:.4f}")

screen_reep5_cells_transport = transport_cells_cache.get("REEP5+ctrl")

# Baseline as a vector, so leave-one-out can drop the perturbed gene from both sides.
screen_reep5_ctrl_vec = (screen_reep5_pred_global if screen_reep5_pred_global is not None
                        else screen_ctrl_mean_global)

logger.info("Computing CD4 screen ctrl EMC7 baseline (pre-loop, in-distribution)...")
screen_emc7_pred_global = predict_screen("EMC7+ctrl")
if screen_emc7_pred_global is not None:
    screen_emc7_ctrl_cyto     = float(np.mean(screen_emc7_pred_global[cyto_idx]))
    screen_emc7_ctrl_mem_eff  = float(np.mean(screen_emc7_pred_global[mem_eff_idx]))
    screen_emc7_ctrl_exhaust  = float(np.mean(screen_emc7_pred_global[exhaust_idx]))
    logger.info(f"CD4 screen ctrl EMC7 baseline, cyto: {screen_emc7_ctrl_cyto:.4f}, "
                f"mem/eff: {screen_emc7_ctrl_mem_eff:.4f}, exhaust: {screen_emc7_ctrl_exhaust:.4f}")
else:
    logger.warning("CD4 screen EMC7 baseline failed, falling back to raw CD4 screen ctrl mean")
    screen_emc7_ctrl_cyto     = float(np.mean(screen_ctrl_mean_global[cyto_idx]))     if cyto_idx     else np.nan
    screen_emc7_ctrl_mem_eff  = float(np.mean(screen_ctrl_mean_global[mem_eff_idx]))  if mem_eff_idx  else np.nan
    screen_emc7_ctrl_exhaust  = float(np.mean(screen_ctrl_mean_global[exhaust_idx]))  if exhaust_idx  else np.nan
    logger.info(f"CD4 screen ctrl EMC7 baseline (fallback), cyto: {screen_emc7_ctrl_cyto:.4f}, "
                f"mem/eff: {screen_emc7_ctrl_mem_eff:.4f}, exhaust: {screen_emc7_ctrl_exhaust:.4f}")

screen_emc7_cells_transport = transport_cells_cache.get("EMC7+ctrl")

screen_emc7_ctrl_vec = (screen_emc7_pred_global if screen_emc7_pred_global is not None
                          else screen_ctrl_mean_global)

# =============================================================================
# CD4 screen CTRL REEP5 BASELINE: per-gene signature values
# =============================================================================
logger.info("\n" + "=" * 60)
logger.info("CD4 screen CTRL REEP5 BASELINE: per-gene signature values")
logger.info("=" * 60)
logger.info(f"  cyto_score     : {screen_reep5_ctrl_cyto:.4f}")
logger.info(f"  mem_eff_score  : {screen_reep5_ctrl_mem_eff:.4f}")
logger.info(f"  exhaust_score  : {screen_reep5_ctrl_exhaust:.4f}")
if screen_reep5_pred_global is not None:
    for gene in SCORE_SIG_GENES:
        if gene in gene2idx:
            logger.info(f"    {gene:10s} [{gene_type(gene)[:4]:4s}]: "
                        f"{screen_reep5_pred_global[gene2idx[gene]]:.4f}")

    screen_reep5_gene_rows = []
    for gene in SCORE_SIG_GENES:
        if gene not in gene2idx:
            continue
        idx      = gene2idx[gene]
        ctrl_val = screen_ctrl_mean_global[idx]
        pred_val = screen_reep5_pred_global[idx]
        delta    = pred_val - ctrl_val
        screen_reep5_gene_rows.append({
            "gene":      gene,
            "gene_type": gene_type(gene),
            "screen_ctrl_mean":  round(float(ctrl_val), 6),
            "reep5_pred_mean": round(float(pred_val), 6),
            "delta":          round(float(delta),    6),
        })
    screen_reep5_baseline_csv = screen_signature_pert_results_save_dir / "Screen_ctrl_REEP5_baseline_gene_scores.csv"
    pd.DataFrame(screen_reep5_gene_rows).to_csv(screen_reep5_baseline_csv, index=False)
    logger.info(f"Saved CD4 screen ctrl REEP5 baseline gene scores → {screen_reep5_baseline_csv}")

# =============================================================================
# CD4 screen CTRL EMC7 BASELINE: per-gene signature values
# =============================================================================
logger.info("\n" + "=" * 60)
logger.info("CD4 screen CTRL EMC7 BASELINE: per-gene signature values")
logger.info("=" * 60)
logger.info(f"  cyto_score     : {screen_emc7_ctrl_cyto:.4f}")
logger.info(f"  mem_eff_score  : {screen_emc7_ctrl_mem_eff:.4f}")
logger.info(f"  exhaust_score  : {screen_emc7_ctrl_exhaust:.4f}")
if screen_emc7_pred_global is not None:
    for gene in SCORE_SIG_GENES:
        if gene in gene2idx:
            logger.info(f"    {gene:10s} [{gene_type(gene)[:4]:4s}]: "
                        f"{screen_emc7_pred_global[gene2idx[gene]]:.4f}")

    screen_emc7_gene_rows = []
    for gene in SCORE_SIG_GENES:
        if gene not in gene2idx:
            continue
        idx      = gene2idx[gene]
        ctrl_val = screen_ctrl_mean_global[idx]
        pred_val = screen_emc7_pred_global[idx]
        delta    = pred_val - ctrl_val
        screen_emc7_gene_rows.append({
            "gene":      gene,
            "gene_type": gene_type(gene),
            "screen_ctrl_mean":    round(float(ctrl_val), 6),
            "emc7_pred_mean": round(float(pred_val), 6),
            "delta":            round(float(delta),    6),
        })
    screen_emc7_baseline_csv = screen_signature_pert_results_save_dir / "Screen_ctrl_EMC7_baseline_gene_scores.csv"
    pd.DataFrame(screen_emc7_gene_rows).to_csv(screen_emc7_baseline_csv, index=False)
    logger.info(f"Saved CD4 screen ctrl EMC7 baseline gene scores → {screen_emc7_baseline_csv}")

# Log raw CD4 screen ctrl mean per signature gene (mirrors score_ctrl_baseline in LUAD section)
logger.info("\n=== CD4 screen ctrl mean baseline (raw) ===")
for gene in SCORE_SIG_GENES:
    if gene in gene2idx:
        logger.info(f"  {gene:10s} [{gene_type(gene):12s}]: "
                    f"{screen_ctrl_mean_global[gene2idx[gene]]:.4f}")

# =============================================================================
# CD4 screen CTRL SCORING, in-distribution control comparison
# =============================================================================
logger.info("\n" + "=" * 60)
logger.info("CD4 screen CTRL SCORING (in-distribution)")
logger.info("=" * 60)
logger.info(f"CD4 screen ctrl cells: {screen_ctrl_adata_full.n_obs}")

# REEP5 (screen_reep5_ctrl_*) and EMC7 (screen_emc7_ctrl_*) baselines were computed
# once above. The raw baseline (screen_ctrl_*) is the raw ctrl mean over all 5 signatures.

# Scoring loop
screen_reep5_rows   = []
screen_emc7_rows = []
screen_raw_rows    = []
screen_pred_cache  = {}
screen_transport_store = {}
logger.info(f"Scoring {len(all_to_score)} perturbations with CD4 screen ctrl...")
for i, pert_key in enumerate(all_to_score):
    logger.info(f"  [{i+1}/{len(all_to_score)}] {pert_key}")
    pred_vec = predict_screen(pert_key)
    if pred_vec is None:
        logger.warning(f"  Skipped {pert_key} (CD4 screen)")
        continue
    screen_pred_cache[pert_key] = pred_vec
    transport_cells = transport_cells_cache.pop(pert_key, None)
    if transport_cells is not None:
        screen_transport_store[pert_key] = transport_cells
    # Gene being knocked out, for leave-one-out signature scoring ("PDCD1+ctrl" -> "PDCD1").
    ko_gene = pert_key.split("+")[0]
    reep5_scores   = score_prediction(pred_vec, screen_reep5_ctrl_vec, ko_gene)
    emc7_scores = score_prediction(pred_vec, screen_emc7_ctrl_vec, ko_gene)
    raw_scores    = score_prediction(pred_vec, screen_ctrl_mean_global, ko_gene)
    screen_reep5_rows.append(  {"perturbation": pert_key, "split": get_split(pert_key), **reep5_scores})
    screen_emc7_rows.append({"perturbation": pert_key, "split": get_split(pert_key), **emc7_scores})
    screen_raw_rows.append(   {"perturbation": pert_key, "split": get_split(pert_key), **raw_scores})

screen_reep5_results_df   = pd.DataFrame(screen_reep5_rows).sort_values("cyto_minus_exhaust_delta", ascending=False)
screen_emc7_results_df = pd.DataFrame(screen_emc7_rows).sort_values("cyto_minus_exhaust_delta", ascending=False)
screen_raw_results_df    = pd.DataFrame(screen_raw_rows).sort_values("cyto_minus_exhaust_delta", ascending=False)

# Built with candidates_only, not split == "candidate": the split filter dropped every
# reference regulator that is also a screen perturbation (BATF, HAVCR2, PDCD1 and the rest),
# so the candidate plots and CSVs were missing exactly the genes with known expected
# directions. These frames feed both, so one definition keeps them consistent.
screen_reep5_results_candidate_df   = candidates_only(screen_reep5_results_df).sort_values("cyto_minus_exhaust_delta", ascending=False)
screen_emc7_results_candidate_df = candidates_only(screen_emc7_results_df).sort_values("cyto_minus_exhaust_delta", ascending=False)
screen_raw_results_candidate_df    = candidates_only(screen_raw_results_df).sort_values("cyto_minus_exhaust_delta", ascending=False)

# One file per baseline, each with a candidate-only companion.
write_baseline_tables(
    {"reep5": screen_reep5_results_df, "emc7": screen_emc7_results_df,
     "raw": screen_raw_results_df},
    screen_signature_pert_results_save_dir, "Screen_ctrl_signature_scores",
    "mem_eff_minus_exhaust_delta")

# Per-cell predictions in the reduced transport space, the input to optimal transport.
# Deltas are formed per cell against ctrl_observed on the same row, so the OT displacement
# cancels where it is shared and only the perturbation effect is left.
if screen_transport_store:
    transport_names = list(screen_transport_store)
    empty = np.zeros((0, 0), np.float32)
    transport_npz = screen_signature_pert_results_save_dir / "per_cell_transport_genes.npz"
    np.savez_compressed(
        transport_npz,
        perturbations=np.array(transport_names),
        genes=np.array(TRANSPORT_GENES),
        cells=np.stack([screen_transport_store[k] for k in transport_names]),
        ctrl_observed=screen_pool_transport,
        ctrl_reep5=(screen_reep5_cells_transport
                    if screen_reep5_cells_transport is not None else empty),
        ctrl_emc7=(screen_emc7_cells_transport
                   if screen_emc7_cells_transport is not None else empty),
        pool_cell_ids=screen_pool_cell_ids)
    logger.info(f"Saved per-cell transport store for {len(transport_names)} perturbations x "
                f"{screen_pool_transport.shape[0]} cells x {len(TRANSPORT_GENES)} genes "
                f"({transport_npz.stat().st_size / 1e6:.1f} MB) -> {transport_npz.name}")

# Z-score normalization across all CD4 screen predictions (computed after full cache is built)
if len(screen_pred_cache) >= 2:
    screen_keys       = list(screen_pred_cache.keys())
    screen_all_preds  = np.stack([screen_pred_cache[k] for k in screen_keys])  # (n_perts, n_genes)

    # --- FULL-GENE profile export (hybrid scGPT -> STATE workflow) --------------------
    # screen_all_preds is the complete predicted transcriptome per perturbation in CD4 screen
    # space, which this script has always computed and then thrown away, keeping only the
    # signature-panel summaries. The hybrid workflow needs exactly this matrix: scGPT can
    # score ANY gene in its vocabulary, so profiles generated here for perturbations that
    # were never in the screen become synthetic training examples for STATE -- which turns
    # those perturbations from "unseen" (a STATE one-hot cannot encode them at all, their
    # embeddings stay at init) into "seen". Saved uncompressed-float32 npz alongside the
    # control baseline, so a delta can be reconstructed without rerunning prediction.
    #
    # Quality of these profiles is the load-bearing assumption of that workflow. On this
    # screen scGPT's held-out pearson_delta_de is 0.662, which survives the shuffled null,
    # so the DE genes carry real signal -- but profiles for genes ENTIRELY absent from the
    # screen are only supported by candidate-rho agreement with literature (+0.345 nominal,
    # p=0.145 after best-of-30 correction). Treat the absent-gene profiles as the part that
    # still needs validating.
    _prof_npz = screen_signature_pert_results_save_dir / "screen_full_gene_profiles.npz"
    # screen_ctrl_mean_global (l.348) is the CD4 SCREEN control mean in perturbation gene space.
    # Do NOT use ctrl_mean_pert_space here -- that is the LUAD control (l.330), and pairing
    # CD4 screen predictions with a LUAD baseline would make every exported delta the
    # domain-shift artefact rather than the perturbation effect.
    _ctrl_full = np.asarray(screen_ctrl_mean_global, dtype=np.float32)
    assert _ctrl_full.shape[0] == screen_all_preds.shape[1], (
        f"control baseline {_ctrl_full.shape} does not match profile width "
        f"{screen_all_preds.shape}")
    np.savez_compressed(
        _prof_npz,
        perturbations=np.array(screen_keys, dtype=object),
        genes=np.array(pert_gene_list, dtype=object),
        predicted=screen_all_preds.astype(np.float32),
        ctrl_mean=_ctrl_full,
        split=np.array([get_split(k) for k in screen_keys], dtype=object),
    )
    logger.info(f"Saved FULL-GENE CD4 screen profiles: {screen_all_preds.shape[0]} perturbations "
                f"x {screen_all_preds.shape[1]} genes "
                f"({_prof_npz.stat().st_size / 1e6:.1f} MB) -> {_prof_npz.name}")
    # ---------------------------------------------------------------------------------

    screen_mean_pred  = screen_all_preds.mean(axis=0)
    screen_std_pred   = screen_all_preds.std(axis=0)
    # Robust centring, written to a SECOND table; mean/SD above stays primary. Same argument
    # as the LUAD block: the reference is the mean and SD ACROSS perturbations, so a handful
    # of extreme perturbations shift the location for everyone and inflate the denominator,
    # shrinking every other score. Median/MAD is immune to both. It is reported ALONGSIDE,
    # not instead of, so the two can be compared on the same runs.
    screen_med_pred   = np.median(screen_all_preds, axis=0)
    screen_mad_pred   = np.median(np.abs(screen_all_preds - screen_med_pred), axis=0) * 1.4826
    screen_zscore_rows = []
    screen_zscore_robust_rows = []
    for zscore_key in screen_keys:
        z  = (screen_pred_cache[zscore_key] - screen_mean_pred) / (screen_std_pred + 1e-9)
        zr = (screen_pred_cache[zscore_key] - screen_med_pred) / (screen_mad_pred + 1e-9)
        # Leave-one-out here too -- see the LUAD z-score block. The z-score is the primary
        # ranking, so the self-knockout artefact has to be removed here as well.
        drop_idx  = gene2idx.get(zscore_key.split("+")[0])
        ci, mi, ei = (loo_indices(cyto_idx, drop_idx), loo_indices(mem_eff_idx, drop_idx),
                         loo_indices(exhaust_idx, drop_idx))
        ti, ni = loo_indices(treg_idx, drop_idx), loo_indices(naive_cm_idx, drop_idx)
        cz = float(np.mean(z[ci])) if ci else np.nan
        mz = float(np.mean(z[mi])) if mi else np.nan
        ez = float(np.mean(z[ei])) if ei else np.nan
        tz = float(np.mean(z[ti])) if ti else np.nan
        nz = float(np.mean(z[ni])) if ni else np.nan
        czr = float(np.mean(zr[ci])) if ci else np.nan
        mzr = float(np.mean(zr[mi])) if mi else np.nan
        ezr = float(np.mean(zr[ei])) if ei else np.nan
        tzr = float(np.mean(zr[ti])) if ti else np.nan
        nzr = float(np.mean(zr[ni])) if ni else np.nan
        screen_zscore_robust_rows.append({
            "perturbation":                  zscore_key,
            "split":                         get_split(zscore_key),
            "cyto_zscore":                    round(czr,       6),
            "mem_eff_zscore":                 round(mzr,       6),
            "exhaust_zscore":                 round(ezr,       6),
            "treg_zscore":                    round(tzr,       6),
            "naive_cm_zscore":                round(nzr,       6),
            "cyto_minus_exhaust_zscore":      round(czr - ezr, 6),
            "mem_eff_minus_exhaust_zscore":   round(mzr - ezr, 6),
            "naive_cm_minus_exhaust_zscore":  round(nzr - ezr, 6),
            "mem_eff_minus_treg_zscore":      round(mzr - tzr, 6),
            "naive_cm_minus_treg_zscore":     round(nzr - tzr, 6),
        })
        screen_zscore_rows.append({
            "perturbation":                  zscore_key,
            "split":                         get_split(zscore_key),
            "cyto_zscore":                    round(cz,       6),
            "mem_eff_zscore":                 round(mz,       6),
            "exhaust_zscore":                 round(ez,       6),
            "treg_zscore":                    round(tz,       6),
            "naive_cm_zscore":                round(nz,       6),
            "cyto_minus_exhaust_zscore":      round(cz - ez, 6),
            "mem_eff_minus_exhaust_zscore":   round(mz - ez, 6),
            "naive_cm_minus_exhaust_zscore":  round(nz - ez, 6),
            "mem_eff_minus_treg_zscore":      round(mz - tz, 6),
            "naive_cm_minus_treg_zscore":     round(nz - tz, 6),
        })
    screen_zscore_results_df = pd.DataFrame(screen_zscore_rows).sort_values(
        "cyto_minus_exhaust_zscore", ascending=False)
    screen_zscore_robust_df = pd.DataFrame(screen_zscore_robust_rows).sort_values(
        "cyto_minus_exhaust_zscore", ascending=False)
    _rob_path = (screen_signature_pert_results_save_dir /
                 "Screen_ctrl_signature_scores_zscore_robust.csv")
    screen_zscore_robust_df.to_csv(_rob_path, index=False)
    logger.info(f"wrote robust (median/MAD) in-screen scores -> {_rob_path.name}")

    screen_zscore_csv_path = screen_signature_pert_results_save_dir / "Screen_ctrl_signature_scores_zscore.csv"
    screen_zscore_results_df.sort_values("mem_eff_minus_exhaust_zscore", ascending=False).to_csv(screen_zscore_csv_path, index=False)
    logger.info(f"Saved CD4 screen z-score scores → {screen_zscore_csv_path}")
    screen_zscore_results_candidate_df = candidates_only(screen_zscore_results_df).sort_values("cyto_minus_exhaust_zscore", ascending=False)
    screen_zscore_candidate_csv_path = screen_signature_pert_results_save_dir / "Screen_ctrl_signature_scores_zscore_candidate.csv"
    screen_zscore_results_candidate_df.sort_values("mem_eff_minus_exhaust_zscore", ascending=False).to_csv(screen_zscore_candidate_csv_path, index=False)
    logger.info(f"Saved CD4 screen z-score candidate scores → {screen_zscore_candidate_csv_path}")
else:
    screen_zscore_results_df = pd.DataFrame()
    screen_zscore_results_candidate_df = pd.DataFrame()
    logger.warning("Too few CD4 screen predictions for z-score normalization")

# Log top hits
logger.info(f"\n=== CD4 screen CTRL: TOP 10 MEM/EFF−EXHAUST NET (mem/eff-favoring) (REEP5 corrected) ===")
for _, r in screen_reep5_results_df.sort_values("mem_eff_minus_exhaust_delta", ascending=False).head(10).iterrows():
    logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                f"Δcyto={r['delta_cyto']:+.4f}  Δmem_eff={r['delta_mem_eff']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                f"net_cyto={r['cyto_minus_exhaust_delta']:+.4f}  net_mem_eff={r['mem_eff_minus_exhaust_delta']:+.4f}")
logger.info(f"\n=== CD4 screen CTRL: TOP 10 MEM/EFF−EXHAUST NET (exhaust-favoring) (REEP5 corrected) ===")
for _, r in screen_reep5_results_df.sort_values("mem_eff_minus_exhaust_delta", ascending=False).tail(10).iterrows():
    logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                f"Δcyto={r['delta_cyto']:+.4f}  Δmem_eff={r['delta_mem_eff']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                f"net_cyto={r['cyto_minus_exhaust_delta']:+.4f}  net_mem_eff={r['mem_eff_minus_exhaust_delta']:+.4f}")
logger.info(f"\n=== CD4 screen CTRL: TOP 10 MEM/EFF−EXHAUST NET (mem/eff-favoring) (EMC7 corrected) ===")
for _, r in screen_emc7_results_df.sort_values("mem_eff_minus_exhaust_delta", ascending=False).head(10).iterrows():
    logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                f"Δcyto={r['delta_cyto']:+.4f}  Δmem_eff={r['delta_mem_eff']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                f"net_cyto={r['cyto_minus_exhaust_delta']:+.4f}  net_mem_eff={r['mem_eff_minus_exhaust_delta']:+.4f}")
logger.info(f"\n=== CD4 screen CTRL: TOP 10 MEM/EFF−EXHAUST NET (exhaust-favoring) (EMC7 corrected) ===")
for _, r in screen_emc7_results_df.sort_values("mem_eff_minus_exhaust_delta", ascending=False).tail(10).iterrows():
    logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                f"Δcyto={r['delta_cyto']:+.4f}  Δmem_eff={r['delta_mem_eff']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                f"net_cyto={r['cyto_minus_exhaust_delta']:+.4f}  net_mem_eff={r['mem_eff_minus_exhaust_delta']:+.4f}")
logger.info(f"\n=== CD4 screen CTRL: TOP 10 MEM/EFF−EXHAUST NET (mem/eff-favoring) (RAW) ===")
for _, r in screen_raw_results_df.sort_values("mem_eff_minus_exhaust_delta", ascending=False).head(10).iterrows():
    logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                f"Δcyto={r['delta_cyto']:+.4f}  Δmem_eff={r['delta_mem_eff']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                f"net_cyto={r['cyto_minus_exhaust_delta']:+.4f}  net_mem_eff={r['mem_eff_minus_exhaust_delta']:+.4f}")
logger.info(f"\n=== CD4 screen CTRL: TOP 10 MEM/EFF−EXHAUST NET (exhaust-favoring) (RAW) ===")
for _, r in screen_raw_results_df.sort_values("mem_eff_minus_exhaust_delta", ascending=False).tail(10).iterrows():
    logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                f"Δcyto={r['delta_cyto']:+.4f}  Δmem_eff={r['delta_mem_eff']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                f"net_cyto={r['cyto_minus_exhaust_delta']:+.4f}  net_mem_eff={r['mem_eff_minus_exhaust_delta']:+.4f}")
if not screen_zscore_results_df.empty:
    logger.info(f"\n=== CD4 screen CTRL: TOP 10 MEM/EFF−EXHAUST NET (mem/eff-favoring) (Z-SCORE) ===")
    for _, r in screen_zscore_results_df.sort_values("mem_eff_minus_exhaust_zscore", ascending=False).head(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"cyto_z={r['cyto_zscore']:+.4f}  mem_eff_z={r['mem_eff_zscore']:+.4f}  exhaust_z={r['exhaust_zscore']:+.4f}  "
                    f"net_cyto_z={r['cyto_minus_exhaust_zscore']:+.4f}  net_mem_eff_z={r['mem_eff_minus_exhaust_zscore']:+.4f}")
    logger.info(f"\n=== CD4 screen CTRL: TOP 10 MEM/EFF−EXHAUST NET (exhaust-favoring) (Z-SCORE) ===")
    for _, r in screen_zscore_results_df.sort_values("mem_eff_minus_exhaust_zscore", ascending=False).tail(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"cyto_z={r['cyto_zscore']:+.4f}  mem_eff_z={r['mem_eff_zscore']:+.4f}  exhaust_z={r['exhaust_zscore']:+.4f}  "
                    f"net_cyto_z={r['cyto_minus_exhaust_zscore']:+.4f}  net_mem_eff_z={r['mem_eff_minus_exhaust_zscore']:+.4f}")

# Per-perturbation gene CSVs
screen_gene_csv_dir = screen_signature_pert_results_save_dir / "gene_scores"
screen_gene_csv_dir.mkdir(parents=True, exist_ok=True)
for pert_key in all_to_score:
    pred_vec = screen_pred_cache.get(pert_key)
    if pred_vec is None:
        continue
    gene_rows = []
    for gene in SCORE_SIG_GENES:
        if gene not in gene2idx:
            continue
        idx      = gene2idx[gene]
        ctrl_val = screen_ctrl_mean_global[idx]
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
        screen_gene_csv_dir / f"{pert_key}_gene_scores.csv", index=False
    )

# REEP5 scatter plot
fig, ax = plt.subplots(figsize=(11, 8))
for split, style in split_style.items():
    sub = screen_reep5_results_df[screen_reep5_results_df["split"] == split]
    ax.scatter(sub["delta_exhaust"], sub["delta_cyto"],
               c=style["color"], s=style["s"], marker=style["marker"],
               alpha=0.75, label=split.capitalize(),
               edgecolors="white", linewidths=0.4, zorder=3)
for _, r in screen_reep5_results_df.iterrows():
    gene = r["perturbation"].replace("+ctrl", "")
    ax.annotate(gene, (r["delta_exhaust"], r["delta_cyto"]),
                fontsize=7.5, ha="left", va="bottom",
                xytext=(3, 3), textcoords="offset points")
ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
xl, yl = ax.get_xlim(), ax.get_ylim()
yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
ax.set_xlim(xl); ax.set_ylim(yl)
ax.set_xlabel("Δ Exhaustion Score (vs. REEP5 baseline)", fontsize=12)
ax.set_ylabel("Δ Cytotoxicity Score (vs. REEP5 baseline)", fontsize=12)
ax.set_title("Predicted Perturbation Effects - CD4 screen Ctrl Cells\n"
             f"(REEP5 ctrl baseline, pool_size={pool_screen})", fontsize=13)
for txt, xy, ha, va, col in [
    ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
    ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
    ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
    ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
]:
    ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=col)
handles = [mpatches.Patch(color=v["color"], label=k.capitalize()) for k, v in split_style.items()]
ax.legend(handles=handles, title="Split", loc="center left",
          bbox_to_anchor=(1.01, 0.5), fontsize=9)
plt.tight_layout()
screen_scatter_path = screen_plots_save_dir / "Screen_ctrl_cyto_vs_exhaust_scatter_reep5.png"
screen_scatter_path = route(screen_scatter_path)
fig.savefig(screen_scatter_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen REEP5 scatter → {screen_scatter_path}")

# REEP5 scatter plot (candidate genes)
fig, ax = plt.subplots(figsize=(11, 8))
for split, style in split_style.items():
    sub = screen_reep5_results_candidate_df[screen_reep5_results_candidate_df["split"] == split]
    ax.scatter(sub["delta_exhaust"], sub["delta_cyto"],
               c=style["color"], s=style["s"], marker=style["marker"],
               alpha=0.75, label=split.capitalize(),
               edgecolors="white", linewidths=0.4, zorder=3)
for _, r in screen_reep5_results_candidate_df.iterrows():
    gene = r["perturbation"].replace("+ctrl", "")
    ax.annotate(gene, (r["delta_exhaust"], r["delta_cyto"]),
                fontsize=7.5, ha="left", va="bottom",
                xytext=(3, 3), textcoords="offset points")
ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
xl, yl = ax.get_xlim(), ax.get_ylim()
yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
ax.set_xlim(xl); ax.set_ylim(yl)
ax.set_xlabel("Δ Exhaustion Score (vs. REEP5 baseline)", fontsize=12)
ax.set_ylabel("Δ Cytotoxicity Score (vs. REEP5 baseline)", fontsize=12)
ax.set_title("Predicted Perturbation Effects - CD4 screen Ctrl Cells\n"
             f"(REEP5 ctrl baseline, pool_size={pool_screen})", fontsize=13)
for txt, xy, ha, va, col in [
    ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
    ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
    ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
    ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
]:
    ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=col)
handles = [mpatches.Patch(color=v["color"], label=k.capitalize()) for k, v in split_style.items()]
ax.legend(handles=handles, title="Split", loc="center left",
          bbox_to_anchor=(1.01, 0.5), fontsize=9)
plt.tight_layout()
screen_scatter_path = screen_plots_save_dir / "Screen_ctrl_cyto_vs_exhaust_scatter_reep5_candidate.png"
screen_scatter_path = route(screen_scatter_path)
fig.savefig(screen_scatter_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen REEP5 scatter → {screen_scatter_path}")

# EMC7 scatter plot
fig, ax = plt.subplots(figsize=(11, 8))
for split, style in split_style.items():
    sub = screen_emc7_results_df[screen_emc7_results_df["split"] == split]
    ax.scatter(sub["delta_exhaust"], sub["delta_cyto"],
               c=style["color"], s=style["s"], marker=style["marker"],
               alpha=0.75, label=split.capitalize(),
               edgecolors="white", linewidths=0.4, zorder=3)
for _, r in screen_emc7_results_df.iterrows():
    gene = r["perturbation"].replace("+ctrl", "")
    ax.annotate(gene, (r["delta_exhaust"], r["delta_cyto"]),
                fontsize=7.5, ha="left", va="bottom",
                xytext=(3, 3), textcoords="offset points")
ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
xl, yl = ax.get_xlim(), ax.get_ylim()
yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
ax.set_xlim(xl); ax.set_ylim(yl)
ax.set_xlabel("Δ Exhaustion Score (vs. EMC7 baseline)", fontsize=12)
ax.set_ylabel("Δ Cytotoxicity Score (vs. EMC7 baseline)", fontsize=12)
ax.set_title("Predicted Perturbation Effects - CD4 screen Ctrl Cells\n"
             f"(EMC7 ctrl baseline, pool_size={pool_screen})", fontsize=13)
for txt, xy, ha, va, col in [
    ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
    ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
    ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
    ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
]:
    ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=col)
handles = [mpatches.Patch(color=v["color"], label=k.capitalize()) for k, v in split_style.items()]
ax.legend(handles=handles, title="Split", loc="center left",
          bbox_to_anchor=(1.01, 0.5), fontsize=9)
plt.tight_layout()
screen_emc7_scatter_path = screen_plots_save_dir / "Screen_ctrl_cyto_vs_exhaust_scatter_emc7.png"
screen_emc7_scatter_path = route(screen_emc7_scatter_path)
fig.savefig(screen_emc7_scatter_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen EMC7 scatter → {screen_emc7_scatter_path}")

# EMC7 scatter plot (candidate genes)
fig, ax = plt.subplots(figsize=(11, 8))
for split, style in split_style.items():
    sub = screen_emc7_results_candidate_df[screen_emc7_results_candidate_df["split"] == split]
    ax.scatter(sub["delta_exhaust"], sub["delta_cyto"],
               c=style["color"], s=style["s"], marker=style["marker"],
               alpha=0.75, label=split.capitalize(),
               edgecolors="white", linewidths=0.4, zorder=3)
for _, r in screen_emc7_results_candidate_df.iterrows():
    gene = r["perturbation"].replace("+ctrl", "")
    ax.annotate(gene, (r["delta_exhaust"], r["delta_cyto"]),
                fontsize=7.5, ha="left", va="bottom",
                xytext=(3, 3), textcoords="offset points")
ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
xl, yl = ax.get_xlim(), ax.get_ylim()
yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
ax.set_xlim(xl); ax.set_ylim(yl)
ax.set_xlabel("Δ Exhaustion Score (vs. EMC7 baseline)", fontsize=12)
ax.set_ylabel("Δ Cytotoxicity Score (vs. EMC7 baseline)", fontsize=12)
ax.set_title("Predicted Perturbation Effects - CD4 screen Ctrl Cells\n"
             f"(EMC7 ctrl baseline, pool_size={pool_screen})", fontsize=13)
for txt, xy, ha, va, col in [
    ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
    ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
    ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
    ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
]:
    ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=col)
handles = [mpatches.Patch(color=v["color"], label=k.capitalize()) for k, v in split_style.items()]
ax.legend(handles=handles, title="Split", loc="center left",
          bbox_to_anchor=(1.01, 0.5), fontsize=9)
plt.tight_layout()
screen_emc7_scatter_path = screen_plots_save_dir / "Screen_ctrl_cyto_vs_exhaust_scatter_emc7_candidate.png"
screen_emc7_scatter_path = route(screen_emc7_scatter_path)
fig.savefig(screen_emc7_scatter_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen EMC7 scatter → {screen_emc7_scatter_path}")

# Raw scatter plot (vs. raw CD4 screen ctrl mean baseline)
fig, ax = plt.subplots(figsize=(11, 8))
for split, style in split_style.items():
    sub = screen_raw_results_df[screen_raw_results_df["split"] == split]
    ax.scatter(sub["delta_exhaust"], sub["delta_cyto"],
               c=style["color"], s=style["s"], marker=style["marker"],
               alpha=0.75, label=split.capitalize(),
               edgecolors="white", linewidths=0.4, zorder=3)
for _, r in screen_raw_results_df.iterrows():
    gene = r["perturbation"].replace("+ctrl", "")
    ax.annotate(gene, (r["delta_exhaust"], r["delta_cyto"]),
                fontsize=7.5, ha="left", va="bottom",
                xytext=(3, 3), textcoords="offset points")
ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
xl, yl = ax.get_xlim(), ax.get_ylim()
yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
ax.set_xlim(xl); ax.set_ylim(yl)
ax.set_xlabel("Δ Exhaustion Score (vs. raw CD4 screen ctrl mean)", fontsize=12)
ax.set_ylabel("Δ Cytotoxicity Score (vs. raw CD4 screen ctrl mean)", fontsize=12)
ax.set_title("Predicted Perturbation Effects - CD4 screen Ctrl Cells\n"
             f"(raw ctrl mean baseline, pool_size={pool_screen})", fontsize=13)
for txt, xy, ha, va, col in [
    ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
    ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
    ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
    ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
]:
    ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=col)
handles = [mpatches.Patch(color=v["color"], label=k.capitalize()) for k, v in split_style.items()]
ax.legend(handles=handles, title="Split", loc="center left",
          bbox_to_anchor=(1.01, 0.5), fontsize=9)
plt.tight_layout()
screen_raw_scatter_path = screen_plots_save_dir / "Screen_ctrl_cyto_vs_exhaust_scatter_raw.png"
screen_raw_scatter_path = route(screen_raw_scatter_path)
fig.savefig(screen_raw_scatter_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen raw scatter → {screen_raw_scatter_path}")

# Raw scatter plot (vs. raw CD4 screen ctrl mean baseline, candidate genes)
fig, ax = plt.subplots(figsize=(11, 8))
for split, style in split_style.items():
    sub = screen_raw_results_candidate_df[screen_raw_results_candidate_df["split"] == split]
    ax.scatter(sub["delta_exhaust"], sub["delta_cyto"],
               c=style["color"], s=style["s"], marker=style["marker"],
               alpha=0.75, label=split.capitalize(),
               edgecolors="white", linewidths=0.4, zorder=3)
for _, r in screen_raw_results_candidate_df.iterrows():
    gene = r["perturbation"].replace("+ctrl", "")
    ax.annotate(gene, (r["delta_exhaust"], r["delta_cyto"]),
                fontsize=7.5, ha="left", va="bottom",
                xytext=(3, 3), textcoords="offset points")
ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
xl, yl = ax.get_xlim(), ax.get_ylim()
yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
ax.set_xlim(xl); ax.set_ylim(yl)
ax.set_xlabel("Δ Exhaustion Score (vs. raw CD4 screen ctrl mean)", fontsize=12)
ax.set_ylabel("Δ Cytotoxicity Score (vs. raw CD4 screen ctrl mean)", fontsize=12)
ax.set_title("Predicted Perturbation Effects - CD4 screen Ctrl Cells\n"
             f"(raw ctrl mean baseline, pool_size={pool_screen})", fontsize=13)
for txt, xy, ha, va, col in [
    ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
    ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
    ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
    ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
]:
    ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=col)
handles = [mpatches.Patch(color=v["color"], label=k.capitalize()) for k, v in split_style.items()]
ax.legend(handles=handles, title="Split", loc="center left",
          bbox_to_anchor=(1.01, 0.5), fontsize=9)
plt.tight_layout()
screen_raw_scatter_path = screen_plots_save_dir / "Screen_ctrl_cyto_vs_exhaust_scatter_raw_candidate.png"
screen_raw_scatter_path = route(screen_raw_scatter_path)
fig.savefig(screen_raw_scatter_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen raw scatter → {screen_raw_scatter_path}")

# Z-score scatter plot
if not screen_zscore_results_df.empty:
    fig, ax = plt.subplots(figsize=(11, 8))
    for split, style in split_style.items():
        sub = screen_zscore_results_df[screen_zscore_results_df["split"] == split]
        ax.scatter(sub["exhaust_zscore"], sub["cyto_zscore"],
                   c=style["color"], s=style["s"], marker=style["marker"],
                   alpha=0.75, label=split.capitalize(),
                   edgecolors="white", linewidths=0.4, zorder=3)
    for _, r in screen_zscore_results_df.iterrows():
        gene = r["perturbation"].replace("+ctrl", "")
        ax.annotate(gene, (r["exhaust_zscore"], r["cyto_zscore"]),
                    fontsize=7.5, ha="left", va="bottom",
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
    ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xlabel("Exhaustion Z-Score", fontsize=12)
    ax.set_ylabel("Cytotoxicity Z-Score", fontsize=12)
    ax.set_title("Predicted Perturbation Effects - CD4 screen Ctrl Cells\n"
                 "(Z-score normalized across all perturbations)", fontsize=13)
    for txt, xy, ha, va, col in [
        ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
        ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
        ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
        ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
    ]:
        ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=col)
    handles = [mpatches.Patch(color=v["color"], label=k.capitalize()) for k, v in split_style.items()]
    ax.legend(handles=handles, title="Split", loc="center left",
              bbox_to_anchor=(1.01, 0.5), fontsize=9)
    plt.tight_layout()
    screen_zscore_scatter_path = screen_plots_save_dir / "Screen_ctrl_cyto_vs_exhaust_scatter_zscore.png"
    screen_zscore_scatter_path = route(screen_zscore_scatter_path)
    fig.savefig(screen_zscore_scatter_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved CD4 screen z-score scatter → {screen_zscore_scatter_path}")

# Z-score scatter plot (candidate genes)
if not screen_zscore_results_candidate_df.empty:
    fig, ax = plt.subplots(figsize=(11, 8))
    for split, style in split_style.items():
        sub = screen_zscore_results_candidate_df[screen_zscore_results_candidate_df["split"] == split]
        ax.scatter(sub["exhaust_zscore"], sub["cyto_zscore"],
                   c=style["color"], s=style["s"], marker=style["marker"],
                   alpha=0.75, label=split.capitalize(),
                   edgecolors="white", linewidths=0.4, zorder=3)
    for _, r in screen_zscore_results_candidate_df.iterrows():
        gene = r["perturbation"].replace("+ctrl", "")
        ax.annotate(gene, (r["exhaust_zscore"], r["cyto_zscore"]),
                    fontsize=7.5, ha="left", va="bottom",
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
    ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xlabel("Exhaustion Z-Score", fontsize=12)
    ax.set_ylabel("Cytotoxicity Z-Score", fontsize=12)
    ax.set_title("Predicted Perturbation Effects - CD4 screen Ctrl Cells\n"
                 "(Z-score normalized across all perturbations)", fontsize=13)
    for txt, xy, ha, va, col in [
        ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
        ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
        ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
        ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
    ]:
        ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=col)
    handles = [mpatches.Patch(color=v["color"], label=k.capitalize()) for k, v in split_style.items()]
    ax.legend(handles=handles, title="Split", loc="center left",
              bbox_to_anchor=(1.01, 0.5), fontsize=9)
    plt.tight_layout()
    screen_zscore_scatter_path = screen_plots_save_dir / "Screen_ctrl_cyto_vs_exhaust_scatter_zscore_candidate.png"
    screen_zscore_scatter_path = route(screen_zscore_scatter_path)
    fig.savefig(screen_zscore_scatter_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved CD4 screen z-score scatter → {screen_zscore_scatter_path}")

# REEP5 bar charts
handles2 = [mpatches.Patch(color="#228833", label="Cytotoxicity-enhancing"),
            mpatches.Patch(color="#cc3311", label="Exhaustion-inducing")]
bar_colors = ["#228833" if v >= 0 else "#cc3311"
              for v in screen_reep5_results_df["cyto_minus_exhaust_delta"]]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(screen_reep5_results_df["perturbation"].str.replace("+ctrl", "", regex=False),
        screen_reep5_results_df["cyto_minus_exhaust_delta"],
        color=bar_colors, edgecolor="white", linewidth=0.4)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(REEP5 baseline, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
ax.invert_yaxis()
ax.legend(handles=handles2, fontsize=9)
plt.tight_layout()
screen_bar_path = screen_plots_save_dir / "Screen_ctrl_bar_cyto_vs_exhaust_reep5.png"
screen_bar_path = route(screen_bar_path)
fig.savefig(screen_bar_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen REEP5 bar chart → {screen_bar_path}")

top_screen_df = head_tail(screen_reep5_results_df)
bar_colors = ["#228833" if v >= 0 else "#cc3311"
              for v in top_screen_df["cyto_minus_exhaust_delta"]]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(top_screen_df["perturbation"].str.replace("+ctrl", "", regex=False),
        top_screen_df["cyto_minus_exhaust_delta"],
        color=bar_colors, edgecolor="white", linewidth=0.4)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(REEP5 baseline, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
ax.invert_yaxis()
ax.legend(handles=handles2, fontsize=9)
plt.tight_layout()
screen_top_bar_path = screen_plots_save_dir / "Screen_ctrl_top_hits_bar_cyto_vs_exhaust_reep5.png"
screen_top_bar_path = route(screen_top_bar_path)
fig.savefig(screen_top_bar_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen REEP5 top hits bar chart → {screen_top_bar_path}")

# REEP5 bar charts (candidate genes)
handles2 = [mpatches.Patch(color="#228833", label="Cytotoxicity-enhancing"),
            mpatches.Patch(color="#cc3311", label="Exhaustion-inducing")]
bar_colors = ["#228833" if v >= 0 else "#cc3311"
              for v in screen_reep5_results_candidate_df["cyto_minus_exhaust_delta"]]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(screen_reep5_results_candidate_df["perturbation"].str.replace("+ctrl", "", regex=False),
        screen_reep5_results_candidate_df["cyto_minus_exhaust_delta"],
        color=bar_colors, edgecolor="white", linewidth=0.4)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(REEP5 baseline, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
ax.invert_yaxis()
ax.legend(handles=handles2, fontsize=9)
plt.tight_layout()
screen_bar_path = screen_plots_save_dir / "Screen_ctrl_bar_cyto_vs_exhaust_reep5_candidate.png"
screen_bar_path = route(screen_bar_path)
fig.savefig(screen_bar_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen REEP5 bar chart → {screen_bar_path}")

top_screen_df = head_tail(screen_reep5_results_candidate_df)
bar_colors = ["#228833" if v >= 0 else "#cc3311"
              for v in top_screen_df["cyto_minus_exhaust_delta"]]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(top_screen_df["perturbation"].str.replace("+ctrl", "", regex=False),
        top_screen_df["cyto_minus_exhaust_delta"],
        color=bar_colors, edgecolor="white", linewidth=0.4)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(REEP5 baseline, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
ax.invert_yaxis()
ax.legend(handles=handles2, fontsize=9)
plt.tight_layout()
screen_top_bar_path = screen_plots_save_dir / "Screen_ctrl_top_hits_bar_cyto_vs_exhaust_reep5_candidate.png"
screen_top_bar_path = route(screen_top_bar_path)
fig.savefig(screen_top_bar_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen REEP5 top hits bar chart → {screen_top_bar_path}")

# EMC7 bar charts
emc7_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                     for v in screen_emc7_results_df["cyto_minus_exhaust_delta"]]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(screen_emc7_results_df["perturbation"].str.replace("+ctrl", "", regex=False),
        screen_emc7_results_df["cyto_minus_exhaust_delta"],
        color=emc7_bar_colors, edgecolor="white", linewidth=0.4)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(EMC7 baseline, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
ax.invert_yaxis()
ax.legend(handles=handles2, fontsize=9)
plt.tight_layout()
screen_emc7_bar_path = screen_plots_save_dir / "Screen_ctrl_bar_cyto_vs_exhaust_emc7.png"
screen_emc7_bar_path = route(screen_emc7_bar_path)
fig.savefig(screen_emc7_bar_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen EMC7 bar chart → {screen_emc7_bar_path}")

top_screen_emc7_df = head_tail(screen_emc7_results_df)
emc7_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                     for v in top_screen_emc7_df["cyto_minus_exhaust_delta"]]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(top_screen_emc7_df["perturbation"].str.replace("+ctrl", "", regex=False),
        top_screen_emc7_df["cyto_minus_exhaust_delta"],
        color=emc7_bar_colors, edgecolor="white", linewidth=0.4)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(EMC7 baseline, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
ax.invert_yaxis()
ax.legend(handles=handles2, fontsize=9)
plt.tight_layout()
screen_emc7_top_bar_path = screen_plots_save_dir / "Screen_ctrl_top_hits_bar_cyto_vs_exhaust_emc7.png"
screen_emc7_top_bar_path = route(screen_emc7_top_bar_path)
fig.savefig(screen_emc7_top_bar_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen EMC7 top hits bar chart → {screen_emc7_top_bar_path}")

# EMC7 bar charts (candidate genes)
emc7_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                     for v in screen_emc7_results_candidate_df["cyto_minus_exhaust_delta"]]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(screen_emc7_results_candidate_df["perturbation"].str.replace("+ctrl", "", regex=False),
        screen_emc7_results_candidate_df["cyto_minus_exhaust_delta"],
        color=emc7_bar_colors, edgecolor="white", linewidth=0.4)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(EMC7 baseline, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
ax.invert_yaxis()
ax.legend(handles=handles2, fontsize=9)
plt.tight_layout()
screen_emc7_bar_path = screen_plots_save_dir / "Screen_ctrl_bar_cyto_vs_exhaust_emc7_candidate.png"
screen_emc7_bar_path = route(screen_emc7_bar_path)
fig.savefig(screen_emc7_bar_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen EMC7 bar chart → {screen_emc7_bar_path}")

top_screen_emc7_df = head_tail(screen_emc7_results_candidate_df)
emc7_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                     for v in top_screen_emc7_df["cyto_minus_exhaust_delta"]]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(top_screen_emc7_df["perturbation"].str.replace("+ctrl", "", regex=False),
        top_screen_emc7_df["cyto_minus_exhaust_delta"],
        color=emc7_bar_colors, edgecolor="white", linewidth=0.4)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(EMC7 baseline, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
ax.invert_yaxis()
ax.legend(handles=handles2, fontsize=9)
plt.tight_layout()
screen_emc7_top_bar_path = screen_plots_save_dir / "Screen_ctrl_top_hits_bar_cyto_vs_exhaust_emc7_candidate.png"
screen_emc7_top_bar_path = route(screen_emc7_top_bar_path)
fig.savefig(screen_emc7_top_bar_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen EMC7 top hits bar chart → {screen_emc7_top_bar_path}")

# Raw bar charts (vs. raw CD4 screen ctrl mean baseline)
raw_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                  for v in screen_raw_results_df["cyto_minus_exhaust_delta"]]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(screen_raw_results_df["perturbation"].str.replace("+ctrl", "", regex=False),
        screen_raw_results_df["cyto_minus_exhaust_delta"],
        color=raw_bar_colors, edgecolor="white", linewidth=0.4)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(Raw baseline, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
ax.invert_yaxis()
handles2 = [mpatches.Patch(color="#228833", label="Cytotoxicity-enhancing"),
            mpatches.Patch(color="#cc3311", label="Exhaustion-inducing")]
ax.legend(handles=handles2, fontsize=9)
plt.tight_layout()
screen_raw_bar_path = screen_plots_save_dir / "Screen_ctrl_bar_cyto_vs_exhaust_raw.png"
screen_raw_bar_path = route(screen_raw_bar_path)
fig.savefig(screen_raw_bar_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen raw bar chart → {screen_raw_bar_path}")

top_screen_raw_df = head_tail(screen_raw_results_df)
raw_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                  for v in top_screen_raw_df["cyto_minus_exhaust_delta"]]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(top_screen_raw_df["perturbation"].str.replace("+ctrl", "", regex=False),
        top_screen_raw_df["cyto_minus_exhaust_delta"],
        color=raw_bar_colors, edgecolor="white", linewidth=0.4)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(Raw baseline, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
ax.invert_yaxis()
ax.legend(handles=handles2, fontsize=9)
plt.tight_layout()
screen_raw_top_bar_path = screen_plots_save_dir / "Screen_ctrl_top_hits_bar_cyto_vs_exhaust_raw.png"
screen_raw_top_bar_path = route(screen_raw_top_bar_path)
fig.savefig(screen_raw_top_bar_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen raw top hits bar chart → {screen_raw_top_bar_path}")

# Raw bar charts (vs. raw CD4 screen ctrl mean baseline, candidate genes)
raw_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                  for v in screen_raw_results_candidate_df["cyto_minus_exhaust_delta"]]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(screen_raw_results_candidate_df["perturbation"].str.replace("+ctrl", "", regex=False),
        screen_raw_results_candidate_df["cyto_minus_exhaust_delta"],
        color=raw_bar_colors, edgecolor="white", linewidth=0.4)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(Raw baseline, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
ax.invert_yaxis()
handles2 = [mpatches.Patch(color="#228833", label="Cytotoxicity-enhancing"),
            mpatches.Patch(color="#cc3311", label="Exhaustion-inducing")]
ax.legend(handles=handles2, fontsize=9)
plt.tight_layout()
screen_raw_bar_path = screen_plots_save_dir / "Screen_ctrl_bar_cyto_vs_exhaust_raw_candidate.png"
screen_raw_bar_path = route(screen_raw_bar_path)
fig.savefig(screen_raw_bar_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen raw bar chart → {screen_raw_bar_path}")

top_screen_raw_df = head_tail(screen_raw_results_candidate_df)
raw_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                  for v in top_screen_raw_df["cyto_minus_exhaust_delta"]]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(top_screen_raw_df["perturbation"].str.replace("+ctrl", "", regex=False),
        top_screen_raw_df["cyto_minus_exhaust_delta"],
        color=raw_bar_colors, edgecolor="white", linewidth=0.4)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(Raw baseline, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
ax.invert_yaxis()
ax.legend(handles=handles2, fontsize=9)
plt.tight_layout()
screen_raw_top_bar_path = screen_plots_save_dir / "Screen_ctrl_top_hits_bar_cyto_vs_exhaust_raw_candidate.png"
screen_raw_top_bar_path = route(screen_raw_top_bar_path)
fig.savefig(screen_raw_top_bar_path, dpi=150, bbox_inches="tight")
plt.close()
logger.info(f"Saved CD4 screen raw top hits bar chart → {screen_raw_top_bar_path}")

# Z-score bar charts
if not screen_zscore_results_df.empty:
    handles2 = [mpatches.Patch(color="#228833", label="Cytotoxicity-enhancing"),
                mpatches.Patch(color="#cc3311", label="Exhaustion-inducing")]
    zscore_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                         for v in screen_zscore_results_df["cyto_minus_exhaust_zscore"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(screen_zscore_results_df["perturbation"].str.replace("+ctrl", "", regex=False),
            screen_zscore_results_df["cyto_minus_exhaust_zscore"],
            color=zscore_bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Z-Score (cyto_z − exhaust_z)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(Z-score, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    screen_zscore_bar_path = screen_plots_save_dir / "Screen_ctrl_bar_cyto_vs_exhaust_zscore.png"
    screen_zscore_bar_path = route(screen_zscore_bar_path)
    fig.savefig(screen_zscore_bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved CD4 screen z-score bar chart → {screen_zscore_bar_path}")

    top_screen_z_df = head_tail(screen_zscore_results_df)
    zscore_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                         for v in top_screen_z_df["cyto_minus_exhaust_zscore"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_screen_z_df["perturbation"].str.replace("+ctrl", "", regex=False),
            top_screen_z_df["cyto_minus_exhaust_zscore"],
            color=zscore_bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Z-Score (cyto_z − exhaust_z)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(Z-score, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    screen_zscore_top_bar_path = screen_plots_save_dir / "Screen_ctrl_top_hits_bar_cyto_vs_exhaust_zscore.png"
    screen_zscore_top_bar_path = route(screen_zscore_top_bar_path)
    fig.savefig(screen_zscore_top_bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved CD4 screen z-score top hits bar chart → {screen_zscore_top_bar_path}")

# Z-score bar charts (candidate genes)
if not screen_zscore_results_candidate_df.empty:
    handles2 = [mpatches.Patch(color="#228833", label="Cytotoxicity-enhancing"),
                mpatches.Patch(color="#cc3311", label="Exhaustion-inducing")]
    zscore_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                         for v in screen_zscore_results_candidate_df["cyto_minus_exhaust_zscore"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(screen_zscore_results_candidate_df["perturbation"].str.replace("+ctrl", "", regex=False),
            screen_zscore_results_candidate_df["cyto_minus_exhaust_zscore"],
            color=zscore_bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Z-Score (cyto_z − exhaust_z)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(Z-score, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    screen_zscore_bar_path = screen_plots_save_dir / "Screen_ctrl_bar_cyto_vs_exhaust_zscore_candidate.png"
    screen_zscore_bar_path = route(screen_zscore_bar_path)
    fig.savefig(screen_zscore_bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved CD4 screen z-score bar chart → {screen_zscore_bar_path}")

    top_screen_z_df = head_tail(screen_zscore_results_candidate_df)
    zscore_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                         for v in top_screen_z_df["cyto_minus_exhaust_zscore"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_screen_z_df["perturbation"].str.replace("+ctrl", "", regex=False),
            top_screen_z_df["cyto_minus_exhaust_zscore"],
            color=zscore_bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Z-Score (cyto_z − exhaust_z)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - CD4 screen Ctrl Cells\n(Z-score, cyto−exhaust net, pool_size={pool_screen})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    screen_zscore_top_bar_path = screen_plots_save_dir / "Screen_ctrl_top_hits_bar_cyto_vs_exhaust_zscore_candidate.png"
    screen_zscore_top_bar_path = route(screen_zscore_top_bar_path)
    fig.savefig(screen_zscore_top_bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved CD4 screen z-score top hits bar chart → {screen_zscore_top_bar_path}")


# =============================================================================
# CD4 screen CTRL - MEM/EFF vs EXHAUSTION plots (REEP5 / EMC7 / raw / z-score)
# =============================================================================
make_mem_eff_plots(
    results_df={
        "reep5":   screen_reep5_results_df,
        "emc7": screen_emc7_results_df,
        "raw":    screen_raw_results_df,
    },
    candidate_df={
        "reep5":   screen_reep5_results_candidate_df,
        "emc7": screen_emc7_results_candidate_df,
        "raw":    screen_raw_results_candidate_df,
    },
    zscore_df=screen_zscore_results_df,
    zscore_candidate_df=screen_zscore_results_candidate_df,
    plots_dir=screen_plots_save_dir,
    prefix="Screen_ctrl",
    cell_label="CD4 screen Ctrl Cells",
    pool_note=f"pool_size={pool_screen}",
)

make_all_net_plots(
    results_df={
        "reep5":   screen_reep5_results_df,
        "emc7": screen_emc7_results_df,
        "raw":    screen_raw_results_df,
    },
    candidate_df={
        "reep5":   screen_reep5_results_candidate_df,
        "emc7": screen_emc7_results_candidate_df,
        "raw":    screen_raw_results_candidate_df,
    },
    zscore_df=screen_zscore_results_df,
    zscore_candidate_df=screen_zscore_results_candidate_df,
    plots_dir=screen_plots_save_dir,
    prefix="Screen_ctrl",
    cell_label="CD4 screen Ctrl Cells",
    pool_note=f"pool_size={pool_screen}",
)


all_group_results = {}

for group_name, cell_types in CELL_TYPE_GROUPS.items():

    # Subset CD4_ctrl_aligned for this group
    if cell_types is not None:
        if CELL_TYPE_COL not in CD4_ctrl_aligned_full.obs.columns:
            logger.warning(f"  No '{CELL_TYPE_COL}' column, skipping group '{group_name}'")
            continue
        mask = CD4_ctrl_aligned_full.obs[CELL_TYPE_COL].isin(cell_types)
        CD4_ctrl_aligned = CD4_ctrl_aligned_full[mask].copy()
        if CD4_ctrl_aligned.n_obs == 0:
            logger.warning(f"  No cells matched for group '{group_name}' "
                           f"with types {cell_types}, skipping. "
                           f"Available types: {CD4_ctrl_aligned_full.obs[CELL_TYPE_COL].unique().tolist()}")
            continue
    else:
        CD4_ctrl_aligned = CD4_ctrl_aligned_full.copy()

    # Per-group raw observed control expression, over ALL cells of the group rather
    # than the fixed pool built below, see the rationale at the module-level
    # ctrl_mean_pert_space. Feeds the per-gene CSVs and the "raw" signature baseline.
    CD4_ctrl_df_subset = CD4_ctrl_aligned.to_df()
    CD4_ctrl_df_subset.columns = CD4_ctrl_aligned.var["gene_name"].tolist()
    ctrl_mean_pert_space = np.zeros(n_pert_genes, dtype=np.float32)
    for i, gene in enumerate(pert_gene_list):
        if gene in CD4_ctrl_df_subset.columns:
            ctrl_mean_pert_space[i] = CD4_ctrl_df_subset[gene].mean()
    logger.info(f"ctrl_mean_pert_space: shape={ctrl_mean_pert_space.shape}, "
                f"non-zero={np.count_nonzero(ctrl_mean_pert_space)}/{n_pert_genes}")
    
    # The CD4 screen ctrl mean does not depend on the LUAD group, so it is computed once
    # before this loop as screen_ctrl_mean_global (identical selection and column
    # mapping). Rebuilding it per group cost a full .to_df() over every CD4 screen ctrl
    # cell on each iteration for a bit-identical result.

    logger.info(f"\n{'='*60}")
    logger.info(f"GROUP: {group_name}  ({CD4_ctrl_aligned.n_obs} cells)")
    logger.info(f"{'='*60}")

    # Fixed control-cell pool for this group: shared by both baselines and every
    # perturbation below, so the deltas are paired.
    CD4_ctrl_pool = fixed_cell_sample(CD4_ctrl_aligned, POOL_SIZE, label=group_name)
    pool_luad = CD4_ctrl_pool.n_obs

    # Observed per-cell panel scores for the pool, the control side of Cohen's d / AUC.
    # Same cells the predictions are made on, so the comparison is paired by construction.
    # No leave-one-out here: it is applied per perturbation on BOTH sides inside the loop.
    cell_panel_cache.clear()          # the pool is redrawn per group
    baseline_cells.clear()
    pool_matrix = CD4_ctrl_pool.X
    pool_matrix = pool_matrix.toarray() if hasattr(pool_matrix, "toarray") else np.asarray(pool_matrix)
    pool_in_pert_space = np.zeros((pool_matrix.shape[0], n_pert_genes), dtype=np.float32)
    pool_col_index = {g: i for i, g in enumerate(CD4_ctrl_pool.var["gene_name"].tolist())}
    for gene_idx, gene_sym in enumerate(pert_gene_list):
        if gene_sym in pool_col_index:
            pool_in_pert_space[:, gene_idx] = pool_matrix[:, pool_col_index[gene_sym]]
    ctrl_cell_panels_full = pool_in_pert_space
    logger.info(f"Per-cell control panel source: {ctrl_cell_panels_full.shape[0]} cells "
                f"mapped into pert space for Cohen's d / AUC")

    # Detection rate of each PERTURBED gene in this group's control cells. Knocking out a gene
    # the cells do not express cannot do anything, yet those collect the most extreme scores: on
    # stim8hr_5e-6, 24% of the pool is expressed in <1% of cells and carries mean net z -0.308 vs
    # +0.091 (MWU p=0.0008). A column rather than a filter, so nothing is silently dropped.
    ctrl_matrix = CD4_ctrl_aligned.X
    ctrl_matrix = ctrl_matrix.toarray() if hasattr(ctrl_matrix, "toarray") else np.asarray(ctrl_matrix)
    ctrl_col_index = {g: i for i, g in enumerate(CD4_ctrl_aligned.var["gene_name"].tolist())}
    pert_gene_expr_frac = {g: float((ctrl_matrix[:, ctrl_col_index[g]] > 0).mean())
                           for g in ctrl_col_index}
    n_unexpressed = sum(1 for g in pert_gene_list if pert_gene_expr_frac.get(g, 0.0) < 0.01)
    logger.info(f"Perturbed-gene expression: {n_unexpressed}/{len(pert_gene_list)} genes "
                f"detected in <1% of this group's control cells")
    del ctrl_matrix

    # REEP5 baseline
    logger.info("Computing REEP5 ctrl baseline...")
    reep5_pred = predict_luad("REEP5+ctrl")
    if reep5_pred is not None:
        reep5_ctrl_cyto     = float(np.mean(reep5_pred[cyto_idx]))
        reep5_ctrl_mem_eff  = float(np.mean(reep5_pred[mem_eff_idx]))
        reep5_ctrl_exhaust  = float(np.mean(reep5_pred[exhaust_idx]))
        logger.info(f"Ctrl baseline (REEP5), cyto: {reep5_ctrl_cyto:.4f}, "
                    f"mem/eff: {reep5_ctrl_mem_eff:.4f}, exhaust: {reep5_ctrl_exhaust:.4f}")
    else:
        logger.warning("REEP5 baseline failed, falling back to raw CD4 expression mean")
        reep5_ctrl_cyto     = float(np.mean(ctrl_mean_pert_space[cyto_idx]))     if cyto_idx     else np.nan
        reep5_ctrl_mem_eff  = float(np.mean(ctrl_mean_pert_space[mem_eff_idx]))  if mem_eff_idx  else np.nan
        reep5_ctrl_exhaust  = float(np.mean(ctrl_mean_pert_space[exhaust_idx]))  if exhaust_idx  else np.nan
        logger.info(f"Ctrl baseline (REEP5 fallback), cyto: {reep5_ctrl_cyto:.4f}, "
                    f"mem/eff: {reep5_ctrl_mem_eff:.4f}, exhaust: {reep5_ctrl_exhaust:.4f}")
    # Baseline as a vector, so leave-one-out drops the perturbed gene from both sides.
    reep5_ctrl_vec = reep5_pred if reep5_pred is not None else ctrl_mean_pert_space

    # EMC7 baseline
    logger.info("Computing EMC7 ctrl baseline...")
    emc7_pred = predict_luad("EMC7+ctrl")
    if emc7_pred is not None:
        emc7_ctrl_cyto     = float(np.mean(emc7_pred[cyto_idx]))
        emc7_ctrl_mem_eff  = float(np.mean(emc7_pred[mem_eff_idx]))
        emc7_ctrl_exhaust  = float(np.mean(emc7_pred[exhaust_idx]))
        logger.info(f"Ctrl baseline (EMC7), cyto: {emc7_ctrl_cyto:.4f}, "
                    f"mem/eff: {emc7_ctrl_mem_eff:.4f}, exhaust: {emc7_ctrl_exhaust:.4f}")
    else:
        logger.warning("EMC7 baseline failed, falling back to raw CD4 expression mean")
        emc7_ctrl_cyto     = float(np.mean(ctrl_mean_pert_space[cyto_idx]))     if cyto_idx     else np.nan
        emc7_ctrl_mem_eff  = float(np.mean(ctrl_mean_pert_space[mem_eff_idx]))  if mem_eff_idx  else np.nan
        emc7_ctrl_exhaust  = float(np.mean(ctrl_mean_pert_space[exhaust_idx]))  if exhaust_idx  else np.nan
        logger.info(f"Ctrl baseline (EMC7 fallback), cyto: {emc7_ctrl_cyto:.4f}, "
                    f"mem/eff: {emc7_ctrl_mem_eff:.4f}, exhaust: {emc7_ctrl_exhaust:.4f}")
    emc7_ctrl_vec = emc7_pred if emc7_pred is not None else ctrl_mean_pert_space

    ctrl_cyto     = float(np.mean(ctrl_mean_pert_space[cyto_idx]))     if cyto_idx     else np.nan
    ctrl_mem_eff  = float(np.mean(ctrl_mean_pert_space[mem_eff_idx]))  if mem_eff_idx  else np.nan
    ctrl_exhaust  = float(np.mean(ctrl_mean_pert_space[exhaust_idx]))  if exhaust_idx  else np.nan
    ctrl_treg     = float(np.mean(ctrl_mean_pert_space[treg_idx]))     if treg_idx     else np.nan
    ctrl_naive_cm = float(np.mean(ctrl_mean_pert_space[naive_cm_idx])) if naive_cm_idx else np.nan
    logger.info(f"Ctrl baseline (raw mean), cyto: {ctrl_cyto:.4f}, "
                f"mem/eff: {ctrl_mem_eff:.4f}, exhaust: {ctrl_exhaust:.4f}")

    def score_ctrl_baseline(ctrl_vec, label):
        cyto_vals, mem_eff_vals, exhaust_vals = [], [], []
        for gene in cytotoxicity_signature:
            if gene in gene2idx:
                cyto_vals.append(ctrl_vec[gene2idx[gene]])
        for gene in mem_eff_signature:
            if gene in gene2idx:
                mem_eff_vals.append(ctrl_vec[gene2idx[gene]])
        for gene in exhaustion_signature:
            if gene in gene2idx:
                exhaust_vals.append(ctrl_vec[gene2idx[gene]])
        cyto = np.mean(cyto_vals) if cyto_vals else np.nan
        mem_eff = np.mean(mem_eff_vals) if mem_eff_vals else np.nan
        exhaust = np.mean(exhaust_vals) if exhaust_vals else np.nan
        logger.info(f"=== {label} baseline ===")
        logger.info(f"  cyto_score     : {cyto:.4f}")
        logger.info(f"  mem_eff_score  : {mem_eff:.4f}")
        logger.info(f"  exhaust_score  : {exhaust:.4f}")
        for gene in SCORE_SIG_GENES:
            if gene in gene2idx:
                logger.info(f"    {gene:10s} [{gene_type(gene):10s}]: {ctrl_vec[gene2idx[gene]]:.4f}")
    # Log this group's own raw baseline. Previously this logged the CD4 screen ctrl
    # vector, which is group-independent and already reported once before the loop,
    # so the group's per-gene baseline was never recorded anywhere.
    score_ctrl_baseline(ctrl_mean_pert_space, f"{group_name} CD4 LUAD ctrl (raw)")

    # Scoring loop
    logger.info(f"Scoring {len(all_to_score)} perturbations...")
    reep5_rows   = []
    emc7_rows = []
    raw_rows    = []
    effect_rows = []
    # Per-cell panel scores kept for the whole group and written to disk. ~300 cells x
    # ~544 perturbations x 5 panels is a few MB, and it is the one thing a predict run
    # produces that cannot be recovered afterwards: every later per-cell statistic (a
    # different effect size, dispersion, bootstrap CIs) would otherwise cost another
    # 14 h/run to regenerate.
    cell_panel_store = {}
    # Per-cell predictions in the reduced transport space, LUAD side. The panel-mean store
    # above collapses the gene axis, so a panel can never be revised without re-predicting;
    # this keeps the genes so any panel can be rescored from disk, and so a paired per-cell
    # effect size is computable after the fact.
    luad_transport_store = {}
    pred_cache  = {}
    for i, pert_key in enumerate(all_to_score):
        logger.info(f"  [{i+1}/{len(all_to_score)}] {pert_key}")
        pred_vec = predict_luad(pert_key)
        if pred_vec is None:
            logger.warning(f"  Skipped {pert_key}")
            continue
        pred_cache[pert_key] = pred_vec
        # Gene being knocked out, for leave-one-out signature scoring.
        ko_gene = pert_key.split("+")[0]
        reep5_scores   = score_prediction(pred_vec, reep5_ctrl_vec, ko_gene)
        emc7_scores = score_prediction(pred_vec, emc7_ctrl_vec, ko_gene)
        raw_scores    = score_prediction(pred_vec, ctrl_mean_pert_space, ko_gene)
        reep5_rows.append(  {"perturbation": pert_key, "split": get_split(pert_key), **reep5_scores})
        emc7_rows.append({"perturbation": pert_key, "split": get_split(pert_key), **emc7_scores})
        raw_rows.append(   {"perturbation": pert_key, "split": get_split(pert_key), **raw_scores})

        # Cohen's d / AUC, from the per-cell distributions rather than the pool means.
        # Both sides get the same leave-one-out, so the knocked-out gene is absent from
        # the panel in the perturbed cells AND the control cells.
        pc = cell_panel_cache.pop(pert_key, None)
        if pc is not None:
            cell_panel_store[pert_key] = pc.astype(np.float32)
            baseline_pool = baseline_cells.get("REEP5+ctrl", baseline_cells.get("EMC7+ctrl"))
            cc = (cell_panel_scores(baseline_pool, ko_gene) if baseline_pool is not None
                  else cell_panel_scores(ctrl_cell_panels_full, ko_gene))
            pert_raw_cells = cell_raw_cache.pop(pert_key, None)
            if pert_raw_cells is not None:
                luad_transport_store[pert_key] = transport_slice(pert_raw_cells)
            genewise_cols = (genewise_effect_sizes(pert_raw_cells, baseline_pool if baseline_pool is not None else ctrl_cell_panels_full,
                                         ko_gene)
                   if pert_raw_cells is not None else {})
            effect_rows.append({"perturbation": pert_key, "split": get_split(pert_key),
                                "n_pert_cells": int(pc.shape[0]),
                                "n_ctrl_cells": int(cc.shape[0]),
                                "ctrl_baseline": ("REEP5" if "REEP5+ctrl" in baseline_cells
                                                  else ("EMC7" if "EMC7+ctrl" in baseline_cells
                                                        else "observed")),
                                **effect_size_scores(pc, cc), **genewise_cols})

    reep5_results_df        = pd.DataFrame(reep5_rows).sort_values("cyto_minus_exhaust_delta", ascending=False)
    emc7_results_df = pd.DataFrame(emc7_rows).sort_values("cyto_minus_exhaust_delta", ascending=False)
    raw_results_df    = pd.DataFrame(raw_rows).sort_values("cyto_minus_exhaust_delta", ascending=False)

    # candidates_only(), not split == "candidate": reference regulators that are also screen
    # perturbations carry their real split (PDCD1/LAG3/HAVCR2/BATF are test, ICOS/ZAP70 train),
    # and a split filter drops them from the candidate plots while the CSVs keep them.
    reep5_candidate_results_df = candidates_only(reep5_results_df).sort_values("cyto_minus_exhaust_delta", ascending=False)
    emc7_candidate_results_df = candidates_only(emc7_results_df).sort_values("cyto_minus_exhaust_delta", ascending=False)
    raw_candidate_results_df = candidates_only(raw_results_df).sort_values("cyto_minus_exhaust_delta", ascending=False)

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
        for zscore_key in luad_keys:
            z  = (pred_cache[zscore_key] - luad_mean_pred) / (luad_std_pred + 1e-9)
            # Leave-one-out here too. The z-score is the primary ranking, so the same
            # self-knockout artefact that inflated the delta scores applies: a gene inside
            # its own signature is driven toward zero and drags that signature's mean down.
            drop_idx  = gene2idx.get(zscore_key.split("+")[0])
            ci, mi, ei = (loo_indices(cyto_idx, drop_idx), loo_indices(mem_eff_idx, drop_idx),
                             loo_indices(exhaust_idx, drop_idx))
            ti, ni = loo_indices(treg_idx, drop_idx), loo_indices(naive_cm_idx, drop_idx)
            cz = float(np.mean(z[ci])) if ci else np.nan
            mz = float(np.mean(z[mi])) if mi else np.nan
            ez = float(np.mean(z[ei])) if ei else np.nan
            tz = float(np.mean(z[ti])) if ti else np.nan
            nz = float(np.mean(z[ni])) if ni else np.nan
            zr = (pred_cache[zscore_key] - luad_med_pred) / (luad_mad_pred + 1e-9)
            czr = float(np.mean(zr[ci])) if ci else np.nan
            mzr = float(np.mean(zr[mi])) if mi else np.nan
            ezr = float(np.mean(zr[ei])) if ei else np.nan
            tzr = float(np.mean(zr[ti])) if ti else np.nan
            nzr = float(np.mean(zr[ni])) if ni else np.nan
            zscore_robust_rows.append({
                "perturbation":                  zscore_key,
                "split":                         get_split(zscore_key),
                "cyto_zscore":                    round(czr,       6),
                "mem_eff_zscore":                 round(mzr,       6),
                "exhaust_zscore":                 round(ezr,       6),
                "treg_zscore":                    round(tzr,       6),
                "naive_cm_zscore":                round(nzr,       6),
                "cyto_minus_exhaust_zscore":      round(czr - ezr, 6),
                "mem_eff_minus_exhaust_zscore":   round(mzr - ezr, 6),
                "naive_cm_minus_exhaust_zscore":  round(nzr - ezr, 6),
                "mem_eff_minus_treg_zscore":      round(mzr - tzr, 6),
                "naive_cm_minus_treg_zscore":     round(nzr - tzr, 6),
            })
            zscore_rows.append({
                "perturbation":                  zscore_key,
                "split":                         get_split(zscore_key),
                "cyto_zscore":                    round(cz,       6),
                "mem_eff_zscore":                 round(mz,       6),
                "exhaust_zscore":                 round(ez,       6),
                "treg_zscore":                    round(tz,       6),
                "naive_cm_zscore":                round(nz,       6),
                "cyto_minus_exhaust_zscore":      round(cz - ez, 6),
                "mem_eff_minus_exhaust_zscore":   round(mz - ez, 6),
                "naive_cm_minus_exhaust_zscore":  round(nz - ez, 6),
                "mem_eff_minus_treg_zscore":      round(mz - tz, 6),
                "naive_cm_minus_treg_zscore":     round(nz - tz, 6),
            })
        zscore_results_df = pd.DataFrame(zscore_rows).sort_values(
            "cyto_minus_exhaust_zscore", ascending=False)
        zscore_candidate_results_df = candidates_only(zscore_results_df).sort_values(
            "cyto_minus_exhaust_zscore", ascending=False)
        zscore_robust_results_df = pd.DataFrame(zscore_robust_rows).sort_values(
            "cyto_minus_exhaust_zscore", ascending=False)
        for score_frame in (zscore_results_df, zscore_candidate_results_df, zscore_robust_results_df):
            if not score_frame.empty:
                score_frame.insert(2, "pert_gene_expr_frac", [
                    pert_gene_expr_frac.get(p.split("+")[0], np.nan)
                    for p in score_frame.perturbation])
    else:
        zscore_robust_results_df = pd.DataFrame()
        zscore_results_df = pd.DataFrame()
        zscore_candidate_results_df = pd.DataFrame()
        logger.warning(f"Too few predictions for z-score normalization in group '{group_name}'")

    all_group_results[group_name] = {
        "reep5": reep5_results_df, "emc7": emc7_results_df,
        "raw": raw_results_df, "zscore": zscore_results_df,
    }

    write_baseline_tables(
        {"reep5": reep5_results_df, "emc7": emc7_results_df, "raw": raw_results_df},
        signature_pert_results_save_dir, f"LUAD_signature_scores_{group_name}",
        "mem_eff_minus_exhaust_delta")

    # Cohen's d / AUC table. Ranked on the same primary axis as the z-score readout so the
    # two are directly comparable; unlike the z-score it needs no cross-perturbation
    # reference, so extreme perturbations cannot shift everyone else's score.
    if cell_panel_store:
        cached_pert_names = list(cell_panel_store)
        np.savez_compressed(
            signature_pert_results_save_dir / f"per_cell_panel_scores_{group_name}.npz",
            perturbations=np.array(cached_pert_names),
            panels=np.array(["cyto", "mem_eff", "exhaust", "treg", "naive_cm"]),
            scores=np.stack([cell_panel_store[k] for k in cached_pert_names]),
            ctrl_observed=cell_panel_scores(ctrl_cell_panels_full, None),
            ctrl_reep5=(cell_panel_scores(baseline_cells["REEP5+ctrl"], None)
                        if "REEP5+ctrl" in baseline_cells else np.zeros((0, 0), np.float32)),
            ctrl_emc7=(cell_panel_scores(baseline_cells["EMC7+ctrl"], None)
                       if "EMC7+ctrl" in baseline_cells else np.zeros((0, 0), np.float32)))
        logger.info(f"Saved per-cell panel scores for {len(cached_pert_names)} perturbations -> "
                    f"per_cell_panel_scores_{group_name}.npz")

    if luad_transport_store:
        transport_names = list(luad_transport_store)
        empty = np.zeros((0, 0), np.float32)
        tp = signature_pert_results_save_dir / f"per_cell_transport_genes_{group_name}.npz"
        np.savez_compressed(
            tp,
            perturbations=np.array(transport_names),
            genes=np.array(TRANSPORT_GENES),
            cells=np.stack([luad_transport_store[k] for k in transport_names]),
            ctrl_observed=transport_slice(ctrl_cell_panels_full),
            ctrl_reep5=(transport_slice(baseline_cells["REEP5+ctrl"])
                        if "REEP5+ctrl" in baseline_cells else empty),
            ctrl_emc7=(transport_slice(baseline_cells["EMC7+ctrl"])
                       if "EMC7+ctrl" in baseline_cells else empty),
            pool_cell_ids=np.array(CD4_ctrl_pool.obs_names.tolist()))
        logger.info(f"Saved per-cell transport store for {len(transport_names)} perturbations x "
                    f"{ctrl_cell_panels_full.shape[0]} cells x {len(TRANSPORT_GENES)} genes "
                    f"({tp.stat().st_size / 1e6:.1f} MB) -> {tp.name}")

    if effect_rows:
        effect_sort_col = ("dg_mem_eff_minus_exhaust"
                 if "dg_mem_eff_minus_exhaust" in pd.DataFrame(effect_rows).columns
                 else "d_mem_eff_minus_exhaust")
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
        for d_col in [c for c in effect_df.columns if c.startswith(("d_", "dg_", "dgp_"))]:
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
        d = effect_df["d_mem_eff_minus_exhaust"]
        a = effect_df["auc_mem_eff_minus_exhaust"]
        logger.info(f"  d(mem_eff-exhaust):   median {d.median():+.3f}, "
                    f"range {d.min():+.3f}..{d.max():+.3f}, "
                    f"|d|>0.2 for {int((d.abs() > 0.2).sum())}/{len(d)} perturbations")
        logger.info(f"  AUC(mem_eff-exhaust): median {a.median():.3f}, "
                    f"range {a.min():.3f}..{a.max():.3f}, "
                    f"|AUC-0.5|>0.05 for {int(((a - 0.5).abs() > 0.05).sum())}/{len(a)}")
        logger.info("  NOTE: this AUC is per perturbation -- P(a perturbed cell scores "
                    "above a control cell). The RANKING AUC (does the model put known "
                    "favourable genes above unfavourable ones) needs EXPECTED_DIRECTION "
                    "and is computed afterwards by analysis/candidate_spearman_by_run.py.")
        for net_axis_col in ("d_cyto_minus_exhaust", "d_naive_cm_minus_exhaust", "d_mem_eff_minus_treg"):
            logger.info(f"  {net_axis_col}: median {effect_df[net_axis_col].median():+.3f}")

    if not zscore_results_df.empty:
        csv_path = signature_pert_results_save_dir / f"LUAD_signature_scores_{group_name}_zscore.csv"
        zscore_results_df.sort_values("mem_eff_minus_exhaust_zscore", ascending=False).to_csv(csv_path, index=False)
        logger.info(f"Saved z-score scores → {csv_path}")
        if not zscore_robust_results_df.empty:
            p_rob = signature_pert_results_save_dir / f"LUAD_signature_scores_{group_name}_zscore_robust.csv"
            zscore_robust_results_df.to_csv(p_rob, index=False)
            logger.info(f"Saved robust (median/MAD) z-score scores -> {p_rob}")
            robust_candidates = candidates_only(zscore_robust_results_df)
            if robust_candidates is not None and not robust_candidates.empty:
                robust_candidates.sort_values("mem_eff_minus_exhaust_zscore", ascending=False).to_csv(
                    signature_pert_results_save_dir /
                    f"LUAD_signature_scores_{group_name}_zscore_robust_candidate.csv", index=False)
            net_zscores = zscore_results_df["mem_eff_minus_exhaust_zscore"]
            net_zscores_robust = zscore_robust_results_df["mem_eff_minus_exhaust_zscore"]
            logger.info(f"  z-score offset check: %negative mean/SD {100*(net_zscores<0).mean():.0f}% "
                        f"vs robust {100*(net_zscores_robust<0).mean():.0f}%; median net "
                        f"{net_zscores.median():+.3f} vs {net_zscores_robust.median():+.3f}")
        zscore_candidate_df = candidates_only(zscore_results_df)
        if zscore_candidate_df is not None:
            csv_path = signature_pert_results_save_dir / f"LUAD_signature_scores_{group_name}_zscore_candidate.csv"
            zscore_candidate_df.to_csv(csv_path, index=False)
            logger.info(f"Saved z-score candidate scores → {csv_path}")

    # =========================================================================
    # 8. LOG TOP HITS
    # =========================================================================
    logger.info(f"\n=== TOP 10 MEM/EFF−EXHAUST NET (mem/eff-favoring) [{group_name}] (REEP5 corrected) ===")
    for _, r in reep5_results_df.sort_values("mem_eff_minus_exhaust_delta", ascending=False).head(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"Δcyto={r['delta_cyto']:+.4f}  Δmem_eff={r['delta_mem_eff']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                    f"net_cyto={r['cyto_minus_exhaust_delta']:+.4f}  net_mem_eff={r['mem_eff_minus_exhaust_delta']:+.4f}")

    logger.info(f"\n=== TOP 10 MEM/EFF−EXHAUST NET (exhaust-favoring) [{group_name}] (REEP5 corrected) ===")
    for _, r in reep5_results_df.sort_values("mem_eff_minus_exhaust_delta", ascending=False).tail(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"Δcyto={r['delta_cyto']:+.4f}  Δmem_eff={r['delta_mem_eff']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                    f"net_cyto={r['cyto_minus_exhaust_delta']:+.4f}  net_mem_eff={r['mem_eff_minus_exhaust_delta']:+.4f}")

    logger.info(f"\n=== TOP 10 MEM/EFF−EXHAUST NET (mem/eff-favoring) [{group_name}] (EMC7 corrected) ===")
    for _, r in emc7_results_df.sort_values("mem_eff_minus_exhaust_delta", ascending=False).head(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"Δcyto={r['delta_cyto']:+.4f}  Δmem_eff={r['delta_mem_eff']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                    f"net_cyto={r['cyto_minus_exhaust_delta']:+.4f}  net_mem_eff={r['mem_eff_minus_exhaust_delta']:+.4f}")

    logger.info(f"\n=== TOP 10 MEM/EFF−EXHAUST NET (exhaust-favoring) [{group_name}] (EMC7 corrected) ===")
    for _, r in emc7_results_df.sort_values("mem_eff_minus_exhaust_delta", ascending=False).tail(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"Δcyto={r['delta_cyto']:+.4f}  Δmem_eff={r['delta_mem_eff']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                    f"net_cyto={r['cyto_minus_exhaust_delta']:+.4f}  net_mem_eff={r['mem_eff_minus_exhaust_delta']:+.4f}")

    logger.info(f"\n=== TOP 10 MEM/EFF−EXHAUST NET (mem/eff-favoring) [{group_name}] (RAW) ===")
    for _, r in raw_results_df.sort_values("mem_eff_minus_exhaust_delta", ascending=False).head(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"Δcyto={r['delta_cyto']:+.4f}  Δmem_eff={r['delta_mem_eff']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                    f"net_cyto={r['cyto_minus_exhaust_delta']:+.4f}  net_mem_eff={r['mem_eff_minus_exhaust_delta']:+.4f}")

    logger.info(f"\n=== TOP 10 MEM/EFF−EXHAUST NET (exhaust-favoring) [{group_name}] (RAW) ===")
    for _, r in raw_results_df.sort_values("mem_eff_minus_exhaust_delta", ascending=False).tail(10).iterrows():
        logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                    f"Δcyto={r['delta_cyto']:+.4f}  Δmem_eff={r['delta_mem_eff']:+.4f}  Δexhaust={r['delta_exhaust']:+.4f}  "
                    f"net_cyto={r['cyto_minus_exhaust_delta']:+.4f}  net_mem_eff={r['mem_eff_minus_exhaust_delta']:+.4f}")
    dscore_results_df = effect_df if effect_rows else pd.DataFrame()
    dscore_candidate_results_df = (candidates_only(effect_df) if effect_rows
                                   else pd.DataFrame())
    if effect_rows and "dg_mem_eff_minus_exhaust" in effect_df.columns:
        # Same layout as the Z-SCORE block below, one standardiser down: each gene's shift
        # divided by its spread ACROSS CELLS, averaged within the panel, panels subtracted.
        panel_d_col = effect_df.sort_values("dg_mem_eff_minus_exhaust", ascending=False)
        logger.info(f"\n=== TOP 10 MEM/EFF−EXHAUST NET (mem/eff-favoring) [{group_name}] (COHEN'S D) ===")
        for _, r in panel_d_col.head(10).iterrows():
            logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                        f"cyto_d={r['dg_cyto']:+.4f}  mem_eff_d={r['dg_mem_eff']:+.4f}  exhaust_d={r['dg_exhaust']:+.4f}  "
                        f"net_cyto_d={r['dg_cyto_minus_exhaust']:+.4f}  net_mem_eff_d={r['dg_mem_eff_minus_exhaust']:+.4f}")
        logger.info(f"\n=== TOP 10 MEM/EFF−EXHAUST NET (exhaust-favoring) [{group_name}] (COHEN'S D) ===")
        for _, r in panel_d_col.tail(10).iterrows():
            logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                        f"cyto_d={r['dg_cyto']:+.4f}  mem_eff_d={r['dg_mem_eff']:+.4f}  exhaust_d={r['dg_exhaust']:+.4f}  "
                        f"net_cyto_d={r['dg_cyto_minus_exhaust']:+.4f}  net_mem_eff_d={r['dg_mem_eff_minus_exhaust']:+.4f}")

    if not zscore_results_df.empty:
        logger.info(f"\n=== TOP 10 MEM/EFF−EXHAUST NET (mem/eff-favoring) [{group_name}] (Z-SCORE) ===")
        for _, r in zscore_results_df.sort_values("mem_eff_minus_exhaust_zscore", ascending=False).head(10).iterrows():
            logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                        f"cyto_z={r['cyto_zscore']:+.4f}  mem_eff_z={r['mem_eff_zscore']:+.4f}  exhaust_z={r['exhaust_zscore']:+.4f}  "
                        f"net_cyto_z={r['cyto_minus_exhaust_zscore']:+.4f}  net_mem_eff_z={r['mem_eff_minus_exhaust_zscore']:+.4f}")
        logger.info(f"\n=== TOP 10 MEM/EFF−EXHAUST NET (exhaust-favoring) [{group_name}] (Z-SCORE) ===")
        for _, r in zscore_results_df.sort_values("mem_eff_minus_exhaust_zscore", ascending=False).tail(10).iterrows():
            logger.info(f"  {r['perturbation']:20s} [{r['split']:8s}]  "
                        f"cyto_z={r['cyto_zscore']:+.4f}  mem_eff_z={r['mem_eff_zscore']:+.4f}  exhaust_z={r['exhaust_zscore']:+.4f}  "
                        f"net_cyto_z={r['cyto_minus_exhaust_zscore']:+.4f}  net_mem_eff_z={r['mem_eff_minus_exhaust_zscore']:+.4f}")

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
        for gene in SCORE_SIG_GENES:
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
    # 10. SCATTER PLOT
    # =========================================================================

    # REEP5 scatter plot
    fig, ax = plt.subplots(figsize=(11, 8))
    for split, style in split_style.items():
        sub = reep5_results_df[reep5_results_df["split"] == split]
        ax.scatter(sub["delta_exhaust"], sub["delta_cyto"],
                   c=style["color"], s=style["s"], marker=style["marker"],
                   alpha=0.75, label=split.capitalize(),
                   edgecolors="white", linewidths=0.4, zorder=3)

    for _, r in reep5_results_df.iterrows():
        gene = r["perturbation"].replace("+ctrl", "")
        ax.annotate(gene, (r["delta_exhaust"], r["delta_cyto"]),
                    fontsize=7.5, ha="left", va="bottom",
                    xytext=(3, 3), textcoords="offset points")

    ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
    ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xlabel("Δ Exhaustion Score (vs. REEP5 baseline)", fontsize=12)
    ax.set_ylabel("Δ Cytotoxicity Score (vs. REEP5 baseline)", fontsize=12)
    ax.set_title(f"Predicted Perturbation Effects - {group_name} CD4 T Cells\n"
                 f"(REEP5 ctrl baseline, pool_size={pool_luad})", fontsize=13)
    for txt, xy, ha, va, col in [
        ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
        ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
        ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
        ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
    ]:
        ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va,
                fontsize=8, color=col)
    handles = [mpatches.Patch(color=v["color"], label=k.capitalize())
               for k, v in split_style.items()]
    ax.legend(handles=handles, title="Split", loc="center left",
              bbox_to_anchor=(1.01, 0.5), fontsize=9)
    plt.tight_layout()
    scatter_path = plots_save_dir / f"LUAD_{group_name}_cyto_vs_exhaust_scatter_reep5.png"
    scatter_path = route(scatter_path)
    fig.savefig(scatter_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved REEP5 scatter → {scatter_path}")

    # REEP5 scatter plot (candidate genes)
    fig, ax = plt.subplots(figsize=(11, 8))
    for split, style in split_style.items():
        sub = reep5_candidate_results_df[reep5_candidate_results_df["split"] == split]
        ax.scatter(sub["delta_exhaust"], sub["delta_cyto"],
                   c=style["color"], s=style["s"], marker=style["marker"],
                   alpha=0.75, label=split.capitalize(),
                   edgecolors="white", linewidths=0.4, zorder=3)

    for _, r in reep5_candidate_results_df.iterrows():
        gene = r["perturbation"].replace("+ctrl", "")
        ax.annotate(gene, (r["delta_exhaust"], r["delta_cyto"]),
                    fontsize=7.5, ha="left", va="bottom",
                    xytext=(3, 3), textcoords="offset points")

    ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
    ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xlabel("Δ Exhaustion Score (vs. REEP5 baseline)", fontsize=12)
    ax.set_ylabel("Δ Cytotoxicity Score (vs. REEP5 baseline)", fontsize=12)
    ax.set_title(f"Predicted Perturbation Effects - {group_name} CD4 T Cells\n"
                 f"(REEP5 ctrl baseline, pool_size={pool_luad})", fontsize=13)
    for txt, xy, ha, va, col in [
        ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
        ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
        ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
        ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
    ]:
        ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va,
                fontsize=8, color=col)
    handles = [mpatches.Patch(color=v["color"], label=k.capitalize())
               for k, v in split_style.items()]
    ax.legend(handles=handles, title="Split", loc="center left",
              bbox_to_anchor=(1.01, 0.5), fontsize=9)
    plt.tight_layout()
    scatter_path = plots_save_dir / f"LUAD_{group_name}_cyto_vs_exhaust_scatter_reep5_candidate.png"
    scatter_path = route(scatter_path)
    fig.savefig(scatter_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved REEP5 scatter → {scatter_path}")

    # EMC7 scatter plot
    fig, ax = plt.subplots(figsize=(11, 8))
    for split, style in split_style.items():
        sub = emc7_results_df[emc7_results_df["split"] == split]
        ax.scatter(sub["delta_exhaust"], sub["delta_cyto"],
                   c=style["color"], s=style["s"], marker=style["marker"],
                   alpha=0.75, label=split.capitalize(),
                   edgecolors="white", linewidths=0.4, zorder=3)
    for _, r in emc7_results_df.iterrows():
        gene = r["perturbation"].replace("+ctrl", "")
        ax.annotate(gene, (r["delta_exhaust"], r["delta_cyto"]),
                    fontsize=7.5, ha="left", va="bottom",
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
    ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xlabel("Δ Exhaustion Score (vs. EMC7 baseline)", fontsize=12)
    ax.set_ylabel("Δ Cytotoxicity Score (vs. EMC7 baseline)", fontsize=12)
    ax.set_title(f"Predicted Perturbation Effects - {group_name} CD4 T Cells\n"
                 f"(EMC7 ctrl baseline, pool_size={pool_luad})", fontsize=13)
    for txt, xy, ha, va, col in [
        ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
        ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
        ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
        ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
    ]:
        ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va,
                fontsize=8, color=col)
    handles = [mpatches.Patch(color=v["color"], label=k.capitalize())
               for k, v in split_style.items()]
    ax.legend(handles=handles, title="Split", loc="center left",
              bbox_to_anchor=(1.01, 0.5), fontsize=9)
    plt.tight_layout()
    emc7_scatter_path = plots_save_dir / f"LUAD_{group_name}_cyto_vs_exhaust_scatter_emc7.png"
    emc7_scatter_path = route(emc7_scatter_path)
    fig.savefig(emc7_scatter_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved EMC7 scatter → {emc7_scatter_path}")

    # EMC7 scatter plot (candidate genes)
    fig, ax = plt.subplots(figsize=(11, 8))
    for split, style in split_style.items():
        sub = emc7_candidate_results_df[emc7_candidate_results_df["split"] == split]
        ax.scatter(sub["delta_exhaust"], sub["delta_cyto"],
                   c=style["color"], s=style["s"], marker=style["marker"],
                   alpha=0.75, label=split.capitalize(),
                   edgecolors="white", linewidths=0.4, zorder=3)
    for _, r in emc7_candidate_results_df.iterrows():
        gene = r["perturbation"].replace("+ctrl", "")
        ax.annotate(gene, (r["delta_exhaust"], r["delta_cyto"]),
                    fontsize=7.5, ha="left", va="bottom",
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
    ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xlabel("Δ Exhaustion Score (vs. EMC7 baseline)", fontsize=12)
    ax.set_ylabel("Δ Cytotoxicity Score (vs. EMC7 baseline)", fontsize=12)
    ax.set_title(f"Predicted Perturbation Effects - {group_name} CD4 T Cells\n"
                 f"(EMC7 ctrl baseline, pool_size={pool_luad})", fontsize=13)
    for txt, xy, ha, va, col in [
        ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
        ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
        ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
        ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
    ]:
        ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va,
                fontsize=8, color=col)
    handles = [mpatches.Patch(color=v["color"], label=k.capitalize())
               for k, v in split_style.items()]
    ax.legend(handles=handles, title="Split", loc="center left",
              bbox_to_anchor=(1.01, 0.5), fontsize=9)
    plt.tight_layout()
    emc7_scatter_path = plots_save_dir / f"LUAD_{group_name}_cyto_vs_exhaust_scatter_emc7_candidate.png"
    emc7_scatter_path = route(emc7_scatter_path)
    fig.savefig(emc7_scatter_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved EMC7 scatter → {emc7_scatter_path}")

    # Raw scatter plot (vs. raw ctrl mean baseline)
    fig, ax = plt.subplots(figsize=(11, 8))
    for split, style in split_style.items():
        sub = raw_results_df[raw_results_df["split"] == split]
        ax.scatter(sub["delta_exhaust"], sub["delta_cyto"],
                   c=style["color"], s=style["s"], marker=style["marker"],
                   alpha=0.75, label=split.capitalize(),
                   edgecolors="white", linewidths=0.4, zorder=3)
    for _, r in raw_results_df.iterrows():
        gene = r["perturbation"].replace("+ctrl", "")
        ax.annotate(gene, (r["delta_exhaust"], r["delta_cyto"]),
                    fontsize=7.5, ha="left", va="bottom",
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
    ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xlabel("Δ Exhaustion Score (vs. raw ctrl mean)", fontsize=12)
    ax.set_ylabel("Δ Cytotoxicity Score (vs. raw ctrl mean)", fontsize=12)
    ax.set_title(f"Predicted Perturbation Effects - {group_name} CD4 T Cells\n"
                 f"(raw ctrl mean baseline, pool_size={pool_luad})", fontsize=13)
    for txt, xy, ha, va, col in [
        ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
        ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
        ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
        ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
    ]:
        ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va,
                fontsize=8, color=col)
    handles = [mpatches.Patch(color=v["color"], label=k.capitalize())
               for k, v in split_style.items()]
    ax.legend(handles=handles, title="Split", loc="center left",
              bbox_to_anchor=(1.01, 0.5), fontsize=9)
    plt.tight_layout()
    raw_scatter_path = plots_save_dir / f"LUAD_{group_name}_cyto_vs_exhaust_scatter_raw.png"
    raw_scatter_path = route(raw_scatter_path)
    fig.savefig(raw_scatter_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved raw scatter → {raw_scatter_path}")

    # Raw scatter plot (candidate genes)
    fig, ax = plt.subplots(figsize=(11, 8))
    for split, style in split_style.items():
        sub = raw_candidate_results_df[raw_candidate_results_df["split"] == split]
        ax.scatter(sub["delta_exhaust"], sub["delta_cyto"],
                   c=style["color"], s=style["s"], marker=style["marker"],
                   alpha=0.75, label=split.capitalize(),
                   edgecolors="white", linewidths=0.4, zorder=3)
    for _, r in raw_candidate_results_df.iterrows():
        gene = r["perturbation"].replace("+ctrl", "")
        ax.annotate(gene, (r["delta_exhaust"], r["delta_cyto"]),
                    fontsize=7.5, ha="left", va="bottom",
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
    ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xlabel("Δ Exhaustion Score (vs. raw ctrl mean)", fontsize=12)
    ax.set_ylabel("Δ Cytotoxicity Score (vs. raw ctrl mean)", fontsize=12)
    ax.set_title(f"Predicted Perturbation Effects - {group_name} CD4 T Cells\n"
                 f"(raw ctrl mean baseline, pool_size={pool_luad})", fontsize=13)
    for txt, xy, ha, va, col in [
        ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
        ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
        ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
        ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
    ]:
        ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va,
                fontsize=8, color=col)
    handles = [mpatches.Patch(color=v["color"], label=k.capitalize())
               for k, v in split_style.items()]
    ax.legend(handles=handles, title="Split", loc="center left",
              bbox_to_anchor=(1.01, 0.5), fontsize=9)
    plt.tight_layout()
    raw_scatter_path = plots_save_dir / f"LUAD_{group_name}_cyto_vs_exhaust_scatter_raw_candidate.png"
    raw_scatter_path = route(raw_scatter_path)
    fig.savefig(raw_scatter_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved raw scatter → {raw_scatter_path}")

    # Z-score scatter plot
    if not zscore_results_df.empty:
        fig, ax = plt.subplots(figsize=(11, 8))
        for split, style in split_style.items():
            sub = zscore_results_df[zscore_results_df["split"] == split]
            ax.scatter(sub["exhaust_zscore"], sub["cyto_zscore"],
                       c=style["color"], s=style["s"], marker=style["marker"],
                       alpha=0.75, label=split.capitalize(),
                       edgecolors="white", linewidths=0.4, zorder=3)
        for _, r in zscore_results_df.iterrows():
            gene = r["perturbation"].replace("+ctrl", "")
            ax.annotate(gene, (r["exhaust_zscore"], r["cyto_zscore"]),
                        fontsize=7.5, ha="left", va="bottom",
                        xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
        ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
        xl, yl = ax.get_xlim(), ax.get_ylim()
        yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
        ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
        ax.set_xlim(xl); ax.set_ylim(yl)
        ax.set_xlabel("Exhaustion Z-Score", fontsize=12)
        ax.set_ylabel("Cytotoxicity Z-Score", fontsize=12)
        ax.set_title(f"Predicted Perturbation Effects - {group_name} CD4 T Cells\n"
                     f"(Z-score normalized across all perturbations)", fontsize=13)
        for txt, xy, ha, va, col in [
            ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
            ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
            ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
            ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
        ]:
            ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=col)
        handles = [mpatches.Patch(color=v["color"], label=k.capitalize())
                   for k, v in split_style.items()]
        ax.legend(handles=handles, title="Split", loc="center left",
                  bbox_to_anchor=(1.01, 0.5), fontsize=9)
        plt.tight_layout()
        zscore_scatter_path = plots_save_dir / f"LUAD_{group_name}_cyto_vs_exhaust_scatter_zscore.png"
        zscore_scatter_path = route(zscore_scatter_path)
        fig.savefig(zscore_scatter_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved z-score scatter → {zscore_scatter_path}")

    # Z-score scatter plot (candidate genes)
    if not zscore_candidate_results_df.empty:
        fig, ax = plt.subplots(figsize=(11, 8))
        for split, style in split_style.items():
            sub = zscore_candidate_results_df[zscore_candidate_results_df["split"] == split]
            ax.scatter(sub["exhaust_zscore"], sub["cyto_zscore"],
                       c=style["color"], s=style["s"], marker=style["marker"],
                       alpha=0.75, label=split.capitalize(),
                       edgecolors="white", linewidths=0.4, zorder=3)
        for _, r in zscore_candidate_results_df.iterrows():
            gene = r["perturbation"].replace("+ctrl", "")
            ax.annotate(gene, (r["exhaust_zscore"], r["cyto_zscore"]),
                        fontsize=7.5, ha="left", va="bottom",
                        xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
        ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
        xl, yl = ax.get_xlim(), ax.get_ylim()
        yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
        ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
        ax.set_xlim(xl); ax.set_ylim(yl)
        ax.set_xlabel("Exhaustion Z-Score", fontsize=12)
        ax.set_ylabel("Cytotoxicity Z-Score", fontsize=12)
        ax.set_title(f"Predicted Perturbation Effects - {group_name} CD4 T Cells\n"
                     f"(Z-score normalized across all perturbations)", fontsize=13)
        for txt, xy, ha, va, col in [
            ("More Exhausted\nMore Cytotoxic",  (0.97, 0.97), "right", "top",    "#888888"),
            ("Less Exhausted\nMore Cytotoxic",  (0.03, 0.97), "left",  "top",    "#228833"),
            ("More Exhausted\nLess Cytotoxic",  (0.97, 0.03), "right", "bottom", "#cc3311"),
            ("Less Exhausted\nLess Cytotoxic",  (0.03, 0.03), "left",  "bottom", "#888888"),
        ]:
            ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=col)
        handles = [mpatches.Patch(color=v["color"], label=k.capitalize())
                   for k, v in split_style.items()]
        ax.legend(handles=handles, title="Split", loc="center left",
                  bbox_to_anchor=(1.01, 0.5), fontsize=9)
        plt.tight_layout()
        zscore_scatter_path = plots_save_dir / f"LUAD_{group_name}_cyto_vs_exhaust_scatter_zscore_candidate.png"
        zscore_scatter_path = route(zscore_scatter_path)
        fig.savefig(zscore_scatter_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved z-score scatter → {zscore_scatter_path}")

    # =========================================================================
    # 11. BAR CHART
    # =========================================================================

    # REEP5 bar charts
    handles2 = [mpatches.Patch(color="#228833", label="Cytotoxicity-enhancing"),
                mpatches.Patch(color="#cc3311", label="Exhaustion-inducing")]
    bar_colors = ["#228833" if v >= 0 else "#cc3311"
                  for v in reep5_results_df["cyto_minus_exhaust_delta"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(reep5_results_df["perturbation"].str.replace("+ctrl", "", regex=False),
            reep5_results_df["cyto_minus_exhaust_delta"],
            color=bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                 f"(REEP5 baseline, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    bar_path = plots_save_dir / f"LUAD_{group_name}_bar_cyto_vs_exhaust_reep5.png"
    bar_path = route(bar_path)
    fig.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved REEP5 bar chart → {bar_path}")

    top_df = head_tail(reep5_results_df)
    bar_colors = ["#228833" if v >= 0 else "#cc3311"
                  for v in top_df["cyto_minus_exhaust_delta"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_df["perturbation"].str.replace("+ctrl", "", regex=False),
            top_df["cyto_minus_exhaust_delta"],
            color=bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                 f"(REEP5 baseline, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    bar_path = plots_save_dir / f"LUAD_{group_name}_top_hits_bar_cyto_vs_exhaust_reep5.png"
    bar_path = route(bar_path)
    fig.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved REEP5 top hits bar chart → {bar_path}")

    # REEP5 bar charts (candidate genes)
    handles2 = [mpatches.Patch(color="#228833", label="Cytotoxicity-enhancing"),
                mpatches.Patch(color="#cc3311", label="Exhaustion-inducing")]
    bar_colors = ["#228833" if v >= 0 else "#cc3311"
                  for v in reep5_candidate_results_df["cyto_minus_exhaust_delta"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(reep5_candidate_results_df["perturbation"].str.replace("+ctrl", "", regex=False),
            reep5_candidate_results_df["cyto_minus_exhaust_delta"],
            color=bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                 f"(REEP5 baseline, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    bar_path = plots_save_dir / f"LUAD_{group_name}_bar_cyto_vs_exhaust_reep5_candidate.png"
    bar_path = route(bar_path)
    fig.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved REEP5 bar chart → {bar_path}")

    top_df = head_tail(reep5_candidate_results_df)
    bar_colors = ["#228833" if v >= 0 else "#cc3311"
                  for v in top_df["cyto_minus_exhaust_delta"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_df["perturbation"].str.replace("+ctrl", "", regex=False),
            top_df["cyto_minus_exhaust_delta"],
            color=bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                 f"(REEP5 baseline, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    bar_path = plots_save_dir / f"LUAD_{group_name}_top_hits_bar_cyto_vs_exhaust_reep5_candidate.png"
    bar_path = route(bar_path)
    fig.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved REEP5 top hits bar chart → {bar_path}")

    # EMC7 bar charts
    emc7_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                         for v in emc7_results_df["cyto_minus_exhaust_delta"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(emc7_results_df["perturbation"].str.replace("+ctrl", "", regex=False),
            emc7_results_df["cyto_minus_exhaust_delta"],
            color=emc7_bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                 f"(EMC7 baseline, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    emc7_bar_path = plots_save_dir / f"LUAD_{group_name}_bar_cyto_vs_exhaust_emc7.png"
    emc7_bar_path = route(emc7_bar_path)
    fig.savefig(emc7_bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved EMC7 bar chart → {emc7_bar_path}")

    top_rpl_df = head_tail(emc7_results_df)
    emc7_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                         for v in top_rpl_df["cyto_minus_exhaust_delta"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_rpl_df["perturbation"].str.replace("+ctrl", "", regex=False),
            top_rpl_df["cyto_minus_exhaust_delta"],
            color=emc7_bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                 f"(EMC7 baseline, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    emc7_bar_path = plots_save_dir / f"LUAD_{group_name}_top_hits_bar_cyto_vs_exhaust_emc7.png"
    emc7_bar_path = route(emc7_bar_path)
    fig.savefig(emc7_bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved EMC7 top hits bar chart → {emc7_bar_path}")

    # EMC7 bar charts (candidate genes)
    emc7_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                         for v in emc7_candidate_results_df["cyto_minus_exhaust_delta"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(emc7_candidate_results_df["perturbation"].str.replace("+ctrl", "", regex=False),
            emc7_candidate_results_df["cyto_minus_exhaust_delta"],
            color=emc7_bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                 f"(EMC7 baseline, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    emc7_bar_path = plots_save_dir / f"LUAD_{group_name}_bar_cyto_vs_exhaust_emc7_candidate.png"
    emc7_bar_path = route(emc7_bar_path)
    fig.savefig(emc7_bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved EMC7 bar chart → {emc7_bar_path}")

    top_rpl_df = head_tail(emc7_candidate_results_df)
    emc7_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                         for v in top_rpl_df["cyto_minus_exhaust_delta"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_rpl_df["perturbation"].str.replace("+ctrl", "", regex=False),
            top_rpl_df["cyto_minus_exhaust_delta"],
            color=emc7_bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                 f"(EMC7 baseline, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    emc7_bar_path = plots_save_dir / f"LUAD_{group_name}_top_hits_bar_cyto_vs_exhaust_emc7_candidate.png"
    emc7_bar_path = route(emc7_bar_path)
    fig.savefig(emc7_bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved EMC7 top hits bar chart → {emc7_bar_path}")

    # Raw bar charts (vs. raw ctrl mean baseline)
    raw_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                      for v in raw_results_df["cyto_minus_exhaust_delta"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(raw_results_df["perturbation"].str.replace("+ctrl", "", regex=False),
            raw_results_df["cyto_minus_exhaust_delta"],
            color=raw_bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                 f"(Raw baseline, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    raw_bar_path = plots_save_dir / f"LUAD_{group_name}_bar_cyto_vs_exhaust_raw.png"
    raw_bar_path = route(raw_bar_path)
    fig.savefig(raw_bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved raw bar chart → {raw_bar_path}")

    top_raw_df = head_tail(raw_results_df)
    raw_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                      for v in top_raw_df["cyto_minus_exhaust_delta"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_raw_df["perturbation"].str.replace("+ctrl", "", regex=False),
            top_raw_df["cyto_minus_exhaust_delta"],
            color=raw_bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                 f"(Raw baseline, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    raw_bar_path = plots_save_dir / f"LUAD_{group_name}_top_hits_bar_cyto_vs_exhaust_raw.png"
    raw_bar_path = route(raw_bar_path)
    fig.savefig(raw_bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved raw top hits bar chart → {raw_bar_path}")

    # Raw bar charts (candidate genes)
    raw_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                      for v in raw_candidate_results_df["cyto_minus_exhaust_delta"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(raw_candidate_results_df["perturbation"].str.replace("+ctrl", "", regex=False),
            raw_candidate_results_df["cyto_minus_exhaust_delta"],
            color=raw_bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                 f"(Raw baseline, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    raw_bar_path = plots_save_dir / f"LUAD_{group_name}_bar_cyto_vs_exhaust_raw_candidate.png"
    raw_bar_path = route(raw_bar_path)
    fig.savefig(raw_bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved raw bar chart → {raw_bar_path}")

    top_raw_df = head_tail(raw_candidate_results_df)
    raw_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                      for v in top_raw_df["cyto_minus_exhaust_delta"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_raw_df["perturbation"].str.replace("+ctrl", "", regex=False),
            top_raw_df["cyto_minus_exhaust_delta"],
            color=raw_bar_colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Net Score (Δcyto − Δexhaust)", fontsize=11)  # cyto−exhaust net
    ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                 f"(Raw baseline, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=handles2, fontsize=9)
    plt.tight_layout()
    raw_bar_path = plots_save_dir / f"LUAD_{group_name}_top_hits_bar_cyto_vs_exhaust_raw_candidate.png"
    raw_bar_path = route(raw_bar_path)
    fig.savefig(raw_bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved raw top hits bar chart → {raw_bar_path}")

    # Z-score bar charts
    if not zscore_results_df.empty:
        zscore_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                             for v in zscore_results_df["cyto_minus_exhaust_zscore"]]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(zscore_results_df["perturbation"].str.replace("+ctrl", "", regex=False),
                zscore_results_df["cyto_minus_exhaust_zscore"],
                color=zscore_bar_colors, edgecolor="white", linewidth=0.4)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Net Z-Score (cyto_z − exhaust_z)", fontsize=11)  # cyto−exhaust net
        ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                     f"(Z-score, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
        ax.invert_yaxis()
        ax.legend(handles=handles2, fontsize=9)
        plt.tight_layout()
        zscore_bar_path = plots_save_dir / f"LUAD_{group_name}_bar_cyto_vs_exhaust_zscore.png"
        zscore_bar_path = route(zscore_bar_path)
        fig.savefig(zscore_bar_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved z-score bar chart → {zscore_bar_path}")

        top_z_df = head_tail(zscore_results_df)
        zscore_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                             for v in top_z_df["cyto_minus_exhaust_zscore"]]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(top_z_df["perturbation"].str.replace("+ctrl", "", regex=False),
                top_z_df["cyto_minus_exhaust_zscore"],
                color=zscore_bar_colors, edgecolor="white", linewidth=0.4)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Net Z-Score (cyto_z − exhaust_z)", fontsize=11)  # cyto−exhaust net
        ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                     f"(Z-score, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
        ax.invert_yaxis()
        ax.legend(handles=handles2, fontsize=9)
        plt.tight_layout()
        zscore_top_bar_path = plots_save_dir / f"LUAD_{group_name}_top_hits_bar_cyto_vs_exhaust_zscore.png"
        zscore_top_bar_path = route(zscore_top_bar_path)
        fig.savefig(zscore_top_bar_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved z-score top hits bar chart → {zscore_top_bar_path}")

    # Z-score bar charts
    if not zscore_candidate_results_df.empty:
        zscore_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                             for v in zscore_candidate_results_df["cyto_minus_exhaust_zscore"]]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(zscore_candidate_results_df["perturbation"].str.replace("+ctrl", "", regex=False),
                zscore_candidate_results_df["cyto_minus_exhaust_zscore"],
                color=zscore_bar_colors, edgecolor="white", linewidth=0.4)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Net Z-Score (cyto_z − exhaust_z)", fontsize=11)  # cyto−exhaust net
        ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                     f"(Z-score, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
        ax.invert_yaxis()
        ax.legend(handles=handles2, fontsize=9)
        plt.tight_layout()
        zscore_bar_path = plots_save_dir / f"LUAD_{group_name}_bar_cyto_vs_exhaust_zscore_candidate.png"
        zscore_bar_path = route(zscore_bar_path)
        fig.savefig(zscore_bar_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved z-score bar chart → {zscore_bar_path}")

        top_z_df = head_tail(zscore_candidate_results_df)
        zscore_bar_colors = ["#228833" if v >= 0 else "#cc3311"
                             for v in top_z_df["cyto_minus_exhaust_zscore"]]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(top_z_df["perturbation"].str.replace("+ctrl", "", regex=False),
                top_z_df["cyto_minus_exhaust_zscore"],
                color=zscore_bar_colors, edgecolor="white", linewidth=0.4)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Net Z-Score (cyto_z − exhaust_z)", fontsize=11)  # cyto−exhaust net
        ax.set_title(f"Top Hits - {group_name} CD4 T Cells\n"
                     f"(Z-score, cyto−exhaust net, pool_size={pool_luad})", fontsize=12)
        ax.invert_yaxis()
        ax.legend(handles=handles2, fontsize=9)
        plt.tight_layout()
        zscore_top_bar_path = plots_save_dir / f"LUAD_{group_name}_top_hits_bar_cyto_vs_exhaust_zscore_candidate.png"
        zscore_top_bar_path = route(zscore_top_bar_path)
        fig.savefig(zscore_top_bar_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved z-score top hits bar chart → {zscore_top_bar_path}")

    # MEM/EFF vs EXHAUSTION plots for this cell-type group
    make_mem_eff_plots(
        results_df={
            "reep5":   reep5_results_df,
            "emc7": emc7_results_df,
            "raw":    raw_results_df,
        },
        candidate_df={
            "reep5":   reep5_candidate_results_df,
            "emc7": emc7_candidate_results_df,
            "raw":    raw_candidate_results_df,
        },
        zscore_df=zscore_results_df,
        zscore_candidate_df=zscore_candidate_results_df,
        dscore_df=dscore_results_df,
        dscore_candidate_df=dscore_candidate_results_df,
        plots_dir=plots_save_dir,
        prefix=f"LUAD_{group_name}",
        cell_label=f"{group_name} CD4 T Cells",
        pool_note=f"pool_size={pool_luad}",
    )

    make_all_net_plots(
        results_df={
            "reep5":   reep5_results_df,
            "emc7": emc7_results_df,
            "raw":    raw_results_df,
        },
        candidate_df={
            "reep5":   reep5_candidate_results_df,
            "emc7": emc7_candidate_results_df,
            "raw":    raw_candidate_results_df,
        },
        zscore_df=zscore_results_df,
        zscore_candidate_df=zscore_candidate_results_df,
        dscore_df=dscore_results_df,
        dscore_candidate_df=dscore_candidate_results_df,
        plots_dir=plots_save_dir,
        prefix=f"LUAD_{group_name}",
        cell_label=f"{group_name} CD4 T Cells",
        pool_note=f"pool_size={pool_luad}",
    )

# Cross-dataset comparison: LUAD "all" vs CD4 screen (per baseline mode)
# Uses matching LUAD and CD4 screen score tables for each mode, and correct net columns.
if "all" in all_group_results:
    cmp_specs = [
        ("reep5",   "reep5",   "cyto_minus_exhaust_delta",    "cyto_minus_exhaust_delta",    "REEP5 baseline",   "cyto−exhaust"),
        ("reep5",   "reep5",   "mem_eff_minus_exhaust_delta", "mem_eff_minus_exhaust_delta", "REEP5 baseline",   "mem/eff−exhaust"),
        ("emc7", "emc7", "cyto_minus_exhaust_delta",    "cyto_minus_exhaust_delta",    "EMC7 baseline", "cyto−exhaust"),
        ("emc7", "emc7", "mem_eff_minus_exhaust_delta", "mem_eff_minus_exhaust_delta", "EMC7 baseline", "mem/eff−exhaust"),
        ("raw",    "raw",    "cyto_minus_exhaust_delta",    "cyto_minus_exhaust_delta",    "Raw baseline",    "cyto−exhaust"),
        ("raw",    "raw",    "mem_eff_minus_exhaust_delta", "mem_eff_minus_exhaust_delta", "Raw baseline",    "mem/eff−exhaust"),
        ("zscore", "zscore", "cyto_minus_exhaust_zscore",   "cyto_minus_exhaust_zscore",   "Z-score",         "cyto−exhaust"),
        ("zscore", "zscore", "mem_eff_minus_exhaust_zscore","mem_eff_minus_exhaust_zscore","Z-score",         "mem/eff−exhaust"),
    ]
    screen_dfs = {
        "reep5":   screen_reep5_results_df,
        "emc7": screen_emc7_results_df,
        "raw":    screen_raw_results_df,
        "zscore": screen_zscore_results_df,
    }
    for luad_key, screen_key, luad_col, screen_col, mode_label, net_label in cmp_specs:
        luad_df = all_group_results["all"].get(luad_key)
        screen_df = screen_dfs.get(screen_key)
        if luad_df is None or screen_df is None or luad_df.empty or screen_df.empty:
            logger.warning(f"Skipping comparison for {mode_label} / {net_label}, missing data")
            continue
        if luad_col not in luad_df.columns or screen_col not in screen_df.columns:
            logger.warning(f"Skipping comparison for {mode_label} / {net_label}, missing columns")
            continue
        # Use the canonical axis token so the comparison scatters file alongside everything
        # else rather than under a bare "cyto" / "mem_eff".
        tag = f"{screen_key}_{'cyto_vs_exhaust' if 'cyto_minus' in luad_col else 'mem_eff_vs_exhaust'}"
        luad_all_df = (luad_df.set_index("perturbation")[[luad_col]]
                       .rename(columns={luad_col: "luad_net"}))
        screen_df_idx = (screen_df.set_index("perturbation")[[screen_col, "split"]]
                         .rename(columns={screen_col: "screen_net"}))
        comparison_df = luad_all_df.join(screen_df_idx, how="inner").reset_index()
        comparison_df["rank_luad"] = comparison_df["luad_net"].rank(ascending=False)
        comparison_df["rank_screen"] = comparison_df["screen_net"].rank(ascending=False)
        comparison_df["rank_diff"] = comparison_df["rank_luad"] - comparison_df["rank_screen"]
        comp_path = screen_signature_pert_results_save_dir / f"LUAD_vs_Screen_comparison_{tag}.csv"
        comparison_df.sort_values("screen_net", ascending=False).to_csv(comp_path, index=False)
        logger.info(f"Saved cross-dataset comparison ({mode_label}, {net_label}) → {comp_path}")

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(comparison_df["luad_net"], comparison_df["screen_net"], alpha=0.7, s=50, zorder=3)
        for _, row in comparison_df.iterrows():
            gene = row["perturbation"].replace("+ctrl", "")
            ax.annotate(gene, (row["luad_net"], row["screen_net"]),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, color="gray", lw=0.7, ls="--", alpha=0.5)
        ax.axvline(0, color="gray", lw=0.7, ls="--", alpha=0.5)
        lims = [min(comparison_df[["luad_net", "screen_net"]].min()),
                max(comparison_df[["luad_net", "screen_net"]].max())]
        ax.plot(lims, lims, color="gray", lw=0.8, ls=":", alpha=0.5, label="y=x")
        ax.set_xlabel(f"Net Score {net_label} (LUAD ctrl, all cells)", fontsize=12)
        ax.set_ylabel(f"Net Score {net_label} (CD4 screen ctrl)", fontsize=12)
        ax.set_title(f"Cross-Dataset Comparison: LUAD vs CD4 screen ctrl\n({mode_label}, {net_label})", fontsize=12)
        ax.legend(fontsize=9)
        plt.tight_layout()
        comp_scatter_path = screen_plots_save_dir / f"LUAD_vs_Screen_comparison_scatter_{tag}.png"
        comp_scatter_path = route(comp_scatter_path)
        fig.savefig(comp_scatter_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved comparison scatter ({mode_label}, {net_label}) → {comp_scatter_path}")

logger.info(f"\nDone. All results in: {signature_pert_results_save_dir}")