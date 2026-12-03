import argparse
import json
import os
import sys

# Run-specific parameters, passed on the command line so one submit script drives the grid.
#   python preprocess_marson2025.py --condition rest
ap = argparse.ArgumentParser(description="Preprocess marson2025 into GEARS-ready h5ad.")
ap.add_argument("--condition", default="rest", choices=["rest", "stim8hr", "stim48hr"],
                 help="stimulation condition to preprocess")
args = ap.parse_args()

import time
import copy
from pathlib import Path
import pandas as pd
from typing import Iterable, List, Tuple, Dict, Union, Optional
import warnings
import gc

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
home = '/home/fs01/nic4030/.local/lib/python3.11/site-packages'
base = '/opt/ohpc/pub/software/anaconda3/2023.09-0/lib/python3.11/site-packages'
#conda_env = '/athena/cayuga_0014/scratch/nic4030/scgpt_conda/lib/python3.11/site-packages'
if base in sys.path:
    sys.path.remove(base)
if home in sys.path:
    sys.path.remove(home)
#if conda_env not in sys.path:
    #sys.path.append(conda_env)
#sys.path.append(home)
#sys.path.append(base)
print(sys.path)

import scanpy as sc
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_matrix
import anndata as ad
from scipy import stats
import scgpt as scg
from scgpt.utils import set_seed
from gears import PertData

logger = scg.logger
#scg.utils.add_file_handler(logger, save_dir / "run.log")
logger.info(f"Running on {time.strftime('%Y-%m-%d %H:%M:%S')}")

logger.info("Imports successful.")

n_hvg = 5000

PRIORITY_GENES = [
    # CD4 T cell biology (transcription factors, checkpoints, signaling)
    'TBX21', 'GATA3', 'RORC', 'FOXP3', 'BCL6', 'TOX', 'TCF7',
    'NR4A1', 'NR4A2', 'NR4A3', 'PRDM1', 'IRF4', 'BATF',
    'PTPN2', 'PTPN22', 'PDCD1', 'CTLA4', 'LAG3', 'TIGIT',
    'TOX2', 'ENTPD1', 'HAVCR2', 'ICOS', 'CD28',
    # CD4 exhaustion / dysfunction markers
    'LAYN', 'SOCS1', 'LCP2', 'CD5', 'DGKZ', 'MEF2D',

    # --- added 2026-08-05 ---------------------------------------------------------------
    # v1 could only test 17 of 47 reference regulators, leaving 4-6 positive controls per
    # condition, which is why no single run reached significance on direction-of-change.

    # Brakes on effector function -- KO expected FAVOURABLE
    'TNFAIP3', 'CBLB', 'RASA2', 'TCEB2', 'ELOB', 'CUL5', 'ARID1A', 'MED12',
    'TMEM222', 'RNF20', 'UBASH3A', 'DGKA', 'TET2', 'SUV39H1', 'FLI1', 'ZC3H12A',

    # Required for TCR signalling / costimulation / memory -- KO expected UNFAVOURABLE.
    # The whole NF-kB and gamma-c modules were absent from the v1 gene space.
    'ZAP70', 'LAT', 'VAV1', 'RHOH', 'ITK', 'PLCG1', 'GRAP2', 'CD247', 'LCK',
    'CARD11', 'BCL10', 'MALT1', 'RELA',
    'IL2RB', 'IL2RG', 'JAK1', 'JAK3', 'STAT5B', 'MYB',

    # Neutral perturbation references. ACTB and RPL13A are qPCR-style housekeeping genes,
    # picked for stable MEASUREMENT, but a baseline here answers a different question: what
    # does a knockout that does nothing look like? By that standard both are poor. Actin
    # drives immune-synapse formation and granule polarization, and ribosomal-protein loss
    # triggers ribosomal stress. REEP5 (ER membrane shaping) and EMC7 (ER membrane protein
    # insertion) have no described role in T cell differentiation, signalling or cytotoxicity.
    # Expression is lower, which does not matter: the perturbation is encoded as a token, so
    # the gene only has to be in the gene space for the knockout to be representable.
    'REEP5', 'EMC7',
]
# TCEB2 and ELOB are the same gene under old/new HGNC symbols; both listed so whichever
# symbol the annotation uses is retained.
PRIORITY_GENES = list(dict.fromkeys(PRIORITY_GENES))

cytotoxicity_signature = ["PRF1", "GNLY", "NKG7", "GZMB", "GZMA", "GZMH", "CST7", "CTSW", "IFNG"]
mem_eff_signature = ["IL7R", "CXCR3", "TBX21", "IFNG", "TNF", "CCL3", "CCL4", "GZMK", "CD40LG"]
exhaustion_signature = ["PDCD1", "CXCL13", "TOX", "CTLA4", "TIGIT", "HAVCR2", "LAG3", "ENTPD1", "TNFRSF9", "RGS1", "RGS2", "DUSP4", "BTLA", "CD200", "IL21"]
naive_cm_signature = ["CCR7", "TCF7", "LEF1", "SELL", "IL7R", "LTB"]
treg_signature = ["FOXP3", "IL2RA", "CTLA4", "IKZF2", "TNFRSF18", "TIGIT"]
signature_genes = list(set(cytotoxicity_signature + mem_eff_signature + exhaustion_signature + naive_cm_signature + treg_signature))

data_name = args.condition
# DATA_TAG selects which filtered dataset to preprocess, and is carried through to EVERY
# output path. Empty (the default) reproduces v1 exactly. DATA_TAG=v2 reads
# {cond}_selected_perts_v2.h5ad and writes marson2025_{cond}_v2/, leaving the v1 GEARS
# directory -- which backs all 45 trained models -- untouched. Without this the script would
# rebuild marson2025_{cond}/ in place and silently invalidate every existing model.
DATA_TAG = os.environ.get("DATA_TAG", "").strip()
_suffix = f"_{DATA_TAG}" if DATA_TAG else ""
dataset_name = f"marson2025_{data_name}{_suffix}"
marson2025_path = f'../../data/marson2025_data/{data_name}_selected_perts{_suffix}.h5ad'
if not os.path.exists(marson2025_path):
    raise SystemExit(f"input not found: {marson2025_path} (DATA_TAG={DATA_TAG!r})")
_gears_out = Path(__file__).resolve().parent / ".." / ".." / "data" / "marson2025_data" / dataset_name
if DATA_TAG and _gears_out.exists() and os.environ.get("OVERWRITE", "0") != "1":
    raise SystemExit(f"REFUSING TO OVERWRITE existing GEARS dir {_gears_out}. "
                     f"Set OVERWRITE=1 or change DATA_TAG.")
logger.info(f"DATA_TAG={DATA_TAG!r}  input={marson2025_path}  dataset_name={dataset_name}")
adata = sc.read_h5ad(marson2025_path)
logger.info(adata.obs['perturbed_gene_name'].unique().tolist())
logger.info(adata.X.shape)
logger.info(adata.obs['perturbed_gene_name'].value_counts())
logger.info(adata.var)

#adata.var_names = adata.var['gene_name']

logger.info(f"adata.var_names[:10]: {adata.var_names[:10].tolist()}")
logger.info(f"adata.shape: {adata.shape}")
logger.info(f"adata file source: {adata.filename}")  # if backed

logger.info(f"'TOX' in var_names: {'TOX' in adata.var_names}")
logger.info(f"'CD3D' in var_names: {'CD3D' in adata.var_names}")

adata.obs['condition'] = adata.obs['perturbed_gene_name'].apply(lambda x: x + '+ctrl' if x != 'NTC' else 'ctrl')
pert_genes = adata.obs['perturbed_gene_name'].unique().tolist()
logger.info(f"Perturbed genes: {pert_genes}")
logger.info(f"Conditions: {adata.obs['condition'].unique().tolist()}")
logger.info(f"Condition value counts:\n{adata.obs['condition'].value_counts()}")

sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)
logger.info(f"Number of cells after initial filtering: {adata.n_obs}")
logger.info(f"Number of genes after initial filtering: {adata.n_vars}")

adata.layers["counts"] = adata.X.copy()
logger.info('Stored raw counts in adata.layers["counts"]')
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata) # This is the log normalization step
sc.pp.highly_variable_genes(adata, 
                            n_top_genes=n_hvg, 
                            batch_key='donor', 
                            flavor="seurat_v3", 
                            layer="counts", 
                            subset=False)
adata.var['gene_name'] = adata.var_names

adata.obs['condition'] = adata.obs['perturbed_gene_name'].apply(lambda x: x + '+ctrl' if x != 'NTC' else 'ctrl')
pert_genes = adata.obs['perturbed_gene_name'].unique().tolist()
pert_genes = [g for g in pert_genes if g != 'NTC']
logger.info(f"Perturbed genes: {pert_genes}")
logger.info(f"Conditions: {adata.obs['condition'].unique().tolist()}")
logger.info(f"Condition value counts:\n{adata.obs['condition'].value_counts()}")

adata = adata[:, adata.var['highly_variable'] |
                adata.var['gene_name'].isin(pert_genes) |
                adata.var['gene_name'].isin(PRIORITY_GENES) |
                adata.var['gene_name'].isin(signature_genes)]

logger.info(f"adata matrix: {adata.X}")
logger.info(f"Shape of preprocessed data: {adata.X.shape}")
adata.obs['cell_type'] = 'CD4_Tcell'

# Which requested genes actually made it into the gene space? A gene can be listed in
# PRIORITY_GENES and still be dropped upstream by filter_genes(min_cells=3) if it is not
# expressed in CD4s, or simply be absent from the annotation. Log it here rather than
# discovering it at scoring time -- in v1 the RPL13A baseline failed silently for exactly
# this reason.
kept = set(adata.var_names)
for label, requested in [("PRIORITY_GENES", PRIORITY_GENES),
                           ("signature_genes", signature_genes)]:
    present = [g for g in requested if g in kept]
    absent  = [g for g in requested if g not in kept]
    logger.info(f"{label}: {len(present)}/{len(requested)} retained")
    if absent:
        logger.warning(f"{label} NOT retained ({len(absent)}): {sorted(absent)}")

missing = [g for g in pert_genes if g not in adata.var_names]
logger.info(f"Perturbation genes missing from var_names: {len(missing)}")
logger.info(f"Missing genes: {missing[:20]}")

if missing:
    missing_perts = set(g + '+ctrl' for g in missing)
    adata = adata[~adata.obs['condition'].isin(missing_perts)].copy()
    logger.info(f"Cells after removing unresolvable perturbations: {adata.n_obs}")
    # Recheck
    pert_genes = [g for g in adata.obs['perturbed_gene_name'].unique() if g != 'NTC']
    still_missing = [g for g in pert_genes if g not in adata.var_names]
    logger.info(f"Perturbation genes still missing after filter: {len(still_missing)}")
else:
    logger.info("All perturbation genes found in var_names, no filtering needed.")

logger.info(f"adata.var_names[:10]: {adata.var_names[:10].tolist()}")
logger.info(f"adata.shape: {adata.shape}")
pert_genes = adata.obs['perturbed_gene_name'].unique().tolist()
pert_genes = [g for g in pert_genes if g != 'NTC']
logger.info(f"Perturbed genes: {pert_genes}")
logger.info(f"Conditions: {adata.obs['condition'].unique().tolist()}")
logger.info(f"Condition value counts:\n{adata.obs['condition'].value_counts()}")

adata.write_h5ad(f'../../data/marson2025_data/{dataset_name}_preprocessed.h5ad')

# =============================================================================
# BUILD THE GEARS DATASET
# =============================================================================
# Done here rather than in the fine-tune script, which used to call new_data_process() on
# every one of the 30 grid runs: 13 GB rewritten each time, and a race whenever two jobs on
# the same condition were inside it together.
#
# set_seed(42) immediately before the build is load-bearing, not decoration.
# create_cell_graph_dataset() picks each cell's basal expression with np.random.randint, so
# the graphs depend on the global numpy RNG state. The fine-tune script seeded 42 and
# consumed no randomness before building, and neither does anything above here, so seeding
# here reproduces byte-identical graphs to the ones the earlier runs trained on. Verified:
# the DE computation does not touch the global RNG.
set_seed(42)
gears_root = str(Path(__file__).resolve().parent / "../../data/marson2025_data")
pert_data = PertData(gears_root)
pert_data.new_data_process(dataset_name=dataset_name, adata=adata)
# A custom stratified split can be installed BEFORE prepare_split, which loads an existing
# pickle rather than drawing a new one ("Local copy of split is detected"). But the
# authoritative split can only be generated once perturb_processed.h5ad exists -- that is what
# decides which perturbations survived filter_genes -- so the normal flow is: run this script
# (GEARS draws a placeholder), then make_split_v2.py against the perturb_processed.h5ad below,
# then overwrite these pickles. Downstream finetune/predict call prepare_split again and pick
# up whatever is on disk.
_cs = os.environ.get("CUSTOM_SPLIT_DIR", "").strip()
if _cs:
    import shutil, glob as _glob
    _dst = Path(gears_root) / dataset_name / "splits"
    _dst.mkdir(parents=True, exist_ok=True)
    for _f in _glob.glob(os.path.join(_cs, "*.pkl")):
        shutil.copy2(_f, _dst / os.path.basename(_f))
        logger.info(f"installed custom split {os.path.basename(_f)} -> {_dst}")
pert_data.prepare_split(split="simulation", seed=1)
logger.info(f"GEARS dataset ready at {gears_root}/{dataset_name}")
logger.info(f"NEXT: regenerate the split from the authoritative preprocessed data --")
logger.info(f"  python make_split_v2.py --adata {gears_root}/{dataset_name}/perturb_processed.h5ad "
            f"--condition {data_name} --out-dir {gears_root}/{dataset_name}/splits")

logger.info('Finished')