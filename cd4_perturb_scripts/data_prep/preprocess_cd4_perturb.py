import argparse
import json
import os
import sys

# Run-specific parameters, passed on the command line so one submit script drives the grid.
#   python preprocess_cd4_perturb.py --condition rest
ap = argparse.ArgumentParser(description="Preprocess cd4_perturb into GEARS-ready h5ad.")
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
home = os.path.expanduser('~/.local/lib/python3.11/site-packages')
base = '/opt/ohpc/pub/software/anaconda3/2023.09-0/lib/python3.11/site-packages'
if base in sys.path:
    sys.path.remove(base)
if home in sys.path:
    sys.path.remove(home)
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
logger.info(f"Running on {time.strftime('%Y-%m-%d %H:%M:%S')}")

logger.info("Imports successful.")

n_hvg = 5000

PRIORITY_GENES = [
    'TBX21', 'GATA3', 'RORC', 'FOXP3', 'BCL6', 'TOX', 'TCF7',
    'NR4A1', 'NR4A2', 'NR4A3', 'PRDM1', 'IRF4', 'BATF',
    'PTPN2', 'PTPN22', 'PDCD1', 'CTLA4', 'LAG3', 'TIGIT',
    'TOX2', 'ENTPD1', 'HAVCR2', 'ICOS', 'CD28',
    'LAYN', 'SOCS1', 'LCP2', 'CD5', 'DGKZ', 'MEF2D',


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

# Published CD4 exhaustion signature, PMC11722343 supp. table T4 (the supervisor's paper,
# same LUAD cohort this project transfers into). 35 of its 39 genes exist in the reference;
# LIMS1, MYO7A, BHLHE40-AS1 and LINC00892 do not. LRMP is queried as IRAG2 (HGNC rename).
PUB39_READOUT = [
    "CXCL13", "PDCD1", "ALOX5AP", "FKBP5", "RBPJ", "NR3C1", "ID2", "ITM2A", "CCL4",
    "IRAG2", "RNF19A", "MTHFD2", "IFNG", "YWHAQ", "SMCO4", "RGS2", "RGS1", "IL6ST",
    "TOX", "BTLA", "CD200", "ZBED2", "TNFSF8", "CTLA4", "SNX9", "COTL1", "ITPR1",
    "DUSP4", "NAP1L4", "IL21", "CREG1", "SRGN", "DTHD1", "PTPN13", "TMEM243",
]
# The paper's canonical checkpoint set, plus ENTPD1. Protected as READOUTS so the panel
# choice stays an analysis decision -- the gene space is fixed at preprocessing and baked
# into every checkpoint, so a gene left out now costs a full re-finetune to recover.
REG8_READOUT = ["LAG3", "PDCD1", "CTLA4", "HAVCR2", "TIGIT", "TOX", "LAYN", "CXCL13",
                "ENTPD1"]
# Read from data/panels/protected_readouts.txt so scGPT, STATE and PIE protect exactly the
# same genes. The two lists above are kept as the documented fallback if the file is absent.
def _protected_readouts_path():
    """data/panels/ when the data tree is present, else the copy shipped in the repo."""
    from pathlib import Path as _P
    import os as _os
    cands = [_P(_os.environ.get("PROJECT_ROOT", ".")) / "data/panels/protected_readouts.txt"]
    here = _P(__file__).resolve()
    for up in (2, 3):
        if len(here.parents) > up:
            cands.append(here.parents[up] / "cd4_perturb_scripts/data_prep/protected_readouts.txt")
    cands.append(here.parent / "protected_readouts.txt")
    for c in cands:
        if c.is_file():
            return c
    return cands[0]

_PROT_FILE = _protected_readouts_path()
if _PROT_FILE.is_file():
    PROTECTED_READOUTS = [l.strip() for l in open(_PROT_FILE)
                          if l.strip() and not l.startswith("#")]
else:
    PROTECTED_READOUTS = list(dict.fromkeys(PUB39_READOUT + REG8_READOUT))

data_name = args.condition
# DATA_TAG selects which filtered dataset to preprocess, and is carried through to EVERY
# output path. Empty (the default) reproduces v1 exactly. DATA_TAG=v2 reads
# {cond}_selected_perts_v2.h5ad and writes cd4_perturb_{cond}_v2/, leaving the v1 GEARS
# directory -- which backs all 45 trained models -- untouched. Without this the script would
# rebuild cd4_perturb_{cond}/ in place and silently invalidate every existing model.
# absolute: this file sits 3 levels under the root, so a relative path breaks on a move
_ROOT = Path(__file__).resolve().parents[3]
DATA_TAG = os.environ.get("DATA_TAG", "").strip()
_suffix = f"_{DATA_TAG}" if DATA_TAG else ""
dataset_name = f"cd4_perturb_{data_name}{_suffix}"
cd4_perturb_path = str(_ROOT / f'data/cd4_perturb_data/{data_name}_selected_perts{_suffix}.h5ad')
if not os.path.exists(cd4_perturb_path):
    raise SystemExit(f"input not found: {cd4_perturb_path} (DATA_TAG={DATA_TAG!r})")
_gears_out = _ROOT / "data" / "cd4_perturb_data" / dataset_name
if DATA_TAG and _gears_out.exists() and os.environ.get("OVERWRITE", "0") != "1":
    raise SystemExit(f"REFUSING TO OVERWRITE existing GEARS dir {_gears_out}. "
                     f"Set OVERWRITE=1 or change DATA_TAG.")
logger.info(f"DATA_TAG={DATA_TAG!r}  input={cd4_perturb_path}  dataset_name={dataset_name}")
adata = sc.read_h5ad(cd4_perturb_path)
_raw_reference_genes = set(adata.var_names.astype(str))
logger.info(adata.obs['perturbed_gene_name'].unique().tolist())
logger.info(adata.X.shape)
logger.info(adata.obs['perturbed_gene_name'].value_counts())
logger.info(adata.var)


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
# filter_genes runs BEFORE the protected union below, so a protected gene expressed in <3
# cells would be deleted before protection could act -- the v1 RPL13A failure. Exempt the
# published readouts and the perturbed genes from the cull instead.
_protected_now = set(PROTECTED_READOUTS) | set(map(str, pert_genes))
if sp.issparse(adata.X):
    _ncells = adata.X.getnnz(axis=0)          # exact for non-negative counts, no copy
else:
    _ncells = np.asarray((adata.X > 0).sum(axis=0)).ravel()
_keep_gene = (_ncells >= 3) | adata.var_names.isin(_protected_now)
_rescued = sorted(set(adata.var_names[(_ncells < 3) & adata.var_names.isin(_protected_now)]))
logger.info(f"filter_genes(min_cells=3): keeping {int(_keep_gene.sum())} of {adata.n_vars}")
if _rescued:
    logger.warning(f"   RESCUED {len(_rescued)} protected genes under min_cells=3: {_rescued}")
adata = adata[:, _keep_gene].copy()
logger.info(f"Number of cells after initial filtering: {adata.n_obs}")
logger.info(f"Number of genes after initial filtering: {adata.n_vars}")

# seurat_v3 wants raw counts, so run HVG on X before normalising rather than on a
# full-width copy in layers["counts"]: that copy OOMed 500 GB at 3.4M cells. Same result,
# and the copy now happens after the gene subset below. Output file is unchanged.
sc.pp.highly_variable_genes(adata,
                            n_top_genes=n_hvg,
                            batch_key='donor',
                            flavor="seurat_v3",
                            subset=False)
adata.var['gene_name'] = adata.var_names

adata.obs['condition'] = adata.obs['perturbed_gene_name'].apply(lambda x: x + '+ctrl' if x != 'NTC' else 'ctrl')
pert_genes = adata.obs['perturbed_gene_name'].unique().tolist()
pert_genes = [g for g in pert_genes if g != 'NTC']
logger.info(f"Perturbed genes: {pert_genes}")
logger.info(f"Conditions: {adata.obs['condition'].unique().tolist()}")
logger.info(f"Condition value counts:\n{adata.obs['condition'].value_counts()}")

# HVGs + perturbed genes + the two PUBLISHED lists. PRIORITY_GENES and signature_genes
# were hand-curated here and are deliberately NOT protected any more.
adata = adata[:, adata.var['highly_variable'] |
                adata.var['gene_name'].isin(pert_genes) |
                adata.var['gene_name'].isin(PROTECTED_READOUTS)].copy()

adata.layers["counts"] = adata.X.copy()
logger.info('Stored raw counts in adata.layers["counts"]')
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata) # This is the log normalization step

# Guarantee, not a log line: every protected gene that exists in the raw reference must be
# in the final gene space, and so must every perturbed gene.
_final = set(adata.var_names)
_want_pub = [g for g in PROTECTED_READOUTS if g in _raw_reference_genes]
_lost_pub = [g for g in _want_pub if g not in _final]
_lost_pert = [g for g in map(str, pert_genes) if g in _raw_reference_genes and g not in _final]
logger.info(f"protected readouts in final space: {len(_want_pub) - len(_lost_pub)}/{len(_want_pub)} "
            f"(of {len(PROTECTED_READOUTS)} requested; "
            f"{len(PROTECTED_READOUTS) - len(_want_pub)} absent from the reference)")
if _lost_pub or _lost_pert:
    raise SystemExit(f"FATAL: protected genes lost from the gene space. "
                     f"readouts={_lost_pub} perturbed={_lost_pert[:20]}")

logger.info(f"adata matrix: {adata.X}")
logger.info(f"Shape of preprocessed data: {adata.X.shape}")
adata.obs['cell_type'] = 'CD4_Tcell'

# Which requested genes actually made it into the gene space? A gene can be listed in
# PRIORITY_GENES and still be dropped upstream by filter_genes(min_cells=3) if it is not
# expressed in CD4s, or simply be absent from the annotation. Log it here rather than
# discovering it at scoring time -- in v1 the RPL13A baseline failed silently for exactly
# this reason.
kept = set(adata.var_names)
for label, requested in [("PUB39_READOUT", PUB39_READOUT),
                           ("REG8_READOUT", REG8_READOUT),
                           ("PRIORITY_GENES (no longer protected)", PRIORITY_GENES),
                           ("signature_genes (no longer protected)", signature_genes)]:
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

adata.write_h5ad(str(_ROOT / f'data/cd4_perturb_data/{dataset_name}_preprocessed.h5ad'))

set_seed(42)
gears_root = str(_ROOT / "data/cd4_perturb_data")
pert_data = PertData(gears_root)
pert_data.new_data_process(dataset_name=dataset_name, adata=adata)
# A custom stratified split can be installed BEFORE prepare_split, which loads an existing
# pickle rather than drawing a new one ("Local copy of split is detected"). But the
# authoritative split can only be generated once perturb_processed.h5ad exists -- that is what
# decides which perturbations survived filter_genes -- so the normal flow is: run this script
# (GEARS draws a placeholder), then make_split_stratified.py against the perturb_processed.h5ad below,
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
logger.info(f"  python make_split_stratified.py --adata {gears_root}/{dataset_name}/perturb_processed.h5ad "
            f"--condition {data_name} --out-dir {gears_root}/{dataset_name}/splits")

logger.info('Finished')