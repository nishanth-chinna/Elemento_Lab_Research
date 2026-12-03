import json
import os
import sys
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
if base in sys.path:
    sys.path.remove(base)
if home in sys.path:
    sys.path.remove(home)

import scanpy as sc
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_matrix
import h5py
from anndata.experimental import read_elem
import anndata as ad
from anndata.utils import make_index_unique
from scipy import stats
import scgpt as scg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from signature_perturbations import SIGNATURE_SETS, all_priority_genes

logger = scg.logger
logger.info(f"Running on {time.strftime('%Y-%m-%d %H:%M:%S')}")
logger.info(sys.path)
logger.info("Imports successful.")

# ============================================================
# CONFIG
# ============================================================
PERT_COL        = 'perturbed_gene_name'   # cell-file obs col == target_contrast_gene_name in DE_stats
NTC_LABEL       = 'NTC'                    # <-- CONFIRM against the preflight value_counts below
FRAC_PER_PERT   = 0.10
MIN_CELLS       = 500                      # cells to randomly sample PER PERTURBATION (cap; keep all if fewer)
MIN_CELLS_FLOOR = 100                      # drop/flag perts with fewer than this many HQ cells TOTAL across donors
DROP_BELOW_FLOOR = True                    # True = drop below-floor perts; False = keep but flag obs['below_floor']
NTC_CAP         = 8000                     # max NTC cells kept PER DONOR
LOWQ_COL        = 'low_quality'            # boolean obs col; True = low-quality cell to drop

# Gene symbols for the var index of the OUTPUT (scGPT expects symbols as var_names).
# None = auto-detect from the candidates below; set explicitly to override.
VAR_SYMBOL_COL        = None
VAR_SYMBOL_CANDIDATES = ['gene_name', 'gene_names', 'gene_symbols', 'gene_symbol',
                         'feature_name', 'symbol', 'symbols']

# Stratified sampling of perturbations by effect size tier
N_HIGH          = int(os.environ.get("N_HIGH", 125))
N_MED           = int(os.environ.get("N_MED", 100))
N_LOW           = int(os.environ.get("N_LOW", 25))

# Cell-file reading (the 130-160 GB assigned_guide files)
SLAB            = 200_000                  # rows per contiguous CSR read; lower if a slab's nnz is too big
COUNTS_KEY      = "X"                      # where counts live: "X" or a layer name like "counts"
INCLUDE_NTC     = True                     # keep (capped) NTC controls -- required to train a pert model
SEED            = 0

# v2: condition comes from argv so one script serves rest/stim8hr/stim48hr.
data_name = (sys.argv[1] if len(sys.argv) > 1 else "stim48hr").lower()
assert data_name in ("rest", "stim8hr", "stim48hr"), f"bad condition {data_name!r}"
path_str = data_name[0].upper() + data_name[1:]  # capitalize first letter for donor file names
DATA_DIR  = Path('../../data/marson2025_data/')
OUT_TAG   = os.environ.get("OUT_TAG", "v3")
OUT_PATH  = DATA_DIR / f"{data_name}_selected_perts_{OUT_TAG}.h5ad"
# v2 SAFETY: the v1 datasets ({cond}_selected_perts.h5ad) back every trained model, so a
# collision would be unrecoverable. Refuse to run if OUT_TAG would land on a v1 filename.
V1_PATHS = {DATA_DIR / f"{c}_selected_perts.h5ad" for c in ("rest", "stim8hr", "stim48hr")}
if OUT_PATH.resolve() in {p.resolve() for p in V1_PATHS if p.exists()} or not OUT_TAG:
    raise SystemExit(f"REFUSING TO RUN: OUT_TAG={OUT_TAG!r} resolves to the v1 path {OUT_PATH}. "
                     f"Pick a different OUT_TAG.")
# Per-run scratch directory, so concurrent conditions cannot clobber each other's temp
# files. v1 used a flat DATA_DIR/_tmp_{donor}_selected.h5ad, which collides across jobs.
TMP_DIR = DATA_DIR / f"_tmp_{data_name}_{OUT_TAG}"

# v2: the BACKGROUND arm keeps the original strict gates. The PRIORITY arm (curated
# signature-relevant knockouts) uses a looser KNOCKDOWN gate, because 11 of the rho
# candidates miss pct_kd>75 by a small margin while being highly expressed -- SOCS1 61%
# at baseMean 389, CBLB 68% at 194, and CUL5/ELOB at 74.5/74.6%. A 60% knockdown of a
# gene that abundant is still a real perturbation, and without them the ranking keeps
# being scored on candidates that have no ground truth.
#
# The baseMean gate is the SAME as the background arm's (10), deliberately. An earlier
# version used 25, which made the priority gate STRICTER than the background gate on that
# axis -- so a gene curated specifically for inclusion could be rejected from its arm while
# still being eligible as random background filler. That cost 17 gene-conditions, all with
# excellent knockdowns (81-97%) and 267-1159 cells, among them TCF7 (baseMean 17.7, the
# canonical stem-like/memory TF), PDCD1 in stim48hr (12.6), FOXP3 (17.2) and NR4A2 (11.9).
# Keep PRI_GATE_BASEMEAN <= BG_GATE_BASEMEAN so the priority arm is never the stricter one.
BG_GATE_BASEMEAN   = float(os.environ.get("BG_GATE_BASEMEAN", 10))
BG_GATE_KD         = float(os.environ.get("BG_GATE_KD", 75))
PRI_GATE_BASEMEAN  = float(os.environ.get("PRI_GATE_BASEMEAN", 10))
PRI_GATE_KD        = float(os.environ.get("PRI_GATE_KD", 55))
INCLUDE_PRIORITY   = os.environ.get("INCLUDE_PRIORITY", "1") != "0"
assert PRI_GATE_BASEMEAN <= BG_GATE_BASEMEAN, (
    f"priority baseMean gate ({PRI_GATE_BASEMEAN}) is stricter than the background gate "
    f"({BG_GATE_BASEMEAN}); curated genes would be rejected from their own arm while "
    f"remaining eligible as background filler")

PATHS = {
    f'D1_{path_str}': DATA_DIR / f'D1_{path_str}.assigned_guide.h5ad',
    f'D2_{path_str}': DATA_DIR / f'D2_{path_str}.assigned_guide.h5ad',
    f'D3_{path_str}': DATA_DIR / f'D3_{path_str}.assigned_guide.h5ad',
    f'D4_{path_str}': DATA_DIR / f'D4_{path_str}.assigned_guide.h5ad',
}
logger.info(f"Donor files: {PATHS}")

# ============================================================
# DE-STATS: pick which perturbations to keep (unchanged logic)
# ============================================================
p = "/athena/cayuga_0014/scratch/nic4030/data/marson2025_data/GWCD4i.DE_stats.h5ad"
with h5py.File(p, "r") as f:
    logger.info(list(f.keys()))
    obs    = read_elem(f["obs"])
    var    = read_elem(f["var"])
    log_fc = read_elem(f["layers"]["log_fc"])

DE_adata = ad.AnnData(obs=obs, var=var, layers={"log_fc": log_fc})
logger.info(DE_adata.obs.columns)
logger.info('-' * 80)

logger.info('Initially, the following genes are present in the dataset:')
kept = DE_adata.obs["target_contrast_gene_name"].unique()
for g in ["TOX","PDCD1","HAVCR2","LAG3","TIGIT","PRDM1","BATF","IRF4","NR4A1","GZMB"]:
    logger.info([g, g in kept])
logger.info('-' * 80)

DE_adata = DE_adata[DE_adata.obs['ontarget_effect_category'] == 'on-target KD', :].copy()
logger.info('After filtering for on-target KD, the following genes are present in the dataset:')
kept = DE_adata.obs["target_contrast_gene_name"].unique()
for g in ["TOX","PDCD1","HAVCR2","LAG3","TIGIT","PRDM1","BATF","IRF4","NR4A1","GZMB"]:
    logger.info([g, g in kept])
logger.info('-' * 80)

DE_adata = DE_adata[DE_adata.obs['target_baseMean'] > 10, :].copy()
logger.info('After filtering for target_baseMean > 10, the following genes are present in the dataset:')
kept = DE_adata.obs["target_contrast_gene_name"].unique()
for g in ["TOX","PDCD1","HAVCR2","LAG3","TIGIT","PRDM1","BATF","IRF4","NR4A1","GZMB"]:
    logger.info([g, g in kept])
logger.info('-' * 80)

DE_adata = DE_adata[DE_adata.obs['ontarget_effect_size'] < 0, :].copy()
logger.info('After filtering for ontarget_effect_size < 0, the following genes are present in the dataset:')
kept = DE_adata.obs["target_contrast_gene_name"].unique()
for g in ["TOX","PDCD1","HAVCR2","LAG3","TIGIT","PRDM1","BATF","IRF4","NR4A1","GZMB"]:
    logger.info([g, g in kept])
logger.info('-' * 80)

DE_adata = DE_adata[DE_adata.obs['culture_condition'] == path_str, :].copy()
logger.info(f'After filtering for culture_condition == {path_str}, the following genes are present in the dataset:')
kept = DE_adata.obs["target_contrast_gene_name"].unique()
for g in ["TOX","PDCD1","HAVCR2","LAG3","TIGIT","PRDM1","BATF","IRF4","NR4A1","GZMB"]:
    logger.info([g, g in kept])
logger.info('-' * 80)

logger.info(DE_adata.obs['ontarget_effect_size'].describe())
logger.info(DE_adata.obs['ontarget_significant'].value_counts())
logger.info(DE_adata.obs['ontarget_effect_category'].value_counts())
logger.info(DE_adata.obs[['target_baseMean', 'ontarget_effect_size']])

LFC_LAYER   = "log_fc"
TARGET_COL  = "target_contrast_gene_name"
VAR_NAMECOL = "gene_name"

lfc = DE_adata.layers[LFC_LAYER]
lfc = np.asarray(lfc.todense()) if hasattr(lfc, "todense") else np.asarray(lfc)

gene_to_col = {g: i for i, g in enumerate(DE_adata.var[VAR_NAMECOL].astype(str))}
rows = np.arange(DE_adata.n_obs)
cols = DE_adata.obs[TARGET_COL].astype(str).map(gene_to_col).to_numpy()

valid = ~pd.isna(cols)
cols_int = np.where(valid, cols, 0).astype(int)
ontarget_lfc = np.where(valid, lfc[rows, cols_int], np.nan)

out = DE_adata.obs[[TARGET_COL, "culture_condition"]].copy()
out["ontarget_log_fc"] = ontarget_lfc
out["pct_knockdown"] = (1 - 2.0**out["ontarget_log_fc"]) * 100
logger.info(out.sort_values("ontarget_log_fc").head(5000))
logger.info(out[out["pct_knockdown"] >= 90].shape)          # fixed: was nested logger.info(...)

DE_adata.obs["ontarget_log_fc"] = ontarget_lfc
DE_adata.obs["pct_knockdown"]   = (1 - 2.0**ontarget_lfc) * 100

for t in [50, 60, 70, 80, 90, 95]:
    n = ((DE_adata.obs["pct_knockdown"] > t) & DE_adata.obs["ontarget_significant"].astype(bool)).sum()
    logger.info(f">{t}%: {n}")

# v2: keep every row here. The two arms apply their own knockdown gates below, so
# filtering in place would make the priority gate unreachable.
mask = DE_adata.obs["pct_knockdown"] > BG_GATE_KD
mask = mask.fillna(False)
DE_bg = DE_adata[mask.values].copy()
pri_mask = ((DE_adata.obs["pct_knockdown"] > PRI_GATE_KD)
            & (DE_adata.obs["target_baseMean"] > PRI_GATE_BASEMEAN)).fillna(False)
DE_pri = DE_adata[pri_mask.values].copy()
logger.info(f"v2 pools -- background (bm>{BG_GATE_BASEMEAN}, kd>{BG_GATE_KD}): "
            f"{DE_bg.obs['target_contrast_gene_name'].nunique()} genes; "
            f"priority-eligible (bm>{PRI_GATE_BASEMEAN}, kd>{PRI_GATE_KD}): "
            f"{DE_pri.obs['target_contrast_gene_name'].nunique()} genes")
DE_adata = DE_bg
logger.info(DE_adata.shape)
logger.info(DE_adata.obs["culture_condition"].value_counts())
logger.info(DE_adata.obs["target_contrast_gene_name"].value_counts())

logger.info('-' * 80)
logger.info('After filtering for pct_knockdown > 75, the following genes are present in the dataset:')
kept = DE_adata.obs["target_contrast_gene_name"].unique()
for g in ["TOX","PDCD1","HAVCR2","LAG3","TIGIT","PRDM1","BATF","IRF4","NR4A1","GZMB"]:
    logger.info([g, g in kept])
reg_genes = [g for g in ["TOX","PDCD1","HAVCR2","LAG3","TIGIT","PRDM1","BATF","IRF4","NR4A1","GZMB"] if g in kept]

logger.info(DE_adata.obs["n_total_genes_category"].value_counts())
high_effect_perts = DE_adata.obs[DE_adata.obs["n_total_genes_category"] == ">10 DE genes"]["target_contrast_gene_name"].unique().tolist()
medium_effect_perts = DE_adata.obs[DE_adata.obs["n_total_genes_category"] == "2-10 DE genes"]["target_contrast_gene_name"].unique().tolist()
low_effect_perts = DE_adata.obs[DE_adata.obs["n_total_genes_category"] == "1 DE gene"]["target_contrast_gene_name"].unique().tolist()
logger.info(f"High effect perturbations: {high_effect_perts}")
logger.info(f"Medium effect perturbations: {medium_effect_perts}")
logger.info(f"Low effect perturbations: {low_effect_perts}")

# ---------------------------------------------------------------------------
# v2 SELECTION: two arms.
#   priority   -- every curated signature-relevant KO that clears the loose gate
#   background -- stratified random draw, as v1, from genes NOT already in priority
# v1 drew 250 perturbations at random within effect tiers and so contained only ~6 of
# the 62 genes the ranking is scored on; the other 52 had no ground truth at all.
# ---------------------------------------------------------------------------
PRIORITY_MAP = all_priority_genes()
pri_pool = set(DE_pri.obs["target_contrast_gene_name"].astype(str))
priority_perts = sorted(set(PRIORITY_MAP) & pri_pool) if INCLUDE_PRIORITY else []
logger.info(f"PRIORITY arm: {len(priority_perts)}/{len(PRIORITY_MAP)} curated genes eligible "
            f"in {path_str}")
for sig, genes in SIGNATURE_SETS.items():
    got = sorted(set(genes) & set(priority_perts))
    missing = sorted(set(genes) - set(priority_perts))
    logger.info(f"  {sig:14s} {len(got):3d}/{len(genes):3d} -> {got}")
    logger.info(f"  {'':14s} unavailable: {missing}")

rng = np.random.default_rng(SEED)
# exclude priority genes from the background draw so the tier counts mean what they say
hi = [g for g in high_effect_perts   if g not in priority_perts]
me = [g for g in medium_effect_perts if g not in priority_perts]
lo = [g for g in low_effect_perts    if g not in priority_perts]
background_perts = rng.choice(hi, size=min(N_HIGH, len(hi)), replace=False).tolist()
background_perts += rng.choice(me, size=min(N_MED, len(me)), replace=False).tolist()
background_perts += rng.choice(lo, size=min(N_LOW, len(lo)), replace=False).tolist()
background_perts = sorted(set(background_perts))
logger.info(f"BACKGROUND arm: {len(background_perts)} genes "
            f"(tiers {N_HIGH}/{N_MED}/{N_LOW} from pools {len(hi)}/{len(me)}/{len(lo)})")

ARM = {g: "priority" for g in priority_perts}
for g in background_perts:
    ARM.setdefault(g, "background")
# ---------------------------------------------------------------------------------------
# v3: EXCLUDE the candidates the plan marks "external".
#
# v2 stratified on selection arm and effect tier -- taxonomies the expected-direction
# CLASSES cut across -- so class membership was never controlled, and 0 of 7 chromatin
# candidates landed in training while exhaustion_tf got none in test.
#
# v3 fixes that with an explicit per-class 40/10/50 plan (make_candidate_plan_v3.py):
#   40% train, 10% val+test, 50% EXTERNAL.
# "External" means the gene is kept OUT OF THE DATASET entirely, so the model never sees it
# in any form. That is the only genuinely zero-shot group; a gene merely held out of the
# training split is still in the h5ad and still shapes normalisation and HVG selection.
# Dropping them therefore has to happen HERE, in the filter, not in the split generator.
PLAN_CSV = os.environ.get("CANDIDATE_PLAN", str(DATA_DIR / "candidate_plan_v3.csv"))
EXTERNAL = set()
if os.path.exists(PLAN_CSV):
    import csv as _csv
    with open(PLAN_CSV) as _fh:
        _rows = list(_csv.DictReader(_fh))
    EXTERNAL = {r["gene"] for r in _rows if r["role"] == "external"}
    _keep = {r["gene"] for r in _rows if r["role"] in ("train", "valtest")}
    logger.info(f"candidate plan {PLAN_CSV}: {len(_keep)} candidates kept in-dataset, "
                f"{len(EXTERNAL)} held EXTERNAL (excluded from the h5ad)")
    _missing = sorted(_keep - set(priority_perts))
    if _missing:
        logger.warning(f"{len(_missing)} planned in-dataset candidates are NOT "
                       f"priority-eligible and will be absent: {_missing}")
else:
    logger.warning(f"no candidate plan at {PLAN_CSV}; v3 degenerates to v2 behaviour")

selected_perts = sorted(set(priority_perts) | set(background_perts) | set(reg_genes))
_before = len(selected_perts)
selected_perts = [g for g in selected_perts if g not in EXTERNAL]
logger.info(f"v3 external exclusion: {_before} -> {len(selected_perts)} perturbations "
            f"({_before - len(selected_perts)} candidates removed as external)")
for g in reg_genes:
    ARM.setdefault(g, "priority")
logger.info(f"v2 total selected: {len(selected_perts)} "
            f"({len(priority_perts)} priority + {len(background_perts)} background"
            f" + {len(set(reg_genes)-set(priority_perts)-set(background_perts))} legacy reg_genes)")
logger.info(f"Selected perturbations for downstream analysis: {selected_perts}")
logger.info(f"Total selected perturbations: {len(selected_perts)}")

selected_set = set(map(str, selected_perts))

# v2: DRY_RUN=1 stops here, after selection and before the multi-hour donor reads.
# Use it to check the arms and the per-signature coverage without touching the
# 130-160 GB assigned_guide files.
if os.environ.get("DRY_RUN", "0") == "1":
    logger.info("=" * 78)
    logger.info(f"DRY RUN [{path_str}] -- selection only, no cell files read")
    logger.info("=" * 78)
    _arms = pd.Series([ARM.get(g, "unknown") for g in selected_perts]).value_counts()
    logger.info(f"arms:\n{_arms.to_string()}")
    _sig = pd.Series([PRIORITY_MAP.get(g, ("none", "none"))[0] for g in selected_perts]).value_counts()
    logger.info(f"signature groups:\n{_sig.to_string()}")
    _dir = pd.Series([PRIORITY_MAP.get(g, ("none", "none"))[1] for g in selected_perts]).value_counts()
    logger.info(f"expected directions:\n{_dir.to_string()}")
    logger.info(f"TOTAL perturbations that would be extracted: {len(selected_perts)}")
    logger.info(f"would write : {OUT_PATH}")
    logger.info(f"scratch dir : {TMP_DIR}")
    logger.info(f"v1 files untouched: "
                f"{sorted(str(p.name) for p in V1_PATHS if p.exists())}")
    logger.info(f"output exists already? {os.path.exists(OUT_PATH)}")
    sys.exit(0)

# ============================================================
# CELL FILES: low-memory raw-CSR slab reader
#   - reads X's data/indices/indptr directly (never builds the full matrix)
#   - one large contiguous read per SLAB -> sequential I/O, no thrash
#   - keeps only selected perturbations (+ capped NTC controls)
# ============================================================
def resolve_symbol_col(var):
    """Return the var column holding gene symbols (explicit override, else first candidate present)."""
    if VAR_SYMBOL_COL and VAR_SYMBOL_COL in var.columns:
        return VAR_SYMBOL_COL
    for c in VAR_SYMBOL_CANDIDATES:
        if c in var.columns:
            return c
    return None


def set_symbol_index(var, log=False):
    """Set gene SYMBOLS as the var index (what scGPT expects), preserving the original
    index (e.g. Ensembl IDs) as a column so nothing is lost. Duplicate symbols are made
    unique deterministically (identical across donors, so the inner-join merge still aligns)."""
    var = var.copy()
    sym_col = resolve_symbol_col(var)
    if sym_col is None:
        if log:
            logger.info(f"[var] no symbol column found among {VAR_SYMBOL_CANDIDATES}; "
                        f"leaving existing var index (name={var.index.name}). "
                        f"If the index is already symbols this is fine; otherwise set VAR_SYMBOL_COL.")
        var.index = make_index_unique(pd.Index(var.index.astype(str)))
        return var

    # preserve the current index (likely Ensembl IDs) as a column before overwriting it
    id_name = var.index.name if var.index.name else "gene_ids"
    if id_name not in var.columns:
        var[id_name] = var.index.astype(str)

    symbols = var[sym_col].astype(str)
    n_missing = int((symbols.isin(["", "nan", "None", "NA"]) | symbols.isna()).sum())
    n_dup = int(symbols.duplicated().sum())
    var.index = make_index_unique(pd.Index(symbols.values))
    var.index.name = sym_col
    if log:
        logger.info(f"[var] set index to gene symbols from '{sym_col}' "
                    f"(preserved original IDs in column '{id_name}'); "
                    f"{n_dup} duplicate symbols de-duplicated, {n_missing} missing/empty symbols")
    return var


def preflight(path):
    """Log structure of one cell file so CSR/pert_col/NTC label can be verified before the long run."""
    with h5py.File(str(path), "r") as f:
        xg = f[COUNTS_KEY] if COUNTS_KEY == "X" else f["layers"][COUNTS_KEY]
        logger.info(f"[preflight] file: {os.path.basename(str(path))}")
        logger.info(f"[preflight] {COUNTS_KEY} encoding: {xg.attrs.get('encoding-type')}, "
                    f"shape: {xg.attrs.get('shape')}")
        logger.info(f"[preflight] top-level keys: {list(f.keys())}")
        if 'layers' in f:
            logger.info(f"[preflight] layers: {list(f['layers'].keys())}")
        obs_keys = list(f['obs'].keys())
        logger.info(f"[preflight] obs cols: {obs_keys[:40]}")
        logger.info(f"[preflight] PERT_COL '{PERT_COL}' present: {PERT_COL in obs_keys}")
        logger.info(f"[preflight] LOWQ_COL '{LOWQ_COL}' present: {LOWQ_COL in obs_keys}")
        if LOWQ_COL in obs_keys:
            lq = np.asarray(read_elem(f['obs'][LOWQ_COL])).astype(bool)
            logger.info(f"[preflight] low-quality fraction: {lq.mean():.3f}")
        var_pf = read_elem(f['var'])
        logger.info(f"[preflight] var index name: {var_pf.index.name}; "
                    f"first 5 index vals: {list(var_pf.index[:5].astype(str))}")
        logger.info(f"[preflight] var columns: {list(var_pf.columns)}")
        sym_col = resolve_symbol_col(var_pf)
        logger.info(f"[preflight] symbol column resolved to: {sym_col}")
        if sym_col:
            logger.info(f"[preflight] first 5 symbols from '{sym_col}': "
                        f"{list(var_pf[sym_col].astype(str)[:5])}")
        pert = read_elem(f['obs'][PERT_COL]) if PERT_COL in obs_keys else None
    if pert is not None:
        vc = pd.Series(pert).astype(str).value_counts()
        logger.info(f"[preflight] top perturbation labels:\n{vc.head(20)}")
        logger.info(f"[preflight] NTC_LABEL '{NTC_LABEL}' present: {NTC_LABEL in set(vc.index)}")
        n_match = pd.Series(pert).astype(str).isin(selected_set).sum()
        logger.info(f"[preflight] cells matching selected perts: {n_match}")


def load_selected_lowmem(path, selected, pert_col=PERT_COL, slab=SLAB,
                         counts_key=COUNTS_KEY, include_ntc=INCLUDE_NTC,
                         ntc_label=NTC_LABEL, ntc_cap=NTC_CAP, seed=SEED,
                         cells_per_pert=MIN_CELLS, lowq_col=LOWQ_COL):
    path = str(path)
    with h5py.File(path, "r") as f:
        Xg = f[counts_key] if counts_key == "X" else f["layers"][counts_key]
        enc = Xg.attrs.get("encoding-type")
        if enc != "csr_matrix":
            raise ValueError(f"{path}: {counts_key} is '{enc}', not csr_matrix. "
                             f"Row selection needs CSR -- tell me and I'll flip the logic for CSC.")

        obs = read_elem(f["obs"])
        var = read_elem(f["var"])
        var = set_symbol_index(var)                    # gene symbols -> var index (IDs preserved as a column)
        n = obs.shape[0]
        pvals = obs[pert_col].astype(str).values

        # 1) low-quality filter FIRST, before any sampling
        if lowq_col in obs.columns:
            hq = ~obs[lowq_col].to_numpy().astype(bool)
        else:
            logger.info(f"  WARNING: '{lowq_col}' not in obs -- skipping low-quality filter")
            hq = np.ones(n, dtype=bool)
        logger.info(f"  {os.path.basename(path)}: {int((~hq).sum())} / {n} low-quality cells excluded")

        # 2) per-perturbation: from high-quality cells only, randomly keep up to cells_per_pert.
        #    Shuffle once, then take head(cap) per group == random subsample per perturbation.
        sel_mask = np.isin(pvals, list(selected)) & hq
        rows_all = np.where(sel_mask)[0]
        if rows_all.size:
            sdf = pd.DataFrame({"pert": pvals[rows_all], "row": rows_all})
            keep_pert = (sdf.sample(frac=1, random_state=seed)
                            .groupby("pert", sort=False)
                            .head(cells_per_pert)["row"].to_numpy())
        else:
            keep_pert = np.array([], dtype=int)

        # 3) NTC controls: high-quality, capped per donor at ntc_cap (kept separate from the per-pert cap)
        keep = keep_pert
        if include_ntc:
            ntc_idx = np.where((pvals == ntc_label) & hq)[0]
            if ntc_cap and ntc_idx.size > ntc_cap:
                ntc_idx = np.random.default_rng(seed).choice(ntc_idx, size=ntc_cap, replace=False)
            keep = np.concatenate([keep, ntc_idx])
        keep = np.sort(keep)

        n_ntc = int((pvals[keep] == ntc_label).sum()) if include_ntc else 0
        n_perts_kept = pd.unique(pvals[keep_pert]).size if keep_pert.size else 0
        logger.info(f"  {os.path.basename(path)}: {keep.size} cells kept "
                    f"({keep.size - n_ntc} perturbed across {n_perts_kept} perts "
                    f"@ <={cells_per_pert}/pert, {n_ntc} NTC)")
        if keep.size == 0:
            return None

        indptr = Xg["indptr"][:]                       # small (n+1 ints), always fits
        ncols = int(var.shape[0])
        data_ds, ind_ds = Xg["data"], Xg["indices"]

        parts, running = [], 0
        for start in range(0, n, slab):
            stop = min(start + slab, n)
            lk = keep[(keep >= start) & (keep < stop)]
            if lk.size == 0:
                continue
            s0, s1 = int(indptr[start]), int(indptr[stop])
            data_slab = data_ds[s0:s1]                 # one big sequential read
            ind_slab  = ind_ds[s0:s1]
            lp = indptr[start:stop + 1] - s0
            slab_csr = sp.csr_matrix((data_slab, ind_slab, lp), shape=(stop - start, ncols))
            parts.append(slab_csr[lk - start].copy())
            running += lk.size
            del data_slab, ind_slab, slab_csr
            gc.collect()
            logger.info(f"    rows {start}-{stop}: kept {lk.size} (running total {running})")

        Xsub = sp.vstack(parts, format="csr")

    sub = ad.AnnData(X=Xsub, obs=obs.iloc[keep].copy(), var=var)
    del parts
    gc.collect()
    return sub


def census_hq_counts(paths, selected, pert_col=PERT_COL, lowq_col=LOWQ_COL, ntc_label=NTC_LABEL):
    """Cheap pass: read ONLY obs (never X) from each file and tally high-quality cells
    per perturbation, per donor and in total. Used to apply the global cell-count floor
    before any heavy CSR reads."""
    per_donor = {}
    keep_labels = list(selected) + [ntc_label]
    for name, path in paths.items():
        donor = name.split("_")[0]
        with h5py.File(str(path), "r") as f:
            pv = np.asarray(read_elem(f["obs"][pert_col])).astype(str)
            if lowq_col in f["obs"]:
                lq = np.asarray(read_elem(f["obs"][lowq_col])).astype(bool)
            else:
                lq = np.zeros(pv.size, dtype=bool)
        s = pd.Series(pv[~lq])
        per_donor[donor] = s[s.isin(keep_labels)].value_counts()
        logger.info(f"  census {donor}: read obs only ({pv.size} cells, {int((~lq).sum())} HQ)")
    total = pd.concat(per_donor.values(), axis=1).fillna(0).sum(axis=1).astype(int)
    return per_donor, total


logger.info("=" * 78)
logger.info(f"v2 OUTPUT  : {OUT_PATH}")
logger.info(f"v2 SCRATCH : {TMP_DIR}")
logger.info(f"v1 files that will NOT be touched: "
            f"{sorted(str(p.name) for p in V1_PATHS if p.exists())}")
logger.info("=" * 78)

# one-time structure check on the first file BEFORE committing hours of compute
preflight(next(iter(PATHS.values())))

# ---- census + minimum-cell floor (reads obs only, no X) --------------------
logger.info("Running HQ-cell census across donors (obs only) ...")
census_per_donor, census_total = census_hq_counts(PATHS, selected_set)
pert_totals = census_total.drop(NTC_LABEL, errors="ignore").sort_values()

logger.info("Per-perturbation total HQ-cell count quantiles (choose MIN_CELLS_FLOOR from these):")
logger.info(pert_totals.quantile([.1, .25, .5, .75, .9]).round(1).to_string())

passing = pert_totals[pert_totals >= MIN_CELLS_FLOOR].index.tolist()
failing = pert_totals[pert_totals < MIN_CELLS_FLOOR]
logger.info(f"Floor = {MIN_CELLS_FLOOR} total HQ cells: {len(passing)} perts pass, "
            f"{len(failing)} below floor")
if len(failing):
    logger.info(f"Below-floor perts (total HQ cells):\n{failing.to_string()}")

# surface priority regulators explicitly -- do not let one drop out silently
_dropped_priority = [g for g in priority_perts
                     if int(census_total.get(g, 0)) < MIN_CELLS_FLOOR]
logger.info(f"PRIORITY genes below the {MIN_CELLS_FLOOR}-cell floor "
            f"({len(_dropped_priority)}/{len(priority_perts)}): {_dropped_priority}")
for g in priority_perts:
    tot = int(census_total.get(g, 0))
    logger.info(f"  priority {g} [{PRIORITY_MAP.get(g,('?','?'))[0]}"
                f"/{PRIORITY_MAP.get(g,('?','?'))[1]}]: {tot} HQ cells -> "
                f"{'PASS' if tot >= MIN_CELLS_FLOOR else 'DROPPED'}")
for g in reg_genes:
    tot = int(census_total.get(g, 0))
    status = "PASS" if g in passing else ("BELOW FLOOR" if tot > 0 else "ABSENT")
    logger.info(f"  regulator {g}: {tot} total HQ cells -> {status}")

below_floor_set = set(failing.index)
if DROP_BELOW_FLOOR:
    selected_set = set(passing)                    # heavy reads skip below-floor perts entirely
    below_floor_set = set()                        # nothing left to flag
    logger.info(f"Dropping below-floor perts; {len(selected_set)} perturbations remain")
else:
    logger.info(f"Keeping below-floor perts but flagging them in obs['below_floor']")
# ---------------------------------------------------------------------------

# process donors one at a time; write each subset to a temp file to bound peak memory
donor_tmp = {}
for name, path in PATHS.items():
    donor = name.split("_")[0]                         # D1..D4
    logger.info(f"Loading {donor} ...")
    sub = load_selected_lowmem(path, selected_set)
    if sub is None or sub.n_obs == 0:
        logger.info(f"  WARNING: no cells matched in {donor} -- check label format before trusting this")
        continue
    sub.obs["donor"] = donor
    if below_floor_set:                                # only when flagging (not dropping)
        sub.obs["below_floor"] = sub.obs[PERT_COL].astype(str).isin(below_floor_set)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tf = TMP_DIR / f"_tmp_{donor}_selected.h5ad"
    sub.write_h5ad(tf)
    donor_tmp[donor] = str(tf)
    logger.info(f"  {donor}: wrote {sub.n_obs} cells x {sub.n_vars} genes -> {tf}")
    del sub
    gc.collect()

# merge per-donor subsets. Try on-disk concat (keeps RAM low); fall back to in-memory.
tmp_files = list(donor_tmp.values())
merged = None
wrote = False
gc.collect()
if os.path.exists(OUT_PATH):
    if os.environ.get("OVERWRITE", "0") != "1":
        raise SystemExit(f"REFUSING TO OVERWRITE existing {OUT_PATH} "
                         f"({os.path.getsize(OUT_PATH)/1e9:.1f} GB). "
                         f"Set OVERWRITE=1 or change OUT_TAG.")
    logger.info(f"OVERWRITE=1: removing existing {OUT_PATH}")
    os.remove(OUT_PATH)
subs = {d: ad.read_h5ad(p) for d, p in donor_tmp.items()}
merged = ad.concat(subs, axis=0, join="inner", label="donor", index_unique="-")
# v2 provenance: which arm each cell's perturbation came from, and the prior
# expectation. Carried into obs so downstream scoring can split on it without
# re-deriving the lists -- and so a priority gene can never be mistaken for background.
_pv = merged.obs[PERT_COL].astype(str)
merged.obs["selection_arm"] = _pv.map(lambda g: ARM.get(g, "ntc" if g == NTC_LABEL else "unknown"))
merged.obs["signature_group"] = _pv.map(lambda g: PRIORITY_MAP.get(g, ("none", "none"))[0])
merged.obs["expected_direction"] = _pv.map(lambda g: PRIORITY_MAP.get(g, ("none", "none"))[1])
logger.info(f"selection_arm counts:\n{merged.obs['selection_arm'].value_counts().to_string()}")
logger.info(f"signature_group counts:\n{merged.obs['signature_group'].value_counts().to_string()}")
for c in merged.obs.select_dtypes("category"):
    merged.obs[c] = merged.obs[c].cat.remove_unused_categories()
merged.write_h5ad(OUT_PATH)
wrote = True
logger.info(f"merged: {merged.shape}")
del subs; gc.collect()

# report + cleanup
check = merged if merged is not None else ad.read_h5ad(OUT_PATH, backed="r")
logger.info(f"final donor counts:\n{check.obs['donor'].value_counts()}")
logger.info(f"{check.obs[PERT_COL].nunique()} unique perturbations retained")
logger.info(f"[var] output var index name: {check.var.index.name}; "
            f"first 10 var_names: {list(check.var_names[:10])}")
logger.info(f"[obs] output obs index name: {check.obs.index.name}; "
            f"first 10 obs_names: {list(check.obs_names[:10])}")
logger.info(f"[var] output var columns (originals preserved): {list(check.var.columns)}")
logger.info(f"[obs] output obs columns (originals preserved): {list(check.obs.columns)}")
logger.info(f"wrote {OUT_PATH}")

for p in tmp_files:
    try:
        os.remove(p)
    except OSError:
        pass