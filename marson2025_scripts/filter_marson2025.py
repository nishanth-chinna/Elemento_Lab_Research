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
# CAP per donor, not a minimum: .head(N) per pert, keeps all if fewer. Excludes nothing.
MIN_CELLS       = int(os.environ.get("MAX_CELLS_PER_PERT", os.environ.get("MIN_CELLS", 500)))
MAX_CELLS_PER_PERT = MIN_CELLS   # alias, so either name can be used downstream
MIN_CELLS_FLOOR = int(os.environ.get("MIN_CELLS_FLOOR", 100))  # drop perts below this many HQ cells TOTAL across donors
# This is the gate that DROPS perturbations. Use 30 for PIE (its own min_cells is 30).
DROP_BELOW_FLOOR = True                    # True = drop below-floor perts; False = keep but flag obs['below_floor']
NTC_CAP         = int(os.environ.get("NTC_CAP", 8000))   # max NTC cells kept PER DONOR
# Per donor. ~70k HQ NTC exist per donor; 0 means no cap.
LOWQ_COL        = 'low_quality'            # boolean obs col; True = low-quality cell to drop

# Gene symbols for the var index of the OUTPUT (scGPT expects symbols as var_names).
# None = auto-detect from the candidates below; set explicitly to override.
VAR_SYMBOL_COL        = None
VAR_SYMBOL_CANDIDATES = ['gene_name', 'gene_names', 'gene_symbols', 'gene_symbol',
                         'feature_name', 'symbol', 'symbols']

# Stratified sampling of perturbations by effect size tier.
#
# Drawn from obs["n_total_genes_category"]. These caps, not the kd gate, bound dataset size.
N_HIGH          = int(os.environ.get("N_HIGH", 125))
N_MED           = int(os.environ.get("N_MED", 100))
N_LOW           = int(os.environ.get("N_LOW", 25))

# On-target knockdown gate, as a percentage. Was hardcoded at 75.
#
# Lowered to 50 because knockdown DEPTH turned out not to predict whether a perturbation
# does anything: among rows passing baseMean>10 and on-target KD, 95-100% knockdown gives
# 9.6% with n_DE>=100 while 70-85% knockdown gives 14.4% -- essentially flat, and slightly
# non-monotonic. Meanwhile a 75% gate discards 23.6% of otherwise-valid perturbations.
#
# Note the gate is nearly redundant with the `on-target KD` filter above it, which is
# exactly `ontarget_significant` (adj_p < 0.10 on the target gene's own DE test; the two
# columns agree row-for-row). After baseMean>10 + on-target KD the knockdown median is
# already 84.7%, and a >50 gate removes 8.4% of rows where >20 would remove 0.2%. So this
# is a conservatism dial, not a validity check -- validity is `on-target KD`.
KD_GATE = float(os.environ.get("KD_GATE", 50))

# Cell-file reading (the 130-160 GB assigned_guide files)
SLAB            = 200_000                  # rows per contiguous CSR read; lower if a slab's nnz is too big
COUNTS_KEY      = "X"                      # where counts live: "X" or a layer name like "counts"
INCLUDE_NTC     = True                     # keep (capped) NTC controls -- required to train a pert model
SEED            = 0

# CONDITION is env-settable so the three conditions can be built without editing this file.
# preprocess_marson2025.py already takes --condition, so keeping this hardcoded was the
# only reason the filter stage needed hand-editing per run.
data_name = os.environ.get("CONDITION", "stim48hr").strip()
if data_name not in ("rest", "stim8hr", "stim48hr"):
    raise SystemExit(f"CONDITION must be rest|stim8hr|stim48hr, got {data_name!r}")
path_str = data_name[0].upper() + data_name[1:]  # capitalize first letter for donor file names
DATA_DIR  = Path('../../data/marson2025_data/')
# OUT_TAG keeps a rerun from destroying an earlier dataset. Line ~449 DELETES OUT_PATH
# before writing, so without a tag, rerunning at a different KD_GATE would silently
# replace the existing {data_name}_selected_perts.h5ad. The tag defaults to the gate
# value, so the original 75% file and this 50% one coexist; set OUT_TAG="" deliberately
# to overwrite.
OUT_TAG   = os.environ.get("OUT_TAG", f"_kd{int(KD_GATE)}")
OUT_PATH  = DATA_DIR / f"{data_name}_selected_perts{OUT_TAG}.h5ad"
JOB_ID    = os.environ.get("SLURM_JOB_ID", "local")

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

_cat_before = DE_adata.obs['ontarget_effect_category'].value_counts()
_nde_zero = int((DE_adata.obs['n_total_de_genes'] == 0).sum())
_n_before = DE_adata.n_obs
DE_adata = DE_adata[DE_adata.obs['ontarget_effect_category'] == 'on-target KD', :].copy()
# Also removes 'putative off-target' and every n_DE==0 row; hence no separate n_DE gate.
logger.info(f"GATE 1  ontarget_effect_category == 'on-target KD': {_n_before} -> {DE_adata.n_obs} rows")
for _c in ("putative off-target", "no on-target KD"):
    logger.info(f"   also excludes category {_c!r}: {int(_cat_before.get(_c, 0))} rows")
logger.info(f"   also excludes every n_DE == 0 row ({_nde_zero} of them, the 'no effect' tier),")
logger.info( "   which is why no explicit n_DE filter is applied later")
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

# ontarget_effect_size is a Z-SCORE; the true sign is enforced by the pct_knockdown gate.
_z = DE_adata.obs["ontarget_effect_size"].to_numpy(dtype=float)
_ok = np.isfinite(_z) & np.isfinite(ontarget_lfc)
_disagree = int(np.sum(_ok & ((_z < 0) != (ontarget_lfc < 0))))
logger.info(f"AUDIT gate 3 used ontarget_effect_size, which is a Z-SCORE not a log2FC.")
logger.info(f"   sign(z) vs sign(true log_fc): {_disagree} of {int(_ok.sum())} comparable rows disagree")
logger.info(f"   the true sign is enforced by the pct_knockdown gate, so this is reporting only")

for t in [50, 60, 70, 80, 90, 95]:
    n = ((DE_adata.obs["pct_knockdown"] > t) & DE_adata.obs["ontarget_significant"].astype(bool)).sum()
    logger.info(f">{t}%: {n}")

mask = DE_adata.obs["pct_knockdown"] > KD_GATE
mask = mask.fillna(False)
_n_before = DE_adata.n_obs
DE_adata = DE_adata[mask.values].copy()
logger.info(f"GATE 5  pct_knockdown > {KD_GATE:g} (true knockdown, from layers/log_fc): "
            f"{_n_before} -> {DE_adata.n_obs} rows")

# Drop known-bad labels before the tier draw. ZZEF1 is a fill value and passes every gate.
DROP_PERTS = [g for g in os.environ.get("DROP_PERTS", "ZZEF1").split(",") if g.strip()]
DROP_PERTS = [g.strip() for g in DROP_PERTS]
if DROP_PERTS:
    _before = DE_adata.n_obs
    _hit = DE_adata.obs["target_contrast_gene_name"].astype(str).isin(DROP_PERTS)
    DE_adata = DE_adata[~_hit.values].copy()
    logger.info(f"DROP_PERTS {DROP_PERTS}: removed {_before - DE_adata.n_obs} rows")
logger.info(DE_adata.shape)
logger.info(DE_adata.obs["culture_condition"].value_counts())
logger.info(DE_adata.obs["target_contrast_gene_name"].value_counts())

logger.info('-' * 80)
# Accurate heading: DROP_PERTS has also run by this point, so this is not "after the
# pct_knockdown filter" but after every perturbation-level gate.
logger.info('After ALL perturbation-level gates (1-6), the following genes are present:')
kept = DE_adata.obs["target_contrast_gene_name"].unique()
for g in ["TOX","PDCD1","HAVCR2","LAG3","TIGIT","PRDM1","BATF","IRF4","NR4A1","GZMB"]:
    logger.info([g, g in kept])
# Bypasses the tier draw only, never a gate (`if g in kept`). REG_GENES="" for a pure draw.
# Exhaustion panel; only LAG3/PDCD1/CTLA4/HAVCR2 can actually pass the gates.
_REG_DEFAULT = "LAG3,PDCD1,CTLA4,HAVCR2,TIGIT,TOX,LAYN,CXCL13"
_reg_requested = [g.strip() for g in os.environ.get("REG_GENES", _REG_DEFAULT).split(",") if g.strip()]
reg_genes = [g for g in _reg_requested if g in kept]
logger.info(f"REG_GENES requested {len(_reg_requested)}, surviving gates 1-6: {sorted(reg_genes)}")
logger.info(f"   blocked by gates (NOT force-added): {sorted(set(_reg_requested) - set(reg_genes))}")

logger.info(DE_adata.obs["n_total_genes_category"].value_counts())
high_effect_perts = DE_adata.obs[DE_adata.obs["n_total_genes_category"] == ">10 DE genes"]["target_contrast_gene_name"].unique().tolist()
medium_effect_perts = DE_adata.obs[DE_adata.obs["n_total_genes_category"] == "2-10 DE genes"]["target_contrast_gene_name"].unique().tolist()
low_effect_perts = DE_adata.obs[DE_adata.obs["n_total_genes_category"] == "1 DE gene"]["target_contrast_gene_name"].unique().tolist()
logger.info(f"High effect perturbations: {high_effect_perts}")
logger.info(f"Medium effect perturbations: {medium_effect_perts}")
logger.info(f"Low effect perturbations: {low_effect_perts}")

rng = np.random.default_rng(SEED)
selected_perts = rng.choice(high_effect_perts, size=min(N_HIGH, len(high_effect_perts)), replace=False).tolist()
selected_perts += rng.choice(medium_effect_perts, size=min(N_MED, len(medium_effect_perts)), replace=False).tolist()
selected_perts += rng.choice(low_effect_perts, size=min(N_LOW, len(low_effect_perts)), replace=False).tolist()
_drawn = set(selected_perts)
selected_perts = list(_drawn | set(reg_genes))
_injected = sorted(set(reg_genes) - _drawn)
logger.info(f"REG_GENES actually INJECTED (drawn={len(_drawn)}): {_injected}")
logger.info( "   these would have been missed by the random draw; the rest were already in it,")
logger.info( "   so the dataset is the tier draw PLUS exactly these genes, not a pure random sample")
logger.info(f"Selected perturbations for downstream analysis: {selected_perts}")
logger.info(f"Total selected perturbations: {len(selected_perts)}")

selected_set = set(map(str, selected_perts))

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
    # Must stay unique per run; keyed on donor alone, concurrent jobs clobber each other.
    tf = DATA_DIR / f"_tmp_{data_name}{OUT_TAG}_{JOB_ID}_{donor}_selected.h5ad"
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
    os.remove(OUT_PATH)
subs = {d: ad.read_h5ad(p) for d, p in donor_tmp.items()}
merged = ad.concat(subs, axis=0, join="inner", label="donor", index_unique="-")
# The PIE context column; pie prep requires it to merge conditions into one dataset.
merged.obs["condition"] = pd.Categorical([data_name] * merged.n_obs)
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