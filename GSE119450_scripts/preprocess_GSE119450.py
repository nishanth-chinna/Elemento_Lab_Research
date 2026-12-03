print('Started')

import argparse
import json
import os
import sys

# Run-specific parameters, passed on the command line so one submit script drives the grid.
#   python preprocess_GSE119450.py                  # all three subsets
#   python preprocess_GSE119450.py --condition stim # just one
#
# The three subsets come from the same four samples (2 donors x stim/nostim):
#   nostim  D1N + D2N
#   stim    D1S + D2S
#   full    all four, stimulated and unstimulated pooled
ap = argparse.ArgumentParser(description="Preprocess GSE119450 into GEARS-ready h5ad files.")
ap.add_argument("--condition", default=None, choices=["full", "stim", "nostim"],
                help="process a single subset. Omit to process all three.")
args = ap.parse_args()

import time
import copy
from pathlib import Path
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
print(sys.path)

import scanpy as sc
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_matrix
import anndata as ad
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scgpt.utils import set_seed
from gears import PertData

n_hvg = 5000

# Explicit paths rather than os.chdir, so the script can be run from anywhere and the
# outputs cannot land in whatever directory it happened to start in.
DATA_DIR = Path(__file__).resolve().parent / "../../data/GSE119450/GSE119450_data"
DATA_DIR = DATA_DIR.resolve()
# GEARS keeps its datasets one level up from the raw files, and lowercases the name it is
# given, so "GSE119450_nostim" lands at data/GSE119450/gse119450_nostim.
GEARS_ROOT = str((Path(__file__).resolve().parent / "../../data/GSE119450").resolve())
GEARS_DATASET = {"full": "GSE119450", "stim": "GSE119450_stim", "nostim": "GSE119450_nostim"}

# =============================================================================
# SIGNATURE GENE LISTS
# =============================================================================
# Cytotoxicity and exhaustion are unchanged from the original script. CD8 has no Treg
# compartment and the mem/eff split matters less here than for CD4, so those two panels are
# deliberately absent.
#
# Two "favourable state" panels are added, giving two contrasts to compare:
#   naive_cm    classical naive / central memory. Comparable to the CD4 panel, but naive
#               cells are scarce in tumours, so it is the weaker read on a TIL.
#   stem_like   the TCF7+SLAMF6+ progenitor-exhausted pool, which is what actually responds
#               to checkpoint blockade in CD8 (Im 2016, Siddiqui 2019, Miller 2019). For
#               "drivers of exhaustion reversal" this is the more on-target contrast.
# TCF7 sits in both by design: it defines the naive program and the stem-like one. LTB was
# dropped from the CD4 naive panel here, being lymphoid-tissue associated rather than a
# CD8 state marker. 26 signature genes in total.
cytotoxicity_signature = [
    "PRF1",
    "GNLY",
    "NKG7",
    "GZMB",
    "GZMH",
    "CTSW",
    "CST7",
]
exhaustion_signature = [
    "PDCD1",
    "HAVCR2",
    "LAG3",
    "TIGIT",
    "CTLA4",
    "ENTPD1",
    "TOX",
    "CXCL13",
    "LAYN",
]
naive_cm_signature = ["CCR7", "TCF7", "LEF1", "SELL", "IL7R"]
stem_like_signature = ["TCF7", "SLAMF6", "ID3", "XCL1", "BACH2", "MYB"]

signature_genes = list(dict.fromkeys(
    cytotoxicity_signature + exhaustion_signature + naive_cm_signature + stem_like_signature
))

# Genes forced past HVG selection so they exist in the model's gene space. Without this a
# regulator is retained only if it happens to be highly variable, which is why the CD4
# analysis could test just 17 of 47 reference regulators and no single run reached
# significance on direction-of-change. Prune freely; retaining a gene costs almost nothing.
PRIORITY_GENES = [
    # Checkpoints and exhaustion transcription factors
    'PDCD1', 'CTLA4', 'LAG3', 'TIGIT', 'HAVCR2', 'ENTPD1', 'TOX', 'TOX2',
    'NR4A1', 'NR4A2', 'NR4A3', 'PRDM1', 'BATF', 'IRF4', 'TCF7',
    # Brakes on effector function, KO expected to improve it
    'SOCS1', 'PTPN2', 'PTPN22', 'DGKA', 'DGKZ', 'CD5', 'MEF2D',
    'TNFAIP3', 'CBLB', 'RASA2', 'TCEB2', 'ELOB', 'CUL5', 'UBASH3A', 'ZC3H12A',
    'ARID1A', 'MED12', 'TMEM222', 'RNF20', 'TET2', 'SUV39H1', 'FLI1',
    # Required for TCR signalling, costimulation, NF-kB, cytokine response, memory
    'ZAP70', 'LAT', 'VAV1', 'RHOH', 'ITK', 'PLCG1', 'GRAP2', 'CD247', 'LCK', 'LCP2',
    'CD28', 'ICOS', 'CARD11', 'BCL10', 'MALT1', 'RELA',
    'IL2RB', 'IL2RG', 'JAK1', 'JAK3', 'STAT5B', 'MYB',
    # Screened in this dataset and scored as candidates by the predict script. Retained by
    # the isin(pert_genes) clause anyway; listed explicitly so the two lists agree.
    'BTLA', 'C10orf54', 'CD3D', 'TNFRSF9', 'CDKN1B', 'STAT6',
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
PRIORITY_GENES = list(dict.fromkeys(PRIORITY_GENES))

# =============================================================================
# LOAD THE FOUR SAMPLES
# =============================================================================
SAMPLES = [
    ("GSM3375483_D1N.h5ad", "GSM3375487_D1N_CellBC_sgRNA.csv", "D1_NoStim"),
    ("GSM3375484_D1S.h5ad", "GSM3375488_D1S_CellBC_sgRNA.csv", "D1_Stim"),
    ("GSM3375485_D2N.h5ad", "GSM3375489_D2N_CellBC_sgRNA.csv", "D2_NoStim"),
    ("GSM3375486_D2S.h5ad", "GSM3375490_D2S_CellBC_sgRNA.csv", "D2_Stim"),
]

samples = []
for h5, csv, sample_name in SAMPLES:
    adata = sc.read_h5ad(DATA_DIR / h5)
    meta = pd.read_csv(DATA_DIR / csv, index_col=0)
    meta.index = meta.index.astype(str) + '-1'
    adata.obs = adata.obs.merge(meta, left_on='cell_barcode', right_on='Cell.BC', how='left')
    adata.obs['condition'] = adata.obs['gRNA.ID'].fillna('ctrl')
    adata.obs['condition'] = adata.obs['condition'].replace(to_replace=r'.*CTRL.*', value='ctrl', regex=True)
    adata.obs['condition'] = adata.obs['condition'].str.replace('ES.sg', '')
    adata.obs['condition'] = adata.obs['condition'].str.split('.').str[-1]
    adata.obs['sample.name'] = sample_name
    adata.obs['cell_type'] = 'CD8_Tcell'
    adata.obs['batch'] = adata.obs['cell_type'] + '_' + adata.obs['sample.name']
    adata.obs_names = adata.obs_names.astype(str)
    print(f"{sample_name}: {adata.n_obs} cells")
    print(adata.obs['condition'].value_counts(dropna=False))
    samples.append(adata)

d1n, d1s, d2n, d2s = samples

# subset name -> (members, output suffix). One spec, one loop: the previous script had three
# near-identical 45-line blocks, which is how the ACTB/RPL13A clause ended up in only one.
SUBSETS = {
    "nostim": ([d1n, d2n], "_nostim"),
    "stim":   ([d1s, d2s], "_stim"),
    "full":   ([d1n, d1s, d2n, d2s], ""),
}
if args.condition:
    SUBSETS = {args.condition: SUBSETS[args.condition]}


def build_subset(name, members, suffix):
    """
    Concatenate, filter, normalise and write one subset.
    """
    print("=" * 70)
    print(f"SUBSET {name}  ({len(members)} samples)")
    print("=" * 70)

    adata = ad.concat(
        members,
        axis=0,
        join='inner',
        merge='same',
        index_unique='-',
    )
    adata.obs['cell_type'] = 'CD8_Tcell'
    adata.var['gene_name'] = adata.var['gene_symbol']
    adata.var['gene_name'] = adata.var['gene_name'].str.split('\t').str[-1]

    mask = adata.obs['condition'] != 'ctrl'
    adata.obs.loc[mask, 'condition'] = adata.obs.loc[mask, 'condition'] + '+ctrl'

    adata.write_h5ad(DATA_DIR / f"GSE119450_RAW{suffix}.h5ad")
    print(f"raw shape: {adata.X.shape}")

    pert_genes = set()
    for cond in adata.obs['condition'].unique():
        for gene in cond.split('+'):
            if gene != 'ctrl':
                pert_genes.add(gene)

    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata,
                                n_top_genes=n_hvg,
                                batch_key='batch',
                                flavor="seurat_v3",
                                layer="counts",
                                subset=False)

    # Every subset keeps the same union. PRIORITY_GENES carries REEP5 and EMC7, so the
    # baseline genes can no longer go missing from one subset and not another.
    adata = adata[:, adata.var['highly_variable'] |
                     adata.var['gene_name'].isin(pert_genes) |
                     adata.var['gene_name'].isin(PRIORITY_GENES) |
                     adata.var['gene_name'].isin(signature_genes)]

    # Report what actually survived. A gene can be listed above and still be dropped by
    # filter_genes(min_cells=3) if it is not expressed, so state it rather than assume.
    kept = set(adata.var['gene_name'])
    for label, requested in [("PRIORITY_GENES", PRIORITY_GENES),
                             ("signature_genes", signature_genes)]:
        absent = [g for g in requested if g not in kept]
        print(f"{label}: {len(requested) - len(absent)}/{len(requested)} retained")
        if absent:
            print(f"  NOT retained ({len(absent)}): {sorted(absent)}")

    # A perturbed gene missing from the gene space cannot be scored, and leaving its cells
    # in produces a condition GEARS cannot resolve. Drop them rather than warn and continue.
    missing_pert = sorted(pert_genes - kept)
    if missing_pert:
        print(f"WARNING: perturbed genes lost, removing their cells: {missing_pert}")
        drop = {g + '+ctrl' for g in missing_pert}
        adata = adata[~adata.obs['condition'].isin(drop)].copy()
    else:
        print(f"All {len(pert_genes)} perturbed genes retained")

    out = DATA_DIR / f"GSE119450_preprocessed{suffix}.h5ad"
    adata.write_h5ad(out)
    print(f"wrote {out}")

    # Build the GEARS dataset here, once, instead of in every fine-tune run. See the note in
    # preprocess_marson2025.py: set_seed(42) immediately before the build is what makes the
    # cell graphs reproducible, because create_cell_graph_dataset() draws basal control cells
    # from the global numpy RNG.
    set_seed(42)
    pert_data = PertData(GEARS_ROOT)
    pert_data.new_data_process(dataset_name=GEARS_DATASET[name], adata=adata)
    pert_data.prepare_split(split="simulation", seed=1)
    print(f"GEARS dataset ready at {GEARS_ROOT}/{GEARS_DATASET[name].lower()}")
    print(f"final shape: {adata.X.shape}")
    print(adata.obs['condition'].value_counts())
    return adata


built = {}
for name, (members, suffix) in SUBSETS.items():
    built[name] = build_subset(name, members, suffix)

# =============================================================================
# DIAGNOSTIC PLOTS (full subset only)
# =============================================================================
if "full" in built:
    adata = built["full"]
    vals = adata.X.toarray().flatten() if hasattr(adata.X, 'toarray') else np.asarray(adata.X).flatten()

    plt.figure(figsize=(10, 6))
    plt.hist(vals, bins=100, color='skyblue', edgecolor='black')
    plt.title("Distribution of Values in adata.X")
    plt.xlabel("Value")
    plt.ylabel("Frequency")
    plt.savefig(DATA_DIR / "adata_X_preprocessed_distribution.png")
    plt.close()

    nonzero_vals = vals[vals > 0]
    plt.figure(figsize=(10, 6))
    plt.hist(nonzero_vals, bins=100, color='skyblue', edgecolor='black')
    plt.title(f"Distribution of Non-Zero Values in adata.X\n"
              f"(n={len(nonzero_vals):,} non-zero out of {len(vals):,} total)")
    plt.xlabel("log1p Normalized Value")
    plt.ylabel("Frequency")
    plt.savefig(DATA_DIR / "adata_X_nonzero_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()

    print(f"matrix type: {type(adata.X)}")
    print(f"min={vals.min():.4f}, max={vals.max():.4f}, mean={vals.mean():.4f}")
    print(f"Non-zero fraction: {(vals != 0).mean():.4f}")
    print(f"NaN count: {np.isnan(vals).sum()}")
    print(f"plots written to {DATA_DIR}")

print("Finished")