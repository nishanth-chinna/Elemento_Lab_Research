import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import anndata as ad
import os

adata = sc.read_h5ad("/athena/cayuga_0014/scratch/nic4030/data/marson2025_data/GWCD4i.DE_stats.h5ad")
print(adata.obs.columns)
print('-' * 80)

print('Initially, the following genes are present in the dataset:')
kept = adata.obs["target_contrast_gene_name"].unique()
for g in ["TOX","PDCD1","HAVCR2","LAG3","TIGIT","PRDM1","BATF","IRF4","NR4A1","GZMB"]:
    print(g, g in kept)
print('-' * 80)

adata = adata[adata.obs['ontarget_effect_category'] == 'on-target KD', :].copy()

print('After filtering for on-target KD, the following genes are present in the dataset:')
kept = adata.obs["target_contrast_gene_name"].unique()
for g in ["TOX","PDCD1","HAVCR2","LAG3","TIGIT","PRDM1","BATF","IRF4","NR4A1","GZMB"]:
    print(g, g in kept)
print('-' * 80)

adata = adata[adata.obs['target_baseMean'] > 10, :].copy()

print('After filtering for target_baseMean > 10, the following genes are present in the dataset:')
kept = adata.obs["target_contrast_gene_name"].unique()
for g in ["TOX","PDCD1","HAVCR2","LAG3","TIGIT","PRDM1","BATF","IRF4","NR4A1","GZMB"]:
    print(g, g in kept)
print('-' * 80)

adata = adata[adata.obs['ontarget_effect_size'] < 0, :].copy()

print('After filtering for ontarget_effect_size < 0, the following genes are present in the dataset:')
kept = adata.obs["target_contrast_gene_name"].unique()
for g in ["TOX","PDCD1","HAVCR2","LAG3","TIGIT","PRDM1","BATF","IRF4","NR4A1","GZMB"]:
    print(g, g in kept)
print('-' * 80)

adata = adata[adata.obs['culture_condition'] == 'Stim48hr', :].copy()

print('After filtering for culture_condition == Stim48hr, the following genes are present in the dataset:')
kept = adata.obs["target_contrast_gene_name"].unique()
for g in ["TOX","PDCD1","HAVCR2","LAG3","TIGIT","PRDM1","BATF","IRF4","NR4A1","GZMB"]:
    print(g, g in kept)
print('-' * 80)

#max_effect_size = adata.obs['ontarget_effect_size'].sort_values(ascending=False)[0:1060][-1]
print(adata.obs['ontarget_effect_size'].describe())
print(adata.obs['ontarget_significant'].value_counts())
print(adata.obs['ontarget_effect_category'].value_counts())
print(adata.obs[['target_baseMean', 'ontarget_effect_size']])

LFC_LAYER   = "log_fc"                       # <- set to whatever the print showed
TARGET_COL  = "target_contrast_gene_name"    # perturbed gene (obs)
VAR_NAMECOL = "gene_name"                     # gene symbols (var); use adata.var_names if that's where symbols live

lfc = adata.layers[LFC_LAYER]
lfc = np.asarray(lfc.todense()) if hasattr(lfc, "todense") else np.asarray(lfc)

gene_to_col = {g: i for i, g in enumerate(adata.var[VAR_NAMECOL].astype(str))}
rows = np.arange(adata.n_obs)
cols = adata.obs[TARGET_COL].astype(str).map(gene_to_col).to_numpy()

valid = ~pd.isna(cols)                        # some targets may not be measured genes
cols_int = np.where(valid, cols, 0).astype(int)
ontarget_lfc = np.where(valid, lfc[rows, cols_int], np.nan)

out = adata.obs[[TARGET_COL, "culture_condition"]].copy()
out["ontarget_log_fc"] = ontarget_lfc
out["pct_knockdown"] = (1 - 2.0**out["ontarget_log_fc"]) * 100   # if log_fc is log2
print(out.sort_values("ontarget_log_fc").head(5000))
print(out[out["pct_knockdown"] >= 90].shape)

# put the on-target metrics on obs (if not already there)
adata.obs["ontarget_log_fc"] = ontarget_lfc
adata.obs["pct_knockdown"]   = (1 - 2.0**ontarget_lfc) * 100   # log2 convention

for t in [50, 60, 70, 80, 90, 95]:
    n = ((adata.obs["pct_knockdown"] > t) & adata.obs["ontarget_significant"].astype(bool)).sum()
    print(f">{t}%: {n}")


# >75% knockdown, and require it to be a trustworthy call
mask = adata.obs["pct_knockdown"] > 75
mask = mask.fillna(False)
adata = adata[mask.values].copy()
print(adata.shape)
print(adata.obs["culture_condition"].value_counts())
print(adata.obs["target_contrast_gene_name"].value_counts())

print('-' * 80)
print('After filtering for pct_knockdown > 75, the following genes are present in the dataset:')
kept = adata.obs["target_contrast_gene_name"].unique()
for g in ["TOX","PDCD1","HAVCR2","LAG3","TIGIT","PRDM1","BATF","IRF4","NR4A1","GZMB"]:
    print(g, g in kept)

print(adata.obs["n_total_genes_category"].value_counts())