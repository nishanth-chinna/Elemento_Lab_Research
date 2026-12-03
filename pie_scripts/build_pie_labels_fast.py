#!/usr/bin/env python
"""PATH B: PIE label table straight from the existing normalised h5ad, skipping `pie process`.

`pie prep` needs only (a) a normalised h5ad and (b) a DE label table. `pie process` exists to
produce those from raw counts. We already have (a), so this computes (b) with scanpy and
skips process entirely.

Faster, but the dataset then differs from PIE's training distribution in two ways that are
NOT what you are testing:
  * DE comes from scanpy rank_genes_groups (Wilcoxon), PIE's own data used its gpudge.
  * the gene axis is the 5202 HVGs chosen by scGPT's pipeline, not the full 18130.
Path A (build_marson_raw_counts.py + pie process) avoids both. Keep both and compare.

Output columns are PIE's `label_format=table`: context, pert, gene_symbol, fold_change
(LINEAR, not log), fdr.
"""
import argparse, sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", default="/athena/cayuga_0014/scratch/nic4030/data/state_data_objfix/"
                                      "marson2025_stim8hr_v2/marson2025_stim8hr.h5ad")
    ap.add_argument("--out", default="/athena/cayuga_0014/scratch/nic4030/data/pie_data/"
                                     "marson2025_fast/de/marson2025_stim8hr_v2.parquet")
    ap.add_argument("--pert-col", default="gene")
    ap.add_argument("--context-col", default="cell_type")
    ap.add_argument("--control", default="non-targeting")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    import numpy as np, pandas as pd, scanpy as sc, anndata as ad, warnings
    warnings.filterwarnings("ignore")

    out = Path(a.out)
    if out.exists() and not a.overwrite:
        sys.exit(f"FATAL: {out} exists; pass --overwrite")
    out.parent.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(a.h5ad)
    print(f"{adata.n_obs:,} cells x {adata.n_vars} genes  <- {a.h5ad}")
    if a.control not in set(adata.obs[a.pert_col].astype(str)):
        sys.exit(f"FATAL: control {a.control!r} not in obs[{a.pert_col}]")
    adata.obs["_grp"] = adata.obs[a.pert_col].astype(str)
    groups = sorted(set(adata.obs["_grp"]) - {a.control})
    print(f"{len(groups)} perturbations vs '{a.control}'")

    sc.tl.rank_genes_groups(adata, groupby="_grp", groups=groups, reference=a.control,
                            method="wilcoxon", pts=False)
    r = adata.uns["rank_genes_groups"]
    ctx = str(adata.obs[a.context_col].iloc[0])
    frames = []
    for g in groups:
        frames.append(pd.DataFrame({
            "context": ctx,
            "pert": g,
            "gene_symbol": np.asarray(r["names"][g], dtype=object),
            # PIE's table format wants LINEAR fold change; scanpy gives log2FC.
            "fold_change": np.power(2.0, np.asarray(r["logfoldchanges"][g], dtype=np.float64)),
            "fdr": np.asarray(r["pvals_adj"][g], dtype=np.float64),
        }))
    T = pd.concat(frames, ignore_index=True)
    T.to_parquet(out, index=False)
    print(f"\nwrote {out}")
    print(f"  {len(T):,} rows = {T.pert.nunique()} perturbations x {T.gene_symbol.nunique()} genes")
    print(f"  context: {ctx}   fdr<0.05: {(T.fdr < 0.05).mean():.1%}")
    print(f"  fold_change range {T.fold_change.min():.3g} .. {T.fold_change.max():.3g}")


if __name__ == "__main__":
    main()
