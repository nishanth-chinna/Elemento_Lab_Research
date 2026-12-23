#!/usr/bin/env python
"""Sort a `pie process` expression h5ad so each (condition, perturbation) group is contiguous.

`pie prep`'s pseudobulk does one read per (context, pert) group. Unsorted these files carry
~564 separate runs per group, so every group read pulls ~19x the bytes it uses: 7.33 TB read
off a 377 GB dataset, 5% CPU, ~54 h. Sorting makes each group one sequential read.

Must run under pie_conda: the files store obs/_index as a nullable-string-array group that
anndata 0.10.8 (scgpt_conda) cannot read. Layout is written back by the same anndata that
produced it, so nothing about the encoding changes -- only row order.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pert-col", default="perturbed_gene_name")
    ap.add_argument("--context-col", default="condition")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    import anndata as ad

    src, dst = Path(a.h5ad), Path(a.out)
    if dst.exists() and not a.overwrite:
        sys.exit(f"REFUSING TO OVERWRITE {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    print(f"reading {src}", flush=True)
    adata = ad.read_h5ad(src)
    pert = adata.obs[a.pert_col].astype(str).values
    ctx = adata.obs[a.context_col].astype(str).values

    def runs(c, p):
        return 1 + int(((c[1:] != c[:-1]) | (p[1:] != p[:-1])).sum())

    n_groups = len(set(zip(ctx, pert)))
    before = runs(ctx, pert)
    order = np.lexsort((pert, ctx))          # stable: order within a group is preserved
    after = runs(ctx[order], pert[order])
    print(f"  {adata.n_obs:,} cells x {adata.n_vars:,} genes, {n_groups:,} groups", flush=True)
    print(f"  runs {before:,} -> {after:,} (target {n_groups:,}; "
          f"{before / n_groups:.1f} seeks per group before)", flush=True)
    if after != n_groups:
        sys.exit(f"FATAL: {after} runs for {n_groups} groups")
    if before == n_groups:
        print("  already sorted"); return

    adata = adata[order].copy()
    adata.write_h5ad(dst)
    print(f"  wrote {dst}", flush=True)

    # the row order changed, so confirm the written file really is grouped
    chk = ad.read_h5ad(dst, backed="r")
    p2 = chk.obs[a.pert_col].astype(str).values
    c2 = chk.obs[a.context_col].astype(str).values
    r2 = runs(c2, p2)
    print(f"  verified on disk: {chk.n_obs:,} cells, runs {r2:,} "
          f"({'OK' if r2 == n_groups else 'MISMATCH'})", flush=True)
    if r2 != n_groups:
        sys.exit("FATAL: written file is not grouped")


if __name__ == "__main__":
    main()
