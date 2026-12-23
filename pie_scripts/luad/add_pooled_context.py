#!/usr/bin/env python
"""Append a pooled Exh+Pre-exh context by duplicating those cells under a new label.

PIE gives each cell exactly one context, so scoring the split states AND the pooled state
in one inference run needs the pooled cells present twice. ~3k extra rows.
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--h5ad", required=True)
ap.add_argument("--members", nargs="+", default=["luad_exh", "luad_preexh"])
ap.add_argument("--pooled", default="luad_exh_preexh")
ap.add_argument("--context-col", default="condition")
a = ap.parse_args()

import anndata as ad
import numpy as np

A = ad.read_h5ad(a.h5ad)
col = a.context_col
if col not in A.obs:
    raise SystemExit(f"{col!r} not in obs; have {list(A.obs.columns)[:12]}")
ctx = A.obs[col].astype(str).to_numpy()
sel = np.isin(ctx, a.members)
if not sel.any():
    raise SystemExit(f"no cells in {a.members}; present: {sorted(set(ctx))}")
if a.pooled in set(ctx):
    raise SystemExit(f"{a.pooled!r} already present -- refusing to duplicate again")

dup = A[sel].copy()
dup.obs[col] = a.pooled
dup.obs[col] = dup.obs[col].astype(str)
A.obs[col] = A.obs[col].astype(str)
dup.obs_names = [f"{n}__pooled" for n in dup.obs_names]
out = ad.concat([A, dup], axis=0, join="outer", merge="first")
out.var = A.var.copy()
out.write_h5ad(a.h5ad)
print(f"duplicated {int(sel.sum()):,} cells as {a.pooled!r}")
print("contexts:", out.obs[col].value_counts().to_dict())
print(f"{out.n_obs:,} cells x {out.n_vars:,} genes -> {a.h5ad}")
