#!/usr/bin/env python
"""Give the LUAD h5ad an obsm/X_hvg that matches what the STATE model trained on.

The gene list is READ FROM FILE and never recomputed: recomputing HVGs on LUAD would
produce a different 2,014 genes, and the model's input axis would stop meaning what it
was trained on. Genes absent from LUAD are zero-filled and reported.
"""
import os
import argparse
import sys

import anndata as ad
import numpy as np
import scipy.sparse as sp

ROOT = os.environ.get("PROJECT_ROOT", ".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--luad", default=f"{ROOT}/data/CD4_LUAD_data/CD4_raw_data.h5ad")
    ap.add_argument("--hvg-list", default=f"{ROOT}/data/state_data/cd4_perturb_wide_hvg2000.txt")
    ap.add_argument("--out", required=True, help="new h5ad; the input is never modified")
    ap.add_argument("--donor-col", default=None,
                    help="obs column to copy into `donor`, so --batch-col is a deliberate "
                         "choice rather than infer's silent index-0 fallback")
    ap.add_argument("--donor-value", default=None,
                    help="instead, set `donor` to this literal training-donor label")
    ap.add_argument("--max-missing-frac", type=float, default=0.15)
    a = ap.parse_args()

    hvg = [l.strip() for l in open(a.hvg_list) if l.strip()]
    if len(set(hvg)) != len(hvg):
        sys.exit(f"FATAL: {a.hvg_list} has duplicate gene names")
    print(f"gene list: {len(hvg)} genes from {a.hvg_list}")

    A = ad.read_h5ad(a.luad)
    print(f"LUAD: {A.n_obs} cells x {A.n_vars} genes")

    # normalise to the same space the training X_hvg was built in
    if A.X.max() > 50:
        print("input looks like raw counts -> normalize_total(1e4) + log1p")
        import scanpy as sc
        sc.pp.normalize_total(A, target_sum=1e4)
        sc.pp.log1p(A)
    else:
        print(f"input already log-like (max {A.X.max():.2f}); not renormalising")

    pos = {g: i for i, g in enumerate(A.var_names)}
    have = np.array([g in pos for g in hvg])
    missing = [g for g, h in zip(hvg, have) if not h]
    frac = len(missing) / len(hvg)
    print(f"present {int(have.sum())}/{len(hvg)}; missing {len(missing)} ({100*frac:.1f}%) -> zero-filled")
    if missing:
        print("  missing: " + ", ".join(missing[:25]) + (" ..." if len(missing) > 25 else ""))
    if frac > a.max_missing_frac:
        sys.exit(f"FATAL: {100*frac:.1f}% of the gene list is absent from LUAD "
                 f"(limit {100*a.max_missing_frac:.0f}%); the input axis would be mostly zeros")

    X = A.X.tocsc() if sp.issparse(A.X) else A.X
    out = np.zeros((A.n_obs, len(hvg)), dtype=np.float32)
    for j, g in enumerate(hvg):
        i = pos.get(g)
        if i is None:
            continue
        col = X[:, i]
        out[:, j] = (col.toarray().ravel() if sp.issparse(col) else np.asarray(col).ravel())
    A.obsm["X_hvg"] = out
    A.uns["X_hvg_genes"] = np.array(hvg, dtype=object)
    A.uns["X_hvg_missing"] = np.array(missing, dtype=object)

    if a.donor_col and a.donor_value:
        sys.exit("FATAL: pass --donor-col or --donor-value, not both")
    if a.donor_col:
        if a.donor_col not in A.obs:
            sys.exit(f"FATAL: --donor-col {a.donor_col!r} not in obs")
        A.obs["donor"] = A.obs[a.donor_col].astype(str).values
        print(f"donor <- obs[{a.donor_col!r}] ({A.obs['donor'].nunique()} levels); "
              "these will NOT match the training donors -- infer maps unknowns to index 0")
    elif a.donor_value:
        A.obs["donor"] = a.donor_value
        print(f"donor <- {a.donor_value!r} for all cells (deliberate training-donor choice)")

    # self-check: a present gene must round-trip exactly
    chk = [g for g in hvg if g in pos][:50]
    for g in chk:
        j = hvg.index(g)
        src = A[:, g].X
        src = src.toarray().ravel() if sp.issparse(src) else np.asarray(src).ravel()
        # training X_hvg is float32, so compare at float32: LUAD X is float64
        if not np.array_equal(src.astype(np.float32), out[:, j]):
            sys.exit(f"FATAL: X_hvg column for {g} does not match X")
    print(f"verified {len(chk)} columns match X exactly")
    nz = (out != 0).sum(1)
    print(f"nonzero per cell in X_hvg: median {np.median(nz):.0f} mean {nz.mean():.0f}")

    A.write_h5ad(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
