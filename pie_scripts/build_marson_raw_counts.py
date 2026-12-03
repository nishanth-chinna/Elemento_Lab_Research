#!/usr/bin/env python
"""Reconstruct RAW COUNTS for the v2 stim8hr perturbation set, for `pie process`.

`pie process` starts from raw count h5ads: it filters on knockdown efficiency, normalises,
and runs differential expression. Every marson2025 h5ad downstream of
preprocess_marson2025.py is already normalised and log1p'd (max value 6.58) and HVG-reduced
to 5202 genes, so none of them can be used as PIE's input.

The counts still exist in the per-donor files (D{1..4}_Stim8hr.assigned_guide.h5ad,
max 1517, 18130 genes). Each v2 cell barcode encodes its donor, so the v2 cell set is
recovered exactly by subsetting those files to the v2 obs_names -- no re-filtering, no risk
of selecting a different cell set than the one scGPT and STATE were trained on.

The full 18130-gene axis is kept rather than the 5202 HVGs: PIE computes its own DE and
would otherwise be scoring a gene space pre-selected by a different pipeline's HVG call.

Writes only into a new directory. Refuses to touch anything that exists.
"""
import argparse, os, sys
from pathlib import Path

ROOT = Path("/athena/cayuga_0014/scratch/nic4030")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-h5ad",
                    default=str(ROOT / "data/state_data_objfix/marson2025_stim8hr_v2/marson2025_stim8hr.h5ad"),
                    help="supplies the v2 cell set and the clean obs columns (gene, cell_type)")
    ap.add_argument("--donor-glob",
                    default=str(ROOT / "data/marson2025_data/D*_Stim8hr.assigned_guide.h5ad"))
    ap.add_argument("--out", default=str(ROOT / "data/pie_data/marson2025/raw/marson2025_stim8hr_v2_counts.h5ad"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp, glob, warnings
    warnings.filterwarnings("ignore")

    out = Path(a.out)
    if out.exists() and not a.overwrite:
        sys.exit(f"FATAL: {out} exists; pass --overwrite")
    out.parent.mkdir(parents=True, exist_ok=True)

    ref = ad.read_h5ad(a.state_h5ad, backed="r")
    # The v2 h5ad was built by concatenating the four donor files, which appended "-D<n>" to
    # every barcode. The donor files carry the unsuffixed name, so matching on the raw
    # obs_names finds ZERO cells. Strip the suffix to get the donor-file key and keep the
    # mapping so the v2 names can be restored on the output.
    v2_names = pd.Index(ref.obs_names)
    base = v2_names.str.replace(r"-D\d+$", "", regex=True)
    if base.equals(v2_names):
        print("NOTE: no -D<n> suffix present; matching on obs_names as-is")
    back = dict(zip(base, v2_names))
    if len(back) != len(v2_names):
        sys.exit(f"FATAL: stripping -D<n> collapses {len(v2_names):,} cells to "
                 f"{len(back):,} unique keys; the suffix is load-bearing")
    want = pd.Index(base)
    meta = ref.obs[[c for c in ("gene", "cell_type", "gem_group", "donor", "condition")
                    if c in ref.obs.columns]].copy()
    print(f"v2 reference : {len(want):,} cells, {meta['gene'].nunique() - 1} perturbations + control")

    blocks = []
    for f in sorted(glob.glob(a.donor_glob)):
        d = ad.read_h5ad(f, backed="r")
        hit = d.obs_names.isin(want)
        n = int(hit.sum())
        print(f"  {os.path.basename(f):42} {d.n_obs:>9,} cells -> {n:>7,} matched")
        if n == 0:
            continue
        blocks.append(d[hit].to_memory())
    if not blocks:
        sys.exit("FATAL: no cells matched; obs_names do not line up with the donor files")

    X = ad.concat(blocks, join="outer", index_unique=None)
    missing = len(want) - X.n_obs
    if missing:
        sys.exit(f"FATAL: {missing:,} of {len(want):,} v2 cells not found in the donor files. "
                 "Refusing to write a dataset that is not the v2 cell set.")
    X = X[want].copy()                      # exact v2 order (donor-file keys)
    X.obs_names = [back[n] for n in X.obs_names]   # restore the v2 names

    # Integer counts are the contract for `pie process`; verify rather than assume.
    Xs = X.X[:200]
    Xs = Xs.toarray() if sp.issparse(Xs) else np.asarray(Xs)
    if not np.allclose(Xs, np.round(Xs)):
        sys.exit("FATAL: reconstructed matrix is not integer counts")

    for c in meta.columns:
        X.obs[c] = meta.loc[X.obs_names, c].values
    # PIE's filter reads var_gene_name (default 'gene_name'); the donor files key var by symbol.
    if "gene_name" not in X.var.columns:
        X.var["gene_name"] = X.var_names.astype(str)
    for c in X.obs.columns:
        if X.obs[c].dtype == object:
            X.obs[c] = X.obs[c].astype(object)

    X.write_h5ad(out)
    print(f"\nwrote {out}")
    print(f"  {X.n_obs:,} cells x {X.n_vars} genes (full axis, NOT the 5202 HVGs)")
    print(f"  perturbations : {X.obs['gene'].nunique() - 1} + control "
          f"({int((X.obs['gene'] == 'non-targeting').sum()):,} control cells)")
    print(f"  cell_type     : {sorted(X.obs['cell_type'].unique())}")
    print(f"  max count     : {Xs.max():.0f}")


if __name__ == "__main__":
    main()
