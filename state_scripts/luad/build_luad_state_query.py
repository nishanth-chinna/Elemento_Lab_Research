#!/usr/bin/env python
"""Replicate LUAD cells once per candidate perturbation, for `state tx infer`.

STATE infers per CELL: each row must carry the perturbation it is to be predicted under.
LUAD is observational, so a query has to be built -- the same construction PIE's
make_luad_query.py does, which never existed on the STATE side. Without it
state_predict_cd4_perturb.py dies on "Perturbation column 'gene' not found in adata.obs".

One block of sampled cells per candidate plus one control block. obsm/X_hvg is carried
through because the model reads it, not .X.
"""
import os
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--luad", default=str(ROOT / "data/CD4_LUAD_data/CD4_raw_data_xhvg.h5ad"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-cells", type=int, default=2000, help="cells sampled per block")
    ap.add_argument("--control", default="non-targeting")
    ap.add_argument("--pert-col", default="gene")
    ap.add_argument("--cell-types", default=None,
                    help="comma-separated LUAD cell_type values to sample from; "
                         "default = the exhausted/pre-exhausted reported classes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default=str(ROOT / "results/cd4_perturb/state/"
                                                    "state_cd4_perturb_shared_1e-4_shared_state/"
                                                    "cd4_perturb_shared_1e-4_shared_state"),
                    help="trained run dir; its pert_onehot_map.pt defines the vocabulary")
    ap.add_argument("--candidates-only", action="store_true",
                    help="use the 62-gene curated list instead of the full vocabulary")
    ap.add_argument("--gene-axis-h5ad",
                    default=str(ROOT / "data/state_data/cd4_perturb_shared/val/"
                                       "cd4_perturb_wide_cs_sorted_val_rest.h5ad"),
                    help="h5ad whose var order IS the model output space; .X is reindexed "
                         "onto it because infer writes a prediction of that width back to .X")
    a = ap.parse_args()

    import anndata as ad
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "spm", Path(__file__).resolve().parent / "state_predict_cd4_perturb.py")
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
    except SystemExit:
        pass
    # Screen-wide by default, matching PIE's make_luad_query.py. The old behaviour used
    # panels_and_candidates() -- a 62-gene scGPT-era curated list -- which is NOT what the
    # project evaluates on and is not comparable to PIE's 5,537.
    if a.candidates_only:
        _, cands = m.panels_and_candidates()
        cands = list(dict.fromkeys(cands))
        print(f"{len(cands)} CURATED candidate perturbations (--candidates-only)")
    else:
        import torch
        vocab = torch.load(Path(a.run_dir) / "pert_onehot_map.pt", weights_only=False)
        cands = [str(k) for k in vocab.keys() if str(k) != a.control]
        print(f"{len(cands)} perturbations from the model vocabulary "
              f"({Path(a.run_dir).name}/pert_onehot_map.pt)")

    A = ad.read_h5ad(a.luad)
    print(f"LUAD: {A.n_obs:,} cells x {A.n_vars:,} genes; obsm X_hvg "
          f"{A.obsm['X_hvg'].shape if 'X_hvg' in A.obsm else 'MISSING'}")
    if "X_hvg" not in A.obsm:
        sys.exit("FATAL: no obsm/X_hvg -- run build_luad_xhvg.py first")

    ct = A.obs["cell_type"].astype(str).values
    if a.cell_types:
        keep_ct = [s.strip() for s in a.cell_types.split(",")]
    else:
        # the reported classes; Tregs are excluded from reporting (evaluation-decisions)
        keep_ct = [c for c in np.unique(ct) if "xh" in c or "Exh" in c] or list(np.unique(ct))
    pool = np.where(np.isin(ct, keep_ct))[0]
    print(f"sampling pool: {pool.size:,} cells from cell_type in {keep_ct}")
    if pool.size == 0:
        sys.exit("FATAL: no cells matched --cell-types")

    rng = np.random.default_rng(a.seed)
    n = min(a.n_cells, pool.size)
    take = rng.choice(pool, size=n, replace=False)
    print(f"{n:,} cells per block x {len(cands) + 1} blocks = {n * (len(cands) + 1):,} rows")

    # infer does `adata.X = sim_counts` with the model's output width, so .X must already
    # be on the model's gene axis -- LUAD's own 28,687 genes make that assignment fail.
    import h5py
    import scipy.sparse as sp
    with h5py.File(a.gene_axis_h5ad) as gf:
        axis = [x.decode() if isinstance(x, bytes) else str(x) for x in gf["var/_index"][:]]
    pos = {g: i for i, g in enumerate(A.var_names)}
    hit = np.array([pos.get(g, -1) for g in axis])
    n_missing = int((hit < 0).sum())
    print(f"model gene axis {len(axis):,}; present in LUAD {len(axis)-n_missing:,}; "
          f"zero-filled {n_missing} ({100*n_missing/len(axis):.1f}%)")
    Xsrc = A[take].X
    Xsrc = Xsrc.tocsc() if sp.issparse(Xsrc) else Xsrc
    cols = []
    for j in hit:
        if j < 0:
            cols.append(sp.csc_matrix((len(take), 1), dtype="float32"))
        else:
            c = Xsrc[:, j]
            cols.append(sp.csc_matrix(c, dtype="float32") if sp.issparse(c)
                        else sp.csc_matrix(np.asarray(c).reshape(-1, 1), dtype="float32"))
    Xq = sp.hstack(cols, format="csr", dtype="float32")

    base = A[take].copy()
    base = ad.AnnData(X=Xq, obs=base.obs.copy(),
                      var=__import__("pandas").DataFrame(index=axis),
                      obsm={"X_hvg": np.asarray(base.obsm["X_hvg"], dtype="float32")})
    print(f"base block reindexed to {base.n_vars:,} genes")
    blocks = []
    for label in [a.control] + cands:
        b = base.copy()
        b.obs[a.pert_col] = label
        b.obs_names = [f"{label}__{i}" for i in range(b.n_obs)]
        blocks.append(b)
    Q = ad.concat(blocks, axis=0, join="outer", merge="first")
    Q.obs[a.pert_col] = Q.obs[a.pert_col].astype("category")
    for c in ("cell_type", "donor"):
        if c in Q.obs:
            Q.obs[c] = Q.obs[c].astype("category")
    print(f"query: {Q.n_obs:,} x {Q.n_vars:,}; X_hvg {Q.obsm['X_hvg'].shape}")
    print(f"  {a.pert_col}: {Q.obs[a.pert_col].nunique()} levels")
    print(f"  cell_type: {Q.obs['cell_type'].nunique()} levels; "
          f"donor: {sorted(set(Q.obs['donor'].astype(str)))[:4]}")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    Q.write_h5ad(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
