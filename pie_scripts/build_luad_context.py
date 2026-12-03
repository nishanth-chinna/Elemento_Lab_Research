#!/usr/bin/env python
"""Turn the CD4 LUAD TIL data into PIE context h5ads for ZERO-SHOT transfer.

PIE carries context only through ctrl_means, so a new context needs nothing but a control
pseudobulk profile on the model's gene axis. `pie prep controls_only=true` builds that, and
every cell here is labelled as a control (NTC) because LUAD is observational -- there are no
perturbations in it.

Writes ONE h5ad whose obs.condition holds several LUAD contexts (cell states), so prep
emits one ctrl_means row per state and inference can be asked for each.

Raw counts come from layers/counts. Genes on the model axis but absent from the LUAD
reference become 0, which is what pseudobulk_h5ad does with them anyway.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path("/athena/cayuga_0014/scratch/nic4030")
LUAD = ROOT / "data/CD4_LUAD_data/CD4_raw_data.h5ad"

# cell_type -> context. Exh+Pre-exh are the reported classes; Tregs are a CONTROL context
# only, excluded from reporting (see memory: evaluation-decisions).
STATE_MAP = {
    "Exh": "luad_exh",
    "Pre-exh": "luad_exh",
    "Naïve/TCM": "luad_naive",
    'Na"ive/TCM': "luad_naive",
    "Naive/TCM": "luad_naive",
    "Tregs": "luad_treg",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--luad", default=str(LUAD))
    ap.add_argument("--out", required=True, help="h5ad to write")
    ap.add_argument("--gene-axis", default=None,
                    help="model gene axis file; reports overlap and reorders to it")
    ap.add_argument("--tumor-only", action="store_true",
                    help="keep Tissue_Type Solid/Non Solid, drop Normal")
    ap.add_argument("--min-cells", type=int, default=50,
                    help="drop a context with fewer cells than this")
    ap.add_argument("--control-label", default="NTC")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    import anndata as ad
    import h5py
    import pandas as pd
    import scipy.sparse as sp
    from anndata.io import read_elem

    out = Path(a.out)
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite")

    with h5py.File(a.luad, "r") as f:
        def col(name):
            g = f[f"obs/{name}"]
            if isinstance(g, h5py.Group):
                cats = np.array([x.decode() if isinstance(x, bytes) else str(x)
                                 for x in g["categories"][:]])
                return cats[g["codes"][:]]
            v = g[:]
            return np.array([x.decode() if isinstance(x, bytes) else x for x in v]) \
                if v.dtype.kind in "SO" else v

        cell_type = col("cell_type")
        tissue = col("Tissue_Type")
        var_names = np.array([x.decode() if isinstance(x, bytes) else str(x)
                              for x in f["var/_index"][:]])
        n_cells = cell_type.shape[0]
        print(f"LUAD: {n_cells:,} cells x {len(var_names):,} genes")

        ctx = np.array([STATE_MAP.get(str(c), "") for c in cell_type], dtype=object)
        keep = ctx != ""
        if a.tumor_only:
            keep &= np.isin(tissue, ["Solid", "Non Solid"])
            print("  tumour-only: keeping Tissue_Type in {Solid, Non Solid}")
        print(f"  mapped to a context: {int(keep.sum()):,} cells")
        counts = pd.Series(ctx[keep]).value_counts()
        print(counts.to_string())
        small = counts[counts < a.min_cells].index.tolist()
        if small:
            print(f"  dropping contexts under {a.min_cells} cells: {small}")
            keep &= ~np.isin(ctx, small)
        rows = np.where(keep)[0]
        if rows.size == 0:
            raise SystemExit("no cells survive the filters")

        # raw counts
        grp = f["layers/counts"]
        enc = grp.attrs.get("encoding-type")
        if enc != "csr_matrix":
            raise SystemExit(f"layers/counts is {enc!r}; expected csr_matrix")
        X = read_elem(grp)
        X = X[rows]
        print(f"  counts slice: {X.shape}, {X.nnz:,} nonzeros, max {X.max():.0f}")
        if not np.allclose(X.data[:10000], np.round(X.data[:10000])):
            raise SystemExit("layers/counts is not integer counts")

    obs = pd.DataFrame(
        {
            "condition": pd.Categorical([str(x) for x in ctx[rows]]),
            "perturbed_gene_name": pd.Categorical([a.control_label] * rows.size),
            "luad_cell_type": pd.Categorical([str(x) for x in cell_type[rows]]),
            "Tissue_Type": pd.Categorical([str(x) for x in tissue[rows]]),
        },
        index=[f"luad_{i}" for i in rows],
    )
    var = pd.DataFrame(index=pd.Index(var_names, name="gene_name"))
    adata = ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=var)

    if a.gene_axis:
        axis = [l.strip() for l in Path(a.gene_axis).read_text().splitlines() if l.strip()]
        have = set(adata.var_names)
        present = [g for g in axis if g in have]
        print(f"\n  model axis {len(axis):,} genes; present in LUAD: {len(present):,} "
              f"({100*len(present)/len(axis):.1f}%)")
        missing = [g for g in axis if g not in have]
        print(f"  absent (become 0 in ctrl_means): {len(missing):,}"
              + (f", e.g. {missing[:8]}" if missing else ""))

    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out)
    print(f"\nwrote {out}")
    print(f"  {adata.n_obs:,} cells x {adata.n_vars:,} genes")
    print(f"  contexts: {adata.obs['condition'].value_counts().to_dict()}")
    print(f"  all cells labelled {a.control_label!r} in perturbed_gene_name")


if __name__ == "__main__":
    main()
