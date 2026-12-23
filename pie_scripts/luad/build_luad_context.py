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
import os

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))

# cell_type -> context, per lineage. CD4: Exh+Pre-exh are the reported classes and Tregs are
# a CONTROL context only. CD8: only CD8.8 is annotated exhausted; GZMK-high (CD8.1) and
# ZNF683-high (CD8.4) are plausible pre-exhausted/TRM additions but are left OUT by default
# because that call changes the axis -- override with --state-map.
STATE_MAPS = {
    "cd4": {
        "Exh": "luad_exh",
        "Pre-exh": "luad_exh",
        "Na\u00efve/TCM": "luad_naive",
        'Na"ive/TCM': "luad_naive",
        "Naive/TCM": "luad_naive",
        "Tregs": "luad_treg",
    },
    "cd8": {
        "CD8.8: exhausted CD8": "luad_exh",
        'CD8.2: CD8 na"ive/TCM': "luad_naive",
        "CD8.2: CD8 na\u00efve/TCM": "luad_naive",
        "CD8.3: cytotoxic (FGFBP2 high)": "luad_eff",
        "CD8.5: cytotoxic (GNLY high)": "luad_eff",
    },
}
LUAD_FILES = {
    "cd4": ROOT / "data/CD4_LUAD_data/CD4_raw_data.h5ad",
    "cd8": ROOT / "data/CD8_LUAD_data/CD8_raw_data.h5ad",
}
LUAD = LUAD_FILES["cd4"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lineage", choices=["cd4", "cd8"], default="cd4",
                    help="selects the default input file and cell_type -> context map")
    ap.add_argument("--luad", default=None)
    ap.add_argument("--state-map", default=None,
                    help="JSON {cell_type: context} overriding the lineage default")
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

    import json as _json
    state_map = STATE_MAPS[a.lineage]
    if a.state_map:
        state_map = _json.loads(Path(a.state_map).read_text())
        print(f"state map from {a.state_map}: {len(state_map)} cell types")
    if a.luad is None:
        a.luad = str(LUAD_FILES[a.lineage])
    print(f"lineage={a.lineage}  input={a.luad}")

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

        ctx = np.array([state_map.get(str(c), "") for c in cell_type], dtype=object)
        keep = ctx != ""
        if a.tumor_only:
            keep &= np.isin(tissue, ["Solid", "Non Solid"])
            print("  tumour-only: keeping Tissue_Type in {Solid, Non Solid}")
        unmapped = sorted({str(c) for c in cell_type} - set(state_map))
        if unmapped:
            print(f"  cell types NOT mapped ({len(unmapped)}): {unmapped}")
        if int(keep.sum()) == 0:
            raise SystemExit("no cell type matched the state map -- check --lineage/--state-map")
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
    # float32: pie process rejects float64 ("expected float32 or integer counts")
    adata = ad.AnnData(X=sp.csr_matrix(X, dtype="float32"), obs=obs, var=var)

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
