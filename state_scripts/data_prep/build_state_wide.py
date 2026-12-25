#!/usr/bin/env python
"""Build STATE datasets for the wide CD4 screen, following STATE's own workflow.

Two stages, because all conditions must land on ONE gene list -- cell_load pools
`all_perts`/`all_celltypes` across datasets and cannot reconcile different gene spaces.

  --stage genes  cheap: subsample cells per condition, pool, pick HVGs, write gene_list.txt
  --stage build  per condition: full pass, normalise, log1p, subset to that list, write

cell_type is set to the CULTURE CONDITION, not a constant. The scGPT path hardcoded
'CD4_Tcell', which left STATE with no context axis at all.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
CONDS = ("rest", "stim8hr", "stim48hr")
PUB39 = [
    "CXCL13", "PDCD1", "ALOX5AP", "FKBP5", "RBPJ", "NR3C1", "ID2", "ITM2A", "CCL4",
    "IRAG2", "RNF19A", "MTHFD2", "IFNG", "YWHAQ", "SMCO4", "RGS2", "RGS1", "IL6ST",
    "TOX", "BTLA", "CD200", "ZBED2", "TNFSF8", "CTLA4", "SNX9", "COTL1", "ITPR1",
    "DUSP4", "NAP1L4", "IL21", "CREG1", "SRGN", "DTHD1", "PTPN13", "TMEM243",
]


def src_h5ad(cond: str) -> Path:
    return ROOT / "data" / "cd4_perturb_data" / f"{cond}_selected_perts_pie_wide.h5ad"


def map_obs(adata, cond: str):
    """cell_load's three required columns."""
    import pandas as pd
    pert = adata.obs["perturbed_gene_name"].astype(str)
    adata.obs["gene"] = pd.Categorical(np.where(pert.values == "NTC", "non-targeting", pert.values))
    adata.obs["cell_type"] = pd.Categorical([cond] * adata.n_obs)
    donor = adata.obs["donor"].astype(str) if "donor" in adata.obs else pd.Series(["batch0"] * adata.n_obs)
    adata.obs["gem_group"] = pd.Categorical(donor.values)
    return adata


def flatten_index_dtypes(adata):
    """cell_load does h5_file["obs/_index"][:], which needs a flat string DATASET.
    A nullable/arrow string dtype writes a GROUP of {mask, values} and fails inside
    `state tx train`, after the GPU is allocated. astype(str) is a NO-OP on "str"
    dtype -- it has to be astype(object)."""
    adata.obs.index = adata.obs.index.astype(object)
    adata.var.index = adata.var.index.astype(object)
    for df in (adata.obs, adata.var):
        for c in df.columns:
            if str(df[c].dtype) in ("string", "str"):
                df[c] = df[c].astype(object)
    return adata


def verify_written(path: Path):
    import h5py
    with h5py.File(path, "r") as f:
        for grp in ("obs", "var"):
            name = dict(f[grp].attrs).get("_index")
            if name is None or name not in f[grp]:
                raise SystemExit(f"FATAL: {path} {grp} has no resolvable _index node")
            if isinstance(f[grp][name], h5py.Group):
                raise SystemExit(
                    f"FATAL: {path} {grp}/{name} is an h5 GROUP, not a dataset; "
                    f"cell_load cannot read it.")
        oi = dict(f["obs"].attrs)["_index"]
        print(f"  verified index nodes flat (obs/{oi} dtype {f['obs'][oi].dtype})")


def read_subsample(path, n_target: int, seed: int, chunk: int = 100_000):
    """Random row subsample without materialising the matrix.

    anndata 0.10.8 backed subsetting calls to_memory() internally
    (sparse_dataset.py:451), so `adata[idx]` on a backed object loads all 150 GB. Read
    CSR row-chunks directly instead: indptr makes each chunk's data/indices slice
    contiguous on disk, so this is also faster than scattered row reads.
    """
    import anndata as ad
    import h5py
    import scipy.sparse as sp
    from anndata._io.specs import read_elem

    rng = np.random.default_rng(seed)
    with h5py.File(path, "r") as f:
        obs = read_elem(f["obs"]); var = read_elem(f["var"])
        g = f["X"]
        n_obs, n_var = tuple(g.attrs["shape"])
        indptr = g["indptr"][:]
        frac = min(1.0, n_target / n_obs)
        blocks, rows_kept = [], []
        for start in range(0, n_obs, chunk):
            stop = min(start + chunk, n_obs)
            take = np.where(rng.random(stop - start) < frac)[0]
            if take.size == 0:
                continue
            lo, hi = indptr[start], indptr[stop]
            data = g["data"][lo:hi]
            indices = g["indices"][lo:hi]
            local_ptr = (indptr[start:stop + 1] - lo).astype(np.int64)
            m = sp.csr_matrix((data, indices, local_ptr), shape=(stop - start, n_var))
            blocks.append(m[take])
            rows_kept.append(start + take)
            del data, indices, m
    rows = np.concatenate(rows_kept)
    X = sp.vstack(blocks, format="csr")
    del blocks
    return ad.AnnData(X=X, obs=obs.iloc[rows].copy(), var=var.copy())


def _protected_readouts_path():
    """data/panels/ when the data tree is present, else the copy shipped in the repo."""
    from pathlib import Path as _P
    import os as _os
    cands = [_P(_os.environ.get("PROJECT_ROOT", ".")) / "data/panels/protected_readouts.txt"]
    here = _P(__file__).resolve()
    for up in (2, 3):
        if len(here.parents) > up:
            cands.append(here.parents[up] / "cd4_perturb_scripts/data_prep/protected_readouts.txt")
    cands.append(here.parent / "protected_readouts.txt")
    for c in cands:
        if c.is_file():
            return c
    return cands[0]


def stage_genes(a):
    import anndata as ad
    import scanpy as sc

    # PUB39 alone left STATE without TOX2/ICA1/NMB/CHN1/PHACTR2, so it could not score the
    # data-derived panels that scGPT and PIE can. --protect-file supplies the full union:
    # PUB39 + REG8 checkpoints + the three 25-gene LUAD panels.
    keep_extra, pooled = set(PUB39), []
    if a.protect_file:
        extra_prot = {l.strip() for l in open(a.protect_file)
                      if l.strip() and not l.startswith("#")}
        keep_extra |= extra_prot
        print(f"[genes] protect-file {a.protect_file}: {len(extra_prot)} genes "
              f"({len(extra_prot - set(PUB39))} beyond PUB39)", flush=True)
    for cond in CONDS:
        p = src_h5ad(cond)
        print(f"[genes] subsampling ~{a.subsample:,} cells from {p.name}", flush=True)
        sub = read_subsample(p, a.subsample, a.seed)
        print(f"[genes]   got {sub.n_obs:,} cells x {sub.n_vars:,} genes", flush=True)
        keep_extra |= set(sub.obs["perturbed_gene_name"].astype(str).unique()) - {"NTC"}
        sub.obs["batch"] = cond
        pooled.append(sub)
    pool = ad.concat(pooled, axis=0, label="cond", index_unique="-")
    del pooled
    print(f"[genes] pooled {pool.n_obs:,} cells x {pool.n_vars:,} genes")
    # Same gene gate scGPT applies (filter_genes min_cells=3), with protected and perturbed
    # genes exempt so a rare-but-required readout is never culled before protection acts.
    import numpy as _np
    _exempt = keep_extra
    _ncells = _np.asarray((pool.X > 0).sum(axis=0)).ravel()
    _keep = (_ncells >= a.min_cells) | pool.var_names.isin(_exempt)
    _rescued = sorted(set(pool.var_names[(_ncells < a.min_cells) & pool.var_names.isin(_exempt)]))
    print(f"[genes] min_cells={a.min_cells}: keeping {int(_keep.sum()):,} of {pool.n_vars:,}"
          + (f"; RESCUED {len(_rescued)} protected: {_rescued}" if _rescued else ""), flush=True)
    pool = pool[:, _keep].copy()

    sc.pp.normalize_total(pool)
    sc.pp.log1p(pool)
    sc.pp.highly_variable_genes(pool, n_top_genes=a.num_hvgs, batch_key="cond")
    hvg = set(pool.var_names[pool.var["highly_variable"]])
    present = set(pool.var_names)
    extra = (keep_extra & present) - hvg
    genes = [g for g in pool.var_names if g in hvg or g in extra]
    out = Path(a.gene_list)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(genes) + "\n")
    print(f"[genes] {len(hvg):,} HVG + {len(extra):,} forced (perturbed genes / PUB39) "
          f"= {len(genes):,} -> {out}")
    print(f"[genes] PUB39 kept: {len(set(PUB39) & set(genes))}/{len(PUB39)}")
    if a.protect_file:
        want = {l.strip() for l in open(a.protect_file)
                      if l.strip() and not l.startswith("#")}
        miss = sorted(want - set(genes))
        print(f"[genes] protect-file kept: {len(want & set(genes))}/{len(want)}"
              + (f"   ABSENT FROM SOURCE: {miss}" if miss else ""))


def stage_build(a):
    import anndata as ad
    import scanpy as sc

    genes = [g for g in Path(a.gene_list).read_text().split()]
    cond = a.condition
    # --tag keeps a rebuild on a DIFFERENT gene list from landing on the existing dataset.
    # The output name used to depend only on the condition, so two different gene lists
    # wrote to the same path and only --overwrite stood between them.
    tag = f"_{a.tag}" if a.tag else ""
    outdir = Path(a.out_root) / f"cd4_perturb_wide{tag}_{cond}"
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"cd4_perturb_wide{tag}_{cond}.h5ad"
    if out.exists() and not a.overwrite:
        raise SystemExit(f"REFUSING TO OVERWRITE {out} (use --overwrite)")

    p = src_h5ad(cond)
    print(f"[build {cond}] reading {p}")
    adata = ad.read_h5ad(p)
    print(f"[build {cond}] {adata.n_obs:,} cells x {adata.n_vars:,} genes")
    adata = map_obs(adata, cond)
    missing = [g for g in genes if g not in adata.var_names]
    if missing:
        print(f"[build {cond}] WARNING {len(missing)} gene-list genes absent: {missing[:8]}")
    keep = [g for g in genes if g in adata.var_names]

    # normalise on the FULL gene space -- library size must come from all genes, not the
    # subset, or the counts-per-10k scaling is wrong.
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata = adata[:, keep].copy()
    print(f"[build {cond}] subset to {adata.n_vars:,} genes")

    adata = flatten_index_dtypes(adata)
    adata.write_h5ad(out)
    print(f"[build {cond}] wrote {out}  ({adata.n_obs:,} x {adata.n_vars:,})")
    verify_written(out)
    print(f"[build {cond}] perts={adata.obs['gene'].nunique() - 1} + non-targeting  "
          f"cell_type={sorted(adata.obs['cell_type'].unique())}  "
          f"gem_group={sorted(adata.obs['gem_group'].unique())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=["genes", "build"])
    ap.add_argument("--condition", choices=list(CONDS))
    ap.add_argument("--gene-list", default=str(ROOT / "data/state_data/cd4_perturb_wide_gene_list.txt"))
    ap.add_argument("--protect-file",
                    default=str(_protected_readouts_path()),
                    help="the shared protected readout list; all three models read this")
    ap.add_argument("--out-root", default=str(ROOT / "data" / "state_data"))
    ap.add_argument("--num-hvgs", type=int, default=5000)
    ap.add_argument("--min-cells", type=int, default=3,
                    help="drop genes seen in fewer cells; protected/perturbed exempt")
    ap.add_argument("--subsample", type=int, default=250_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None,
                    help="suffix for the output dataset dir; REQUIRED when --gene-list is "
                         "not the default, so a rebuild cannot clobber an existing dataset")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    default_gl = str(ROOT / "data/state_data/cd4_perturb_wide_gene_list.txt")
    if a.stage == "build" and a.gene_list != default_gl and not a.tag:
        raise SystemExit("refusing to build: --gene-list is non-default but no --tag given; "
                         "that would write over the existing cd4_perturb_wide_* dataset")
    if a.stage == "genes":
        stage_genes(a)
    else:
        if not a.condition:
            raise SystemExit("--condition is required for --stage build")
        stage_build(a)


if __name__ == "__main__":
    main()
