#!/usr/bin/env python
"""CELL-level train/val/test split for the wide CD4 STATE datasets, all 3 contexts kept.

Every perturbation, donor and context appears in all three splits; the held-out axis is
CELLS. This is a "known perturbation, unseen target cells" evaluation -- NOT a held-out
perturbation test, which STATE's one-hot encoder cannot do, and not a context holdout.

cell_load has no obs-column cell split: it assigns splits per perturbation (fewshot) or per
cell type (zeroshot), and the fewshot branch is strictly exclusive. So the split has to be
three datasets over disjoint CELL subsets, declared via the zeroshot branch with the SAME
cell-type strings in all three, which keeps every context embedding training normally.

Caveat to report, not hide: cell_load sends each val/test dataset's CONTROL cells to train
("adding all observational data to train"). Controls are shared with training by design;
what is held out is the perturbed target cells.

  --stage split --condition <cond>   one job per condition, writes into the shared dirs
  --stage toml                       emit the TOML once all conditions are present
"""
from __future__ import annotations
import os

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_state_wide import CONDS, flatten_index_dtypes, verify_written  # noqa: E402

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))


def stage_split(a):
    import anndata as ad

    cond = a.condition
    # --in-tag selects a rebuilt dataset (build_state_wide.py --tag), so a split can be
    # taken from a different gene axis without touching the original one.
    t = f"_{a.in_tag}" if a.in_tag else ""
    src = Path(a.data_root) / f"cd4_perturb_wide{t}_{cond}" / f"cd4_perturb_wide{t}_{cond}.h5ad"
    if not src.exists():
        sys.exit(f"FATAL: {src} not found -- run build_state_wide.py --stage build first")
    out_root = Path(a.data_root) / a.out_name
    print(f"source : {src}", flush=True)
    adata = ad.read_h5ad(src)
    pert = adata.obs["gene"].astype(str).values
    batch = adata.obs["gem_group"].astype(str).values
    ctypes = sorted(set(adata.obs["cell_type"].astype(str)))
    print(f"cells  : {adata.n_obs:,} x {adata.n_vars:,}  perts {len(set(pert))-1}+ctrl  "
          f"batches {len(set(batch))}  cell types {ctypes}", flush=True)

    # Stratify on (perturbation x batch): every perturbation AND every gem_group must land
    # in all three splits, or its one-hot column never trains.
    rng = np.random.default_rng(a.seed)
    split = np.empty(adata.n_obs, dtype=object)
    if 1.0 - a.val_frac - a.test_frac <= 0:
        sys.exit("FATAL: val-frac + test-frac must be < 1")
    order = np.lexsort((batch, pert))
    po, bo = pert[order], batch[order]
    newgrp = np.r_[True, (po[1:] != po[:-1]) | (bo[1:] != bo[:-1])]
    bounds = np.r_[np.flatnonzero(newgrp), len(order)]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        idx = order[lo:hi].copy()
        rng.shuffle(idx)
        n = len(idx)
        n_val = int(round(n * a.val_frac))
        n_test = int(round(n * a.test_frac))
        while n_val + n_test >= n and (n_val + n_test) > 0:
            if n_test >= n_val:
                n_test -= 1
            else:
                n_val -= 1
        split[idx[:n_val]] = "val"
        split[idx[n_val:n_val + n_test]] = "test"
        split[idx[n_val + n_test:]] = "train"
    assert not any(s is None for s in split), "unassigned cells"

    for s in ("train", "val", "test"):
        d = out_root / s
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{a.out_name}_{s}_{cond}.h5ad"
        if f.exists() and not a.overwrite:
            sys.exit(f"FATAL: {f} exists; pass --overwrite")
        sub = adata[split == s].copy()
        sub = flatten_index_dtypes(sub)
        sub.write_h5ad(f)
        g = sub.obs["gene"].astype(str)
        print(f"  {s:5} {sub.n_obs:>9,} cells  perts {g.nunique()-1:>5}+ctrl  "
              f"batches {sub.obs['gem_group'].nunique()}  -> {f.name}", flush=True)
        verify_written(f)
        del sub

    # A perturbation absent from train keeps a random-init embedding -- the exact failure
    # this split exists to avoid.
    for s in ("train", "val", "test"):
        p = pert[split == s]
        missing = sorted((set(pert) - {a.control}) - set(p))
        print(f"  coverage {s:5}: {len(missing)} perturbations absent"
              + (f" e.g. {missing[:5]}" if missing else ""))


def stage_toml(a):
    out_root = Path(a.data_root) / a.out_name
    present = {}
    for s in ("train", "val", "test"):
        fs = sorted((out_root / s).glob("*.h5ad")) if (out_root / s).is_dir() else []
        present[s] = [f.name for f in fs]
        if not fs:
            sys.exit(f"FATAL: no h5ad in {out_root / s}")
    conds = [c for c in CONDS
             if all(any(c in n for n in present[s]) for s in ("train", "val", "test"))]
    print(f"conditions present in all splits: {conds}")
    if not conds:
        sys.exit("FATAL: no condition is present in all three splits")

    base = a.out_name
    toml = out_root / f"{base}.toml"
    L = ["# Generated by make_cellsplit_state_wide.py -- CELL-level split.",
         "# Every perturbation, donor and context appears in train, val and test; the",
         "# held-out axis is CELLS. NOT a held-out-perturbation test and NOT a context",
         "# holdout. cell_load sends val/test CONTROL cells to train, so controls are",
         "# shared by design; the perturbed target cells are what is held out.",
         "", "[datasets]"]
    for s in ("train", "val", "test"):
        L.append(f'{base}_{s} = "{out_root / s}/"')
    L += ["", "[training]", f'{base}_train = "train"', "", "[zeroshot]"]
    # One key per (dataset, cell type). A single "[zeroshot]" table with quoted sub-headers
    # would parse as new top-level tables and every cell would fall through to train.
    for s in ("val", "test"):
        for c in conds:
            L.append(f'"{base}_{s}.{c}" = "{s}"')
    toml.write_text("\n".join(L) + "\n")

    import tomllib
    cfg = tomllib.loads(toml.read_text())
    want = {f"{base}_{s}.{c}" for s in ("val", "test") for c in conds}
    got = set(cfg.get("zeroshot", {}))
    if got != want:
        sys.exit(f"FATAL: TOML zeroshot parsed as {got}, expected {want}")
    print(f"wrote {toml}")
    print(f"  datasets  : {list(cfg['datasets'])}")
    print(f"  training  : {cfg['training']}")
    print(f"  zeroshot  : {cfg['zeroshot']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["split", "toml"])
    ap.add_argument("--condition", choices=list(CONDS))
    ap.add_argument("--data-root", default=str(ROOT / "data" / "state_data"))
    ap.add_argument("--out-name", default="cd4_perturb_wide_cs")
    ap.add_argument("--in-tag", default=None,
                    help="build tag of the source dataset; REQUIRED when --out-name is "
                         "non-default so a split cannot overwrite the original")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--test-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--control", default="non-targeting")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.stage == "toml":
        stage_toml(a)
    else:
        if not a.condition:
            sys.exit("--condition is required for --stage split")
        stage_split(a)


if __name__ == "__main__":
    main()
