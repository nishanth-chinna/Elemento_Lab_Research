#!/usr/bin/env python
"""Sort a STATE h5ad so each (cell_type, perturbation) group is one contiguous run.

cell_load's `use_consecutive_loading` requires it, and without it every 512-cell set is
512 random row reads: measured 16 s/step on Lustre vs 2.08 s/step on a dataset 100x
smaller. cell_type is constant within these files (one condition each), so sorting on the
perturbation column is sufficient. Order WITHIN a group is left as-is; the sampler shuffles.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_state_wide import flatten_index_dtypes, verify_written  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--pert-col", default="gene")
    ap.add_argument("--cell-type-col", default="cell_type")
    ap.add_argument("--batch-col", default=None,
                    help="include as the PRIMARY key, for basal_mapping_strategy=batch "
                         "(cell_load then groups by (batch, cell_type, pert))")
    ap.add_argument("--out", help="default: rewrite in place via a .tmp file")
    a = ap.parse_args()

    import anndata as ad

    src = Path(a.h5ad)
    dst = Path(a.out) if a.out else src
    tmp = dst.with_suffix(".sorting.tmp.h5ad")

    print(f"reading {src}", flush=True)
    adata = ad.read_h5ad(src)
    pert = adata.obs[a.pert_col].astype(str).values
    ct = adata.obs[a.cell_type_col].astype(str).values
    bt = (adata.obs[a.batch_col].astype(str).values if a.batch_col
          else np.zeros(len(pert), dtype="U1"))
    n_groups = len(set(zip(bt, ct, pert)))

    def runs(b, c, p):
        return 1 + int(((b[1:] != b[:-1]) | (c[1:] != c[:-1]) | (p[1:] != p[:-1])).sum())

    before = runs(bt, ct, pert)
    # lexsort is stable, so cells keep their relative order inside a group
    order = np.lexsort((pert, ct, bt))
    after = runs(bt[order], ct[order], pert[order])
    _k = "(batch,cell_type,pert)" if a.batch_col else "(cell_type,pert)"
    print(f"  {adata.n_obs:,} cells, {n_groups:,} {_k} groups", flush=True)
    print(f"  contiguous runs: {before:,} before -> {after:,} after "
          f"(target {n_groups:,}; {before / n_groups:.1f} random seeks per group before)",
          flush=True)
    if after != n_groups:
        sys.exit(f"FATAL: sort left {after} runs for {n_groups} groups")
    if before == n_groups:
        print("  already sorted; nothing to do")
        return

    adata = adata[order].copy()
    adata = flatten_index_dtypes(adata)
    adata.write_h5ad(tmp)
    verify_written(tmp)
    tmp.replace(dst)
    print(f"  wrote {dst}", flush=True)


if __name__ == "__main__":
    main()
