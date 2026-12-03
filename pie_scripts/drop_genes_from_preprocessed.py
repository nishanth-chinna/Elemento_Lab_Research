#!/usr/bin/env python
"""Rewrite a PIE preprocessed dir with some genes removed from the gene axis.

Needed because `pie train` requires a gene_text row for EVERY gene on the axis
(datamodule.gene_query_text raises on any miss), and our axis carries PuroR -- the
puromycin-resistance transgene from the CRISPR construct, which no human gene source
describes. Dropping it is cheaper than re-running prep.

Uses pie's own write_preprocessed so dtypes, shapes and array_sha256 stay valid.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

GENE_AXIS_ARRAYS = ("fold_changes.npy", "fdr.npy", "tested.npy", "lfc_true.npy", "delta_p.npy")
ROW_ARRAYS = ("ctx_ids.npy", "pert_ids.npy")
CTX_ARRAY = "ctrl_means.npy"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="existing preprocessed dir")
    ap.add_argument("--out", required=True, help="new preprocessed dir")
    ap.add_argument("--drop", nargs="+", required=True, help="gene symbols to remove")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    from pie.data.preprocessed import PreprocessedMeta, write_preprocessed

    src = Path(a.src)
    meta_raw = json.loads((src / "meta.json").read_text())
    genes: list[str] = list(meta_raw["genes"])
    drop = [g for g in a.drop if g in genes]
    missing = [g for g in a.drop if g not in genes]
    if missing:
        print(f"NOTE: not on the axis, nothing to drop: {missing}")
    if not drop:
        raise SystemExit("none of the requested genes are on the gene axis")

    keep_mask = np.array([g not in set(drop) for g in genes], dtype=bool)
    kept_genes = [g for g, k in zip(genes, keep_mask) if k]
    print(f"gene axis {len(genes)} -> {len(kept_genes)}; dropping {drop}")
    print(f"  dropped indices: {np.where(~keep_mask)[0].tolist()}")

    arrays: dict[str, np.ndarray] = {}
    for name in GENE_AXIS_ARRAYS:
        arr = np.load(src / name, mmap_mode="r")
        if arr.shape[1] != len(genes):
            raise SystemExit(f"{name}: {arr.shape[1]} cols != {len(genes)} genes")
        arrays[name] = np.ascontiguousarray(arr[:, keep_mask])
        print(f"  {name:18} {arr.shape} -> {arrays[name].shape}")
    arr = np.load(src / CTX_ARRAY)
    arrays[CTX_ARRAY] = np.ascontiguousarray(arr[:, keep_mask])
    print(f"  {CTX_ARRAY:18} {arr.shape} -> {arrays[CTX_ARRAY].shape}")
    for name in ROW_ARRAYS:
        arrays[name] = np.load(src / name)
        print(f"  {name:18} {arrays[name].shape} (unchanged)")

    meta_raw["genes"] = kept_genes
    meta_raw["num_genes"] = len(kept_genes)
    meta_raw["array_sha256"] = {}  # write_preprocessed refills these
    meta = PreprocessedMeta.model_validate(meta_raw)

    extra = {}
    ctx_file = src / "contexts.yaml"
    if ctx_file.exists():
        extra["contexts.yaml"] = ctx_file.read_bytes()

    out = write_preprocessed(
        Path(a.out), meta, arrays, overwrite=a.overwrite, extra_files=extra or None
    )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
