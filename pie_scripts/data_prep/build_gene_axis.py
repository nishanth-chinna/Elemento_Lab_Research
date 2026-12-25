#!/usr/bin/env python
"""Write an explicit PIE gene axis: the DE-tested genes PLUS a protected gene panel.

prep's default axis is `h5ad var order restricted to genes named by the label tables`
(prep/labels.py default_gene_axis), so a gene the DE stage never tested in any context
falls off the axis entirely and the model can never predict it. Passing this file as
`genes=` keeps the panel on the axis regardless. A forced gene with no DE rows is encoded
as untested (fc=0, fdr=1.0, tested=False, lfc=NaN) and still gets a delta_p, which is
computed from the expression h5ad for every axis gene.

Order follows h5ad var order, matching default_gene_axis, which is never sorted.
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np

# Published CD4 exhaustion signature (PMC11722343 table T4). LRMP is queried as IRAG2,
# its current HGNC symbol. LIMS1/MYO7A/BHLHE40-AS1/LINC00892 are absent from the
# reference and cannot be recovered.
PUB39 = [
    "CXCL13", "PDCD1", "ALOX5AP", "FKBP5", "RBPJ", "NR3C1", "ID2", "ITM2A", "CCL4",
    "IRAG2", "RNF19A", "MTHFD2", "IFNG", "YWHAQ", "BHLHE40-AS1", "SMCO4", "RGS2",
    "RGS1", "IL6ST", "TOX", "BTLA", "CD200", "ZBED2", "TNFSF8", "CTLA4", "LINC00892",
    "SNX9", "COTL1", "ITPR1", "DUSP4", "MYO7A", "NAP1L4", "IL21", "LIMS1", "CREG1",
    "SRGN", "DTHD1", "PTPN13", "TMEM243", "LRMP",
]
# Perturbation targets we must be able to read out as genes too.
EXTRA = ["LAG3", "HAVCR2", "TIGIT", "LAYN", "ENTPD1", "TNFRSF9", "ENTPD1", "BATF", "GZMB"]


def h5ad_var_order(h5ad_files: list[str]) -> list[str]:
    """First-seen union of var names across the files, in file order."""
    import h5py
    from anndata.io import read_elem
    import pandas as pd

    seen: dict[str, None] = {}
    for path in h5ad_files:
        with h5py.File(path, "r") as h5:
            var = read_elem(h5["var"])
        if not isinstance(var, pd.DataFrame):
            raise TypeError(f"{path}: var is not a DataFrame")
        for name in var.index.astype(str):
            seen.setdefault(name, None)
    return list(seen)


def de_gene_set(parquets: list[str], gene_col: str) -> set[str]:
    """Distinct gene symbols named by the DE tables (columnar read, no full load)."""
    import pyarrow.parquet as pq

    out: set[str] = set()
    for path in parquets:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1_000_000, columns=[gene_col]):
            out.update(batch.column(gene_col).to_pylist())
    out.discard(None)
    return out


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--de-glob", required=True, help="DE parquets, e.g. '<dir>/de/*.parquet'")
    ap.add_argument("--h5ad-glob", required=True, help="expression h5ads, same glob prep gets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gene-col", default="feature", help="pie_process label format")
    ap.add_argument("--protect", nargs="*", default=None, help="override the protected panel")
    ap.add_argument("--protect-file",
                    default=str(_protected_readouts_path()),
                    help="the shared protected readout list; all three models read this")
    a = ap.parse_args()

    de_files = sorted(glob.glob(a.de_glob))
    h5 = sorted(glob.glob(a.h5ad_glob))
    if not de_files or not h5:
        raise SystemExit(f"no inputs: de={de_files}, h5ad={h5}")
    if a.protect is not None:
        protect = list(dict.fromkeys(a.protect))
    elif a.protect_file and Path(a.protect_file).is_file():
        protect = list(dict.fromkeys(l.strip() for l in open(a.protect_file)
                                     if l.strip() and not l.startswith("#")))
    else:
        protect = list(dict.fromkeys(PUB39 + EXTRA))

    var = h5ad_var_order(h5)
    var_set = set(var)
    de_genes = de_gene_set(de_files, a.gene_col)
    default_axis = [g for g in var if g in de_genes]

    protect_in_var = [g for g in protect if g in var_set]
    protect_absent = [g for g in protect if g not in var_set]
    forced = [g for g in protect_in_var if g not in de_genes]

    keep = de_genes | set(protect_in_var)
    axis = [g for g in var if g in keep]

    print(f"h5ad var              : {len(var):,}")
    print(f"named by the DE tables: {len(de_genes):,}")
    print(f"default axis would be : {len(default_axis):,}")
    print(f"protected panel       : {len(protect)} ({len(protect_in_var)} in var)")
    print(f"  FORCED on (no DE rows anywhere): {forced if forced else 'none'}")
    print(f"  absent from the reference      : {protect_absent if protect_absent else 'none'}")
    print(f"final axis            : {len(axis):,}  (+{len(axis) - len(default_axis)} vs default)")
    missing = [g for g in protect_in_var if g not in set(axis)]
    if missing:
        raise SystemExit(f"BUG: protected genes not on the final axis: {missing}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(axis) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
