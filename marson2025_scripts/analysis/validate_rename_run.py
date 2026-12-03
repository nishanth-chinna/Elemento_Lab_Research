"""
Compare a predict run against a pre-rename baseline snapshot.

The renames, docstring rewrites, comment edits and import move were all meant to be
behaviour-neutral, so every column that existed before must come back bit-identical (up to
float tolerance). Three things are expected to differ and are reported separately rather
than as failures: the `*_centred` columns added by candidate-median centring, the new
per_cell_transport_genes.npz, and file mtimes.

  python3 validate_rename_run.py --baseline <dir> --new <dir>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_NEW_SUFFIX = "_centred"
EXPECTED_NEW_FILES = {"per_cell_transport_genes.npz"}
TOL = 1e-9


def csv_map(root: Path):
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*.csv")}


def compare_frame(a: pd.DataFrame, b: pd.DataFrame, rel: str):
    """Differences in a's columns as they appear in b. Returns (problems, new_cols)."""
    problems = []
    new_cols = [c for c in b.columns if c not in a.columns]
    unexpected_new = [c for c in new_cols if not c.endswith(EXPECTED_NEW_SUFFIX)]
    if unexpected_new:
        problems.append(f"unexpected new columns: {unexpected_new}")
    missing = [c for c in a.columns if c not in b.columns]
    if missing:
        problems.append(f"columns LOST: {missing}")
    if len(a) != len(b):
        problems.append(f"row count {len(a)} -> {len(b)}")
        return problems, new_cols

    # Sort both the same way so a change in output ordering is not read as a value change;
    # ordering is cosmetic, the values are not.
    key = "perturbation" if "perturbation" in a.columns and "perturbation" in b.columns else None
    if key:
        a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)

    for col in a.columns:
        if col not in b.columns:
            continue
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            both_nan = np.isnan(xv) & np.isnan(yv)
            diff = np.abs(xv - yv)
            diff[both_nan] = 0.0
            nan_flip = int((np.isnan(xv) != np.isnan(yv)).sum())
            if nan_flip:
                problems.append(f"{col}: {nan_flip} NaN appeared/disappeared")
            worst = float(np.nanmax(diff)) if diff.size else 0.0
            if worst > TOL:
                problems.append(f"{col}: max |diff| {worst:.3e}")
        else:
            ne = int((x.astype(str) != y.astype(str)).sum())
            if ne:
                problems.append(f"{col}: {ne} string values differ")
    return problems, new_cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--new", required=True, type=Path)
    ap.add_argument("--show", type=int, default=25, help="how many differing files to print")
    args = ap.parse_args()

    base, new = csv_map(args.baseline), csv_map(args.new)
    only_base = sorted(set(base) - set(new))
    only_new = sorted(set(new) - set(base))
    shared = sorted(set(base) & set(new))

    print(f"baseline {args.baseline}")
    print(f"new      {args.new}\n")
    print(f"CSVs: {len(base)} baseline, {len(new)} new, {len(shared)} shared")
    if only_base:
        print(f"\nMISSING from the new run ({len(only_base)}):")
        for p in only_base[:args.show]:
            print(f"  {p}")
    if only_new:
        print(f"\nonly in the new run ({len(only_new)}):")
        for p in only_new[:args.show]:
            print(f"  {p}")

    bad, new_col_files, unreadable = {}, 0, []
    for rel in shared:
        try:
            a = pd.read_csv(base[rel], dtype={"lr": str})
            b = pd.read_csv(new[rel], dtype={"lr": str})
        except Exception as e:
            unreadable.append((rel, str(e)[:80]))
            continue
        problems, new_cols = compare_frame(a, b, rel)
        if new_cols:
            new_col_files += 1
        if problems:
            bad[rel] = problems

    print(f"\n{'-'*64}")
    print(f"identical (within {TOL:g}): {len(shared) - len(bad) - len(unreadable)} / {len(shared)}")
    print(f"files gaining only expected '{EXPECTED_NEW_SUFFIX}' columns: {new_col_files}")
    if unreadable:
        print(f"unreadable: {len(unreadable)}")
        for rel, err in unreadable[:5]:
            print(f"  {rel}: {err}")
    if bad:
        print(f"\nDIFFERENCES in {len(bad)} file(s):")
        for rel, problems in list(bad.items())[:args.show]:
            print(f"\n  {rel}")
            for p in problems[:6]:
                print(f"    - {p}")
        if len(bad) > args.show:
            print(f"\n  ... and {len(bad)-args.show} more")
    else:
        print("\nNo value differences. The renames are behaviour-neutral.")

    # The transport store is new, so check it rather than diff it.
    print(f"\n{'-'*64}")
    for npz_name in EXPECTED_NEW_FILES:
        hits = list(args.new.rglob(npz_name))
        if not hits:
            print(f"{npz_name}: NOT WRITTEN")
            continue
        z = np.load(hits[0], allow_pickle=True)
        print(f"{npz_name}  ({hits[0].stat().st_size/1e6:.1f} MB)")
        for k in z.files:
            print(f"  {k:16s} {z[k].shape}")
        cells = z["cells"]
        print(f"  perturbations {cells.shape[0]}, pool {cells.shape[1]}, genes {cells.shape[2]}")
        print(f"  all-NaN gene columns in cells: "
              f"{int(np.isnan(cells).all(axis=(0,1)).sum())} of {cells.shape[2]}")
        print(f"  ctrl_observed all-NaN columns: "
              f"{int(np.isnan(z['ctrl_observed']).all(0).sum())} of {z['ctrl_observed'].shape[1]}")
        if z["pool_cell_ids"].shape[0] != cells.shape[1]:
            print(f"  WARNING: pool_cell_ids {z['pool_cell_ids'].shape[0]} != pool {cells.shape[1]}")

    raise SystemExit(1 if (bad or only_base) else 0)


if __name__ == "__main__":
    main()
