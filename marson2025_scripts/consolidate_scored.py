#!/usr/bin/env python
"""Merge every scored AUCell directory into ONE, keyed on (pert, donor, condition).

Scoring runs were split across directories because each run added panels and wrote
somewhere new -- scored_loo, scored_dropone, scored_pub, aucell_panels, aucell_panels2,
aucell_exh8. There is no reason for that: every run used the same eight Stim files, the
same cell pool, the same --min-cells and the same per-file NTC definition, so the panels
are columns of one table and belong in one place.

Merging on (pert, donor, condition) rather than concatenating rows, because the runs
differ in WHICH PANELS they scored, not which perturbations. Where two directories hold
the same panel the first one wins and the duplicate is dropped; a disagreement would mean
the runs were not comparable, so the check is printed rather than silently resolved.
"""
import argparse, glob, os, shutil
import numpy as np, pandas as pd

ROOT = "/athena/cayuga_0014/scratch/nic4030"
KEY = ["pert", "donor", "condition"]
DEFAULT_SRC = [f"{ROOT}/results/aucell/scored_loo",
               f"{ROOT}/results/aucell/scored_dropone",
               f"{ROOT}/results/aucell/scored_pub"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", default=DEFAULT_SRC)
    ap.add_argument("--dest", default=f"{ROOT}/results/aucell/scored_loo")
    ap.add_argument("--check-dupes", action="store_true",
                    help="compare panels present in more than one source instead of "
                         "silently keeping the first")
    ap.add_argument("--apply", action="store_true",
                    help="write the merged CSVs; without it, only report")
    a = ap.parse_args()

    bases = set()
    for d in a.src:
        for f in glob.glob(os.path.join(d, "aucell_D*_*.csv")):
            if "_cells_" not in f:
                bases.add(os.path.basename(f))
    bases = sorted(bases)
    print(f"{len(bases)} files across {len(a.src)} source directories")

    for b in bases:
        frames, origin = [], {}
        for d in a.src:
            p = os.path.join(d, b)
            if os.path.exists(p):
                df = pd.read_csv(p)
                frames.append((d, df))
                for c in df.columns:
                    origin.setdefault(c, d)
        if not frames:
            continue
        merged = frames[0][1]
        dupes = []
        for d, df in frames[1:]:
            new = [c for c in df.columns if c in KEY or c not in merged.columns]
            dup = [c for c in df.columns
                   if c not in KEY and c in merged.columns and c.endswith("_mean")]
            if dup and a.check_dupes:
                m = merged[KEY + dup].merge(df[KEY + dup], on=KEY, suffixes=("_a", "_b"))
                for c in dup:
                    delta = (m[f"{c}_a"] - m[f"{c}_b"]).abs().max()
                    if delta > 1e-6:
                        dupes.append((c, d, float(delta)))
            merged = merged.merge(df[new], on=KEY, how="outer")
        panels = sorted(c[:-5] for c in merged.columns
                        if c.endswith("_mean") and not c.startswith("ntc_"))
        print(f"  {b:28} {len(merged):>7,} rows  {len(panels):>2} panels")
        if dupes:
            for c, d, delta in dupes:
                print(f"      DISAGREEMENT {c} vs {d}: max |diff| {delta:.3g}")
        if a.apply:
            os.makedirs(a.dest, exist_ok=True)
            merged.to_csv(os.path.join(a.dest, b), index=False)

    if a.apply:
        print(f"\nwritten to {a.dest}")
    else:
        print("\n(dry run -- pass --apply to write)")
        print("panels that would be present:")
        p0 = pd.read_csv(os.path.join(
            [d for d in a.src if os.path.exists(os.path.join(d, bases[0]))][0], bases[0]))
        print("  from the first source only; run with --apply then re-read to see all")


if __name__ == "__main__":
    main()
