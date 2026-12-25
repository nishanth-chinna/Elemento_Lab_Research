#!/usr/bin/env python
"""Panels from DONOR-LEVEL pseudobulk, not cell-level means.

Averaging over cells lets high-coverage patients dominate; that is what put CD2/CD3D/CD4
into the exh panel and left TOX out. Here each patient contributes one pseudobulk profile
per state, so every patient is weighted equally.

Selection: FDR < 0.05 (paired Wilcoxon across patients, BH) THEN rank by mean log1p-CP10K
difference. Significance decides membership; effect size decides order. Ranking on log2FC
or on FDR instead was tested and is worse -- log2FC picks unexpressed genes (median
expression rank 1,918 vs 138, only 3/25 inside the AUCell window) and FDR picks
housekeeping genes (ACTB, COX8A, MYL6: 10/25 vs 18/25 in a published exhaustion reference).
"""
import os
import argparse, json
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
CONTRASTS = {"exh": ("Exh",), "preexh": ("Pre-exh",), "exh_preexh": ("Exh", "Pre-exh"),
             "treg": ("Tregs",)}
LINEAGE = {"CD2", "CD3D", "CD3E", "CD3G", "CD4", "CD8A", "CD8B", "CKLF", "PTPRC", "CD5",
           "CD28", "LCK", "ZAP70", "LAT", "LCP2", "VAV1", "PLCG1", "CD247", "THEMIS",
           "ITK", "TRAC", "TRBC1", "TRBC2", "CD6", "CD7", "IL7R", "SELL", "CCR7"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--de-dir", default=str(ROOT / "results/cd4_perturb/analysis/pie/de_panels"))
    ap.add_argument("--sizes", default="10,15,20,25,30,40,50")
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--out-dir", default=str(ROOT / "data/panels/grid_pseudobulk"))
    a = ap.parse_args()

    import pandas as pd
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    sizes = [int(s) for s in a.sizes.split(",")]
    for name in CONTRASTS:
        f = Path(a.de_dir) / f"de_pseudobulk_{name}_vs_naive.csv"
        d = pd.read_csv(f)
        sig = d[(d.fdr_wilcoxon < a.fdr) & (d.mean_diff_pseudobulk > 0)]
        ranked = list(sig.sort_values("mean_diff_pseudobulk", ascending=False).gene)
        ranked_nl = [g for g in ranked if g not in LINEAGE]
        for tag, lst in (("", ranked), ("_nolin", ranked_nl)):
            for n in sizes:
                (out / f"{name}{n}{tag}_genes.txt").write_text("\n".join(lst[:n]) + "\n")
        print(f"[{name}] {len(sig):,} genes pass FDR<{a.fdr} and are UP; top 25:")
        print("   " + ", ".join(ranked[:25]))
        dropped = [g for g in ranked[:25] if g in LINEAGE]
        print(f"   lineage genes displaced by _nolin at n=25: {dropped or 'none'}")
    print(f"\nwrote {len(CONTRASTS) * len(sizes) * 2} panels to {out}")


if __name__ == "__main__":
    main()
