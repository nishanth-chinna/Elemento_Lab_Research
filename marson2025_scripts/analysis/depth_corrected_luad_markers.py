#!/usr/bin/env python
"""Depth-correct the LUAD CD4 exhaustion specificity ranking.

derive_luad_exhaustion_markers.py ranks genes by SPEC = (detection in exhausted clusters)
- (detection elsewhere). That is confounded by sequencing depth: exhausted cells are
sequenced deeper, detect more of everything, and so every broadly expressed gene scores
positive. Measured on its own output:

    rho(overall detection, spec) = +0.679   (+0.598 among the significant positives)
    housekeeping genes sit at a MEDIAN 84th percentile -- GAPDH 97th, FTL 98th, PPIA 97th
    CD4 ranks at the 100th percentile, CD3D 98th, TRAC 98th, LCK 98th

CD4 is the lineage marker of the compartment being split; it cannot be an exhaustion
marker, and its position at the very top is the clearest sign the metric is measuring
depth.

The correction compares each gene to a DETECTION-MATCHED background instead of to zero:
genes are binned by overall detection, and a gene's corrected score is its spec minus the
MEDIAN spec of its own bin. That is a raw difference, not a z-score -- no spread
denominator, consistent with the rest of this pipeline. A gene only survives if it is more
exhaustion-specific than other genes detected equally often.

    python depth_corrected_luad_markers.py --top 40
"""
import argparse
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = "/athena/cayuga_0014/scratch/nic4030"
HK = ["ACTB", "GAPDH", "B2M", "TMSB4X", "PTMA", "EEF1A1", "RPL13A", "RPS18", "UBC",
      "HSP90AB1", "PPIA", "YWHAZ", "TPT1", "FTL", "FTH1"]
LINEAGE = ["CD4", "CD3E", "CD3D", "TRAC", "PTPRC", "CD2", "LCK"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=f"{ROOT}/results/luad_cd4_exhaustion_markers_full.csv")
    ap.add_argument("--bins", type=int, default=40)
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--out", default=f"{ROOT}/results/luad_cd4_exhaustion_markers_depthcorr.csv")
    a = ap.parse_args()

    d = pd.read_csv(a.csv).dropna(subset=["spec", "det_target", "det_rest"])
    d["det_overall"] = (d.det_target + d.det_rest) / 2
    # equal-count bins on overall detection, so each gene is compared with genes detected
    # about as often as it is
    d["bin"] = pd.qcut(d.det_overall, a.bins, labels=False, duplicates="drop")
    d["spec_corr"] = d.spec - d.groupby("bin").spec.transform("median")

    print(f"{len(d):,} genes, {d.bin.nunique()} detection bins")
    print("\n=== did the correction work? ===")
    for col, lab in (("spec", "raw spec"), ("spec_corr", "depth-corrected")):
        r, _ = spearmanr(d.det_overall, d[col])
        hk = [100 * (d[col] < v).mean() for v in d.loc[d.names.isin(HK), col]]
        ln = [100 * (d[col] < v).mean() for v in d.loc[d.names.isin(LINEAGE), col]]
        print(f"  {lab:16} rho(detection, score) {r:+.3f}   "
              f"housekeeping median pct {np.median(hk):5.1f}   "
              f"lineage median pct {np.median(ln):5.1f}")

    sig = d[(d.pvals_adj < a.q)].sort_values("spec_corr", ascending=False)
    print(f"\n=== top {a.top} after depth correction (adj p<{a.q}) ===")
    print(sig.head(a.top)[["names", "spec", "spec_corr", "det_target", "det_rest"]]
             .round(4).to_string(index=False))
    gone = set(d.sort_values("spec", ascending=False).head(a.top).names) - \
           set(sig.head(a.top).names)
    new = set(sig.head(a.top).names) - set(d.sort_values("spec", ascending=False).head(a.top).names)
    print(f"\n  dropped out of the top {a.top} by the correction: {sorted(gone)}")
    print(f"\n  promoted into the top {a.top}: {sorted(new)}")
    d.sort_values("spec_corr", ascending=False).to_csv(a.out, index=False)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
