#!/usr/bin/env python
"""Is a core6 drop exhaustion-specific, or just transcription falling over?

Scores every perturbation on four panels with the SAME AUCell pipeline and the same gene
lists the earlier z-score analysis used (evaluate_runs.py SIGS), so the two are directly
comparable:

    core6     the exhaustion readout under test
    cyto      cytotoxicity   -- disjoint from core6, a clean control
    mem_eff   memory/effector -- disjoint from core6, a clean control
    treg      regulatory     -- SHARES CTLA4 and TIGIT with core6, so some correlation
                                with core6 is built in and it is NOT a clean control

A perturbation that lowers core6 by shutting transcription down lowers cyto and mem_eff
too. One that is exhaustion-specific does not. This matters because an earlier claim that
Mediator and SAGA were a clean positive result had to be retracted: tested on panel
z-scores they lowered the cyto and Treg panels equally. That test is repeated here on
AUCell scores, which do not share the z-score's centring problems.

Stim8hr + Stim48hr only; Rest has no usable signal.
"""
import argparse, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu

ROOT = "/athena/cayuga_0014/scratch/nic4030"
PANELS = ("core6", "cyto", "mem_eff", "treg", "activation")
CLEAN = ("cyto", "mem_eff")          # disjoint from core6
FAMILIES = {
    "SAGA": ["TADA2B","SGF29","SUPT20H","SUPT7L","TADA1","TAF6L","TAF13","TADA3",
             "KAT2A","KAT2B"],
    "Mediator": ["MED12","MED24","MED13","MED23","MED16","MED1","MED4","MED30"],
    "TCR signalosome": ["PLCG1","VAV1","CD247","LCP2","ZAP70","LAT","CD3D","CD3E","CD3G",
                        "ITK","LCK","PTPN6"],
    "INO80": ["NFRKB","INO80","ACTR5","ACTR8","INO80B","INO80C"],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=f"{ROOT}/results/aucell_panels")
    ap.add_argument("--de-stats", default=f"{ROOT}/data/marson2025_data/GWCD4i.DE_stats.h5ad")
    ap.add_argument("--min-de", type=int, default=100)
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--min-meas", type=int, default=4)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", default=f"{ROOT}/results/aucell_panels/specificity.csv")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import aucell_rank_perturbations as R

    sc = {}
    for p in PANELS:
        d = R.load(a.dir, a.de_stats, p, a.min_de, a.min_cells, ("Stim8hr", "Stim48hr"))
        t = R.rank(d)
        sc[p] = t[t.n_meas >= a.min_meas].set_index("pert").score
    c = pd.DataFrame(sc).dropna()
    print(f"\n{len(c):,} perturbations scored on all {len(PANELS)} panels\n")

    print("=== panel-panel correlation of the scores ===")
    print("(core6 vs a CLEAN panel near 0 => a core6 move is not a global move)")
    for p in PANELS[1:]:
        r, pv = spearmanr(c.core6, c[p])
        tag = "clean" if p in CLEAN else ("shares CTLA4/TIGIT" if p == "treg" else "")
        print(f"  core6 vs {p:11} rho {r:+.3f}  p={pv:.2g}   {tag}")

    # specificity margin: how much more core6 fell than the clean panels
    c["clean_mean"] = c[list(CLEAN)].mean(axis=1)
    c["margin"] = c.core6 - c.clean_mean
    print("\n=== complexes: panel medians (negative = signature reduced) ===")
    hdr = "  ".join(f"{p:>9}" for p in PANELS)
    print(f"{'group':>17} {'n':>4}  {hdr}  {'margin':>8}")
    named = sum(FAMILIES.values(), [])
    for k, genes in FAMILIES.items():
        s = c[c.index.isin(genes)]
        if len(s):
            row = "  ".join(f"{s[p].median():>+9.2f}" for p in PANELS)
            print(f"{k:>17} {len(s):>4}  {row}  {s.margin.median():>+8.2f}")
    bg = c[~c.index.isin(named)]
    row = "  ".join(f"{bg[p].median():>+9.2f}" for p in PANELS)
    print(f"{'background':>17} {len(bg):>4}  {row}  {bg.margin.median():>+8.2f}")

    for k, genes in FAMILIES.items():
        s = c[c.index.isin(genes)]
        if len(s) >= 3:
            u, pv = mannwhitneyu(s.margin, bg.margin, alternative="less")
            print(f"  {k:>15}: margin vs background  AUC {u/(len(s)*len(bg)):.3f}  p={pv:.3g}")

    print(f"\n=== top {a.top} core6 reducers, with the clean controls ===")
    t = c.sort_values("core6").head(a.top)
    print(t[list(PANELS) + ["margin"]].round(2).to_string())
    c.to_csv(a.out)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
