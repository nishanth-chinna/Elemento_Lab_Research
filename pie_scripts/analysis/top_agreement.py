#!/usr/bin/env python
"""Top-of-list agreement between the 9 rankings: overlap@k, RBO, and rho on the union top-50.

Spearman over all ~4,440 perturbations is dominated by the bulk and says little about the
part anyone acts on. RBO (rank-biased overlap) weights depth geometrically, so it answers
"do these agree where it matters". rho on the union of top-50s is reported too, but it is a
restricted-range correlation and biased low -- read it as a floor, not an estimate.
"""
import os
import argparse, itertools, json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
SHORT = {"luad_exh": "Exh", "luad_preexh": "PreExh", "luad_exh_preexh": "Pooled"}


def rbo(a, b, p=0.9, depth=200):
    """Rank-biased overlap. p=0.9 puts ~86% of the weight in the top 10."""
    A, B, s, total = set(), set(), 0.0, 0.0
    for d in range(1, min(depth, len(a), len(b)) + 1):
        A.add(a[d - 1]); B.add(b[d - 1])
        w = p ** (d - 1)
        s += w * len(A & B) / d
        total += w
    return (1 - p) * s / ((1 - p) * total) if total else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=str(ROOT / "results/cd4_perturb/analysis/pie/"
                                                "luad_cd4_perturb_shared_lr1e4_30k/pb_solved"))
    ap.add_argument("--ks", default="10,25,50,100")
    ap.add_argument("--p", type=float, default=0.9)
    ap.add_argument("--mrfile", default=str(ROOT / "data/panels/maxrank_pseudobulk_ctrlauc50.json"))
    ap.add_argument("--suffix", default="", help="CSV name suffix")
    ap.add_argument("--out", default=str(ROOT / "results/cd4_perturb/analysis/pie/"
                                                "agreement_heatmaps_pseudobulk.png"))
    a = ap.parse_args()

    D = Path(a.dir)
    MR = {tuple(k.split("|")): v for k, v in json.loads(Path(a.mrfile).read_text()).items()}
    S = {}
    for (p_, c), mr in MR.items():
        d = pd.read_csv(D / f"aucell_{p_}{a.suffix}.csv")
        d = d[(d.context == c) & (d.max_rank == mr)]
        S[f"{p_}/{SHORT[c]}"] = d.set_index("perturbation").delta_aucell
    keys = [f"{p_}/{SHORT[c]}" for p_ in ("exh25", "preexh25", "exh_preexh25")
            for c in ("luad_exh", "luad_preexh", "luad_exh_preexh")]
    ks = [int(x) for x in a.ks.split(",")]

    n = len(keys)
    R = np.eye(n); B = np.ones((n, n))
    w = max(len(k) for k in keys)
    hdr = "  ".join(f"ov@{k}".rjust(7) for k in ks)
    print(f"{'pair':<{w*2+5}}  {hdr}  {'RBO':>6}  {'rho(all)':>8}  {'rho(top50u)':>11}")
    for i, j in itertools.combinations(range(len(keys)), 2):
        x, y = S[keys[i]], S[keys[j]]
        ix = x.index.intersection(y.index)
        ov = [len(set(x.nsmallest(k).index) & set(y.nsmallest(k).index)) for k in ks]
        r = rbo(list(x.nsmallest(200).index), list(y.nsmallest(200).index), a.p)
        uni = sorted(set(x.nsmallest(50).index) | set(y.nsmallest(50).index))
        uni = [g for g in uni if g in ix]
        rho_u = spearmanr(x[uni], y[uni])[0] if len(uni) > 8 else float("nan")
        R[i, j] = R[j, i] = spearmanr(x[ix], y[ix])[0]
        B[i, j] = B[j, i] = r
        print(f"{keys[i]:<{w}} / {keys[j]:<{w}}  "
              + "  ".join(f"{o}/{k}".rjust(7) for o, k in zip(ov, ks))
              + f"  {r:6.3f}  {R[i, j]:+8.3f}  {rho_u:+11.3f}")
    heatmaps(keys, R, B, a.out, a.p)


def heatmaps(keys, R, B, out, p):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(keys)
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 8.6))
    # one scale for both panels so the two measures can be read against each other
    VMIN, VMAX, CMAP = 0.0, 1.0, "viridis"
    for ax, M, ttl in (
            (axes[0], R, "Spearman rho, all ~4,440 perturbations"),
            (axes[1], B, f"RBO (p={p}), top-weighted agreement")):
        im = ax.imshow(M, cmap=CMAP, vmin=VMIN, vmax=VMAX)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(keys, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(keys, fontsize=8)
        for i in range(n):
            for j in range(n):
                v = M[i, j]
                ax.text(j, i, "\u2014" if i == j else f"{v:.2f}", ha="center", va="center",
                        fontsize=7.5, color="white" if v < 0.55 else "#111")
        ax.set_title(ttl, fontsize=11, weight="bold", pad=10)
        fig.colorbar(im, ax=ax, shrink=0.78)
    fig.suptitle("Agreement between the 9 panel x cell-subset rankings  |  each at the maxRank "
                 "solved so ctrl AUCell = 0.50", fontsize=12, weight="bold", y=0.99)
    fig.text(.5, .005, "Left: rank correlation over every scored perturbation -- what the "
             "readout agrees on overall.   Right: rank-biased overlap, which weights the top "
             "of the list geometrically.\nHigh rho with low RBO means the bulk ordering agrees "
             "while the head of the list does not.", ha="center", fontsize=8.6, color="#444")
    fig.tight_layout(rect=[0, 0.11, 1, 0.95])
    from pathlib import Path as _P
    _P(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=175, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
