#!/usr/bin/env python
"""
Ranked prediction tables as PNGs: one file per screen x metric x cell class.

Replaces the stale rank_01_prediction_*.png pages, which predate the Cohen's d columns,
the validity rules, the treg exclusion, the self-consistency rule and the centring. Reads
run_summary_{cd4,cd8}.csv, so it always reflects whatever the summary table currently says.

    python plot_prediction_rank_tables.py                  -> results/cd4_perturb/analysis/scgpt/rankings/plots/prediction/
    python plot_prediction_rank_tables.py --metrics rho_d  -> just the d pages

Four pages per screen x cell class: rho_z, rho_d, auc_z, auc_d. Every page carries both
AUC columns regardless of which metric it ranks on.

Invalid rows are drawn, greyed, and sorted to the bottom with their reason, rather than
removed: a pretrained control sitting three places below the leader on rho_z is the whole
argument for why rho alone is not enough, and deleting it hides that.
"""
import os
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "results/cd4_perturb/analysis/scgpt/rankings/plots" / "prediction"

# validated palette: see references/palette.md; tint is categorical slot 1
INK, INK2, MUT, SURF, LINE = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#e6e5e1"
TINT = np.array([42, 120, 214]) / 255.0
BAD = "#e34948"

METRICS = {
    "rho_z": ("Spearman rho, cross-perturbation z", "rho_z", "p_z"),
    "rho_d": ("Spearman rho, gene-wise Cohen's d", "rho_d", "p_d"),
    "auc_z": ("Ranking AUC on the z score, P(favourable ranked above unfavourable)",
              "auc_z", None),
    "auc_d": ("Ranking AUC on the gene-wise Cohen's d, P(favourable above unfavourable)",
              "auc_d", None),
}
# Both AUCs are shown on EVERY page. They are the same statistic over two different
# scorings and they disagree materially (stim8hr_5e-6 on `all`: 0.685 z vs 0.594 d), so a
# page that ranked by d while showing only the z AUC was comparing different things in
# adjacent columns.
COLS = [("rho_z", "rho_z", "{:+.3f}"), ("p_z", "p_z", "{:.3f}"),
        ("rho_d", "rho_d", "{:+.3f}"), ("p_d", "p_d", "{:.3f}"),
        ("AUC_z", "auc_z", "{:.3f}"), ("AUC_d", "auc_d", "{:.3f}"),
        ("sd_d", "sd_d", "{:.3f}"), ("z~d", "z_vs_d", "{:+.2f}"),
        ("span", "core_span", "{:.2f}")]


def page(t, screen, metric, cls, out):
    title, key, pcol = METRICS[metric]
    t = t.copy()
    # Rank among the VALID rows only, so the numbers run 1..n without gaps. Ranking over
    # everything and then hiding the invalid ranks left holes (#1, #3, #7...) that read as
    # missing rows.
    t["_rank"] = np.nan
    t.loc[t.valid, "_rank"] = t.loc[t.valid, key].rank(ascending=False, method="min")
    t = t.sort_values(["valid", key], ascending=[False, False])
    n = len(t)
    fig_h = 0.30 * n + 2.1
    fig, ax = plt.subplots(figsize=(12.4, fig_h))
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF); ax.axis("off")
    # right-hand 20% is reserved for the invalid reason, which was being clipped
    xs = [0.010, 0.046, 0.300, 0.362, 0.424, 0.486, 0.548, 0.610, 0.667, 0.722, 0.775]
    hdr = ["#", "run"] + [c[0] for c in COLS]
    for x, h in zip(xs, hdr):
        ax.text(x, 1.0, h, fontsize=8.5, color=INK2, ha="left" if h == "run" else "right",
                va="bottom", transform=ax.transAxes, weight="medium")
    ax.plot([0, 1], [0.995, 0.995], color=LINE, lw=1.0, transform=ax.transAxes, clip_on=False)
    nv = int(t.valid.sum())
    for i, (_, r) in enumerate(t.iterrows()):
        y = 0.985 - (i + 0.75) / n * 0.985
        if r.valid:
            # darker = better; only valid rows get the rank tint
            f = 1 - (i / max(nv - 1, 1)) * 0.78
            ax.add_patch(plt.Rectangle((0, y - 0.004), 1, 0.9 / n, transform=ax.transAxes,
                                       color=np.clip(1 - (1 - TINT) * 0.30 * f, 0, 1),
                                       zorder=0, lw=0))
        txt = INK if r.valid else MUT
        ax.text(xs[0], y, f"{int(r._rank)}" if r.valid else "-", fontsize=8, color=txt,
                ha="right", transform=ax.transAxes)
        ax.text(xs[1], y, r.run, fontsize=8, color=txt, ha="left", transform=ax.transAxes,
                style="normal" if r.valid else "italic")
        for x, (_, col, fmt) in zip(xs[2:], COLS):
            v = r.get(col, np.nan)
            ax.text(x, y, "" if pd.isna(v) else fmt.format(v), fontsize=8,
                    color=txt, ha="right", transform=ax.transAxes)
        if not r.valid:
            why = str(r.invalid_reason)
            why = (why.split("(")[0].strip() if "(" in why else why)
            ax.text(0.79, y, why[:38], fontsize=6.5, color=BAD, ha="left",
                    transform=ax.transAxes)
        elif r.get("warn", False):
            ax.text(0.79, y, "warn: wide spread", fontsize=6.5, color="#eda100",
                    ha="left", transform=ax.transAxes)
    sig = ""
    if pcol:
        sig = f"   ·   {int((t[t.valid][pcol] < 0.05).sum())} of {nv} valid runs at p<0.05"
    fig.suptitle(f"{screen} · {cls} · ranked by {metric}\n{title}   "
                 f"({nv} valid of {n} runs{sig})",
                 fontsize=11.5, color=INK, x=0.012, ha="left", y=0.995)
    fig.text(0.012, 0.012, "greyed rows are invalid and unranked; reason at right. "
             "Darker shading = better rank. SE(rho)~0.13 at n~58 genes.",
             fontsize=7.5, color=MUT)
    fig.subplots_adjust(top=1 - 1.35 / fig_h, bottom=0.55 / fig_h, left=0.012, right=0.995)
    fig.savefig(out, dpi=170, facecolor=SURF)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", nargs="+", default=list(METRICS), choices=list(METRICS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out) if args.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    made = 0
    for screen, f in (("CD4 cd4_perturb", Path("" + os.environ.get("PROJECT_ROOT", ".") + "/results/cd4_perturb/analysis/scgpt/rankings") / "run_summary_cd4.csv"),
                      ("CD8 GSE119450", Path("" + os.environ.get("PROJECT_ROOT", ".") + "/results/cd8_gse119450/analysis/rankings") / "run_summary_cd8.csv")):
        if not f.exists():
            print(f"  skip {screen}: no {f.name}")
            continue
        t = pd.read_csv(f, dtype={"lr": str})
        tag = "cd4" if "cd4" in f.name else "cd8"
        for cls in sorted(t.cell_class.unique()):
            sub = t[t.cell_class == cls]
            if sub.empty:
                continue
            for m in args.metrics:
                p = out / f"{tag}_{cls}_{m}.png"
                page(sub, screen, m, cls, p)
                made += 1
                print(f"  wrote {p.relative_to(out.parents[2])}  "
                      f"({int(sub.valid.sum())}/{len(sub)} valid)")
    print(f"\n{made} figures -> {out}")


if __name__ == "__main__":
    main()
