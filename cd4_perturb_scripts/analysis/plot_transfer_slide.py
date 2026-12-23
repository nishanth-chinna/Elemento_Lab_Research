#!/usr/bin/env python
"""Slide figure: where does the prediction land on the expression scale?

The claim is POSITIONAL -- the model, shown LUAD cells, returns the CD4 SCREEN control value --
so the form is a number line per gene, not a table. Overlap is the evidence: the "LUAD
predicted" marker sits on top of "CD4 screen control" and far from "LUAD control".

Predicted markers are the MEAN over all 544 knockdowns with a +/-1 SD bar, which is the
strongest honest statement available: whichever of the 544 genes you knock down, the
prediction lands in the same place. The two control markers are fixed measured baselines.

Colour encodes DATASET identity (2 categorical slots, blue=CD4 screen / orange=LUAD, the
documented theme's adjacent pair); fill encodes measured-vs-predicted. Two channels rather
than a 4-way palette, so the pairing stays readable and nothing rests on hue alone.
"""
import os
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, PLANE = "#fcfcfb", "#f9f9f7"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
SCREEN, LUAD = "#2a78d6", "#eb6834"      # categorical slots 1 and 2
FONT = {"family": ["DejaVu Sans"]}


def main():
    HERE = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--by-gene-csv", default="" + os.environ.get("PROJECT_ROOT", ".") + "/results/cd4_perturb/analysis/scgpt/transfer/CBLB/transfer_CBLB_exhaustion_by_gene.csv")
    ap.add_argument("--genes", default="RGS1,IL7R")
    ap.add_argument("--out", default="" + os.environ.get("PROJECT_ROOT", ".") + "/results/cd4_perturb/analysis/scgpt/transfer/plots/transfer_slide.png")
    a = ap.parse_args()

    A = pd.read_csv(a.by_gene_csv)
    genes = [g.strip() for g in a.genes.split(",") if g.strip()]
    rows = []
    for g in genes:
        s = A[A.gene == g]
        if s.empty:
            raise SystemExit(f"gene {g!r} not in {a.by_gene_csv}")
        rows.append(dict(gene=g, panel=s.gene_type.iloc[0], n=len(s),
                         mc=s.screen_control.iloc[0], lc=s.luad_control.iloc[0],
                         mp=s.screen_predicted.mean(), mp_sd=s.screen_predicted.std(),
                         lp=s.luad_predicted.mean(), lp_sd=s.luad_predicted.std()))
    R = pd.DataFrame(rows)

    n = len(R)
    # One ROW per quantity. The three that nearly coincide (CD4 screen control, CD4 screen predicted,
    # LUAD predicted) cannot be labelled in place without colliding, and separating them
    # vertically is also what makes the alignment legible: read DOWN the figure and three of
    # the four markers sit on the same vertical.
    ROWS = [("LUAD control", "what the model was shown", LUAD, False, "lc", None),
            ("LUAD predicted", "what it returned", LUAD, True, "lp", "lp_sd"),
            ("CD4 screen control", "training-set baseline", SCREEN, False, "mc", None),
            ("CD4 screen predicted", "same model, CD4 screen cells", SCREEN, True, "mp", "mp_sd")]
    fig_w, PH = 10.4, 2.62
    fig_h = 1.05 + n * PH + 0.60
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200, facecolor=PLANE)

    for i, r in enumerate(R.itertuples()):
        bot = (0.60 + (n - 1 - i) * PH) / fig_h
        ax = fig.add_axes([0.235, bot, 0.735, (PH - 0.80) / fig_h])
        ax.set_facecolor(SURFACE)
        vals = [r.mc, r.lc, r.mp, r.lp]
        lo, hi = min(vals), max(vals); span = max(hi - lo, 1e-6)
        ax.set_xlim(lo - 0.13 * span, hi + 0.17 * span)
        ax.set_ylim(-0.75, len(ROWS) - 0.25)
        for sp in ("top", "left", "right"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(BASELINE); ax.spines["bottom"].set_linewidth(1.2)
        ax.set_yticks([]); ax.tick_params(axis="x", colors=MUTED, labelsize=8.5, length=3)
        ax.set_xlabel("mean expression (log-normalised)", color=MUTED, fontsize=8.5, labelpad=3)

        # vertical guide at the training-set baseline: the value the predictions land on
        ax.axvline(r.mc, color=SCREEN, lw=1.3, ls=(0, (3, 3)), alpha=0.55, zorder=1)

        for j, (lab, sub, color, filled, key, sdkey) in enumerate(ROWS):
            y = len(ROWS) - 1 - j
            x = getattr(r, key)
            sd = getattr(r, sdkey) if sdkey else 0.0
            ax.axhline(y, color=GRID, lw=1.0, zorder=0)
            if sd and sd > 0:
                ax.plot([x - sd, x + sd], [y, y], color=color, lw=2.4,
                        solid_capstyle="round", zorder=3)
            ax.plot([x], [y], marker="o", ms=12, zorder=4,
                    mfc=color if filled else SURFACE, mec=color, mew=2.4)
            # value label offset to whichever side has room
            right = x < (ax.get_xlim()[0] + ax.get_xlim()[1]) / 2
            # anchor past the END of the SD bar, or the bar strikes through the number
            anchor = (x + sd) if right else (x - sd)
            ax.annotate(f"{x:.3f}", (anchor, y), xytext=(14 if right else -14, 0),
                        textcoords="offset points", ha="left" if right else "right",
                        va="center", color=color, fontsize=9.4, fontweight="bold",
                        zorder=5, **FONT)
            # row label in the left gutter, in figure coords so nothing can clip
            yy = bot + (PH - 0.80) / fig_h * ((y + 0.75) / (len(ROWS) + 0.5))
            fig.text(0.225, yy, lab, ha="right", va="center", color=color,
                     fontsize=9.6, fontweight="bold", **FONT)
            fig.text(0.225, yy - 0.0118, sub, ha="right", va="center", color=MUTED,
                     fontsize=7.9, **FONT)

        fold = max(r.lc, r.mc) / max(min(r.lc, r.mc), 1e-3)
        ratio = abs(r.lp - r.lc) / max(abs(r.lp - r.mc), 1e-9)
        fig.text(0.028, bot + (PH - 0.80) / fig_h + 0.028,
                 f"{r.gene}  ·  {r.panel} panel  ·  LUAD baseline {fold:.0f}× CD4 screen, "
                 f"prediction lands {ratio:.0f}× closer to CD4 screen",
                 ha="left", va="bottom", color=INK, fontsize=11.0, fontweight="bold", **FONT)

    fig.text(0.028, 1 - 0.30 / fig_h, "The model ignores the cells it is given",
             ha="left", va="top", color=INK, fontsize=15, fontweight="bold", **FONT)
    fig.text(0.028, 1 - 0.63 / fig_h,
             "Filled = prediction, hollow = measured baseline. Bars are ±1 SD across all 544 "
             "knockdowns: whichever gene is knocked out,\nthe prediction lands in the same "
             "place. Dashed line marks the CD4 screen training baseline.",
             ha="left", va="top", color=INK2, fontsize=9.2, linespacing=1.5, **FONT)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, facecolor=PLANE)
    print(f"wrote {a.out}  ({fig_w:.1f} x {fig_h:.1f} in)")
    for r in R.itertuples():
        print(f"  {r.gene:6} {r.panel:12} CD4 screen ctrl {r.mc:.3f} | LUAD ctrl {r.lc:.3f} | "
              f"LUAD pred {r.lp:.3f} ± {r.lp_sd:.3f} (n={r.n})")


if __name__ == "__main__":
    main()
