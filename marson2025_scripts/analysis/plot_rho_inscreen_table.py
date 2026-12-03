#!/usr/bin/env python
"""Render the in-screen (Marson-space) candidate-rho ranking as a PNG table.

Colour encodes rho, which has a TRUE NEUTRAL at zero (a favourable regulator should move
the score one way, an unfavourable one the other), so the encoding is DIVERGING: two poles
with a neutral grey midpoint, never a one-hue sequential ramp and never a rainbow. Blue is
positive so that red never reads as "good".

Significance is carried by an explicit text column, not by colour alone, and all text stays
in ink tokens -- cell fill carries the value, type never wears the data colour. Text flips
to white only where the fill is dark enough to need it (computed, not guessed).
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb

# ---- design tokens (light surface) -------------------------------------------------
SURFACE, PLANE = "#fcfcfb", "#f9f9f7"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
MID = "#f0efec"                      # diverging neutral midpoint (grey, not a hue)
BLUE = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]   # + arm
RED  = ["#f6d0cf", "#eda9a8", "#e37a79", "#d03b3b", "#a82f2f", "#7d2222"]   # - arm
DIVERGING = LinearSegmentedColormap.from_list(
    "rho_div", list(reversed(RED)) + [MID] + BLUE, N=256)

FONT = {"family": ["DejaVu Sans"]}


def ink_on(rgb):
    """WCAG relative luminance -> pick ink or white so labels stay legible on any fill."""
    r, g, b = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    L = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return INK if L > 0.42 else "#ffffff"


def main():
    ap = argparse.ArgumentParser()
    HERE = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--csv", default="/athena/cayuga_0014/scratch/nic4030/results/analysis_cd4_perturb/rho_inscreen_ranking.csv")
    ap.add_argument("--pretrained-csv", default=None,
                    help="optional CSV of pretrained control rows (same columns)")
    ap.add_argument("--out", default="/athena/cayuga_0014/scratch/nic4030/results/analysis_cd4_perturb/plots/rho_inscreen_ranking.png")
    ap.add_argument("--title", default="Exhaustion-reversal candidate ranking, in-screen (Marson) space")
    ap.add_argument("--note", default="")
    ap.add_argument("--label-a", default="EXHAUSTION AXIS")
    ap.add_argument("--col-a", default="rho_exh")
    ap.add_argument("--col-b", default="rho_net")
    ap.add_argument("--label-b", default="COMPOSITE  mem_eff - exhaust")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    pre = pd.read_csv(a.pretrained_csv) if a.pretrained_csv else None
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    def stars(p):
        return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""

    COLS = [("#", None, 0.045), ("run", None, 0.30), (a.col_a, "rho_exh", 0.115),
            ("p", None, 0.085), ("sig", None, 0.06), ("AUC", None, 0.085),
            (a.col_b, "rho_net", 0.115), ("p", None, 0.085), ("AUC", None, 0.085)]
    vmax = max(abs(df.rho_exh).max(), abs(df.rho_net).max())
    if pre is not None:
        vmax = max(vmax, abs(pre.rho_exh).max(), abs(pre.rho_net).max())
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    n_pre = 0 if pre is None else len(pre)
    nrows = len(df) + n_pre
    RH = 0.225                                   # row height, inches
    # Header must clear the note block, or the note lands on top of the column labels.
    # Measured: 1.30 in of title+subtitle, then 0.17 in per note line, then 0.45 in of
    # breathing room before the two-tier column header.
    n_note = len(a.note.splitlines()) if a.note else 0
    head_h = 1.30 + 0.17 * n_note + 0.45
    foot_h = 0.55 + (0.42 if pre is not None else 0)
    fig_h = head_h + nrows * RH + foot_h
    fig_w = 9.6
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200, facecolor=PLANE)
    ax = fig.add_axes([0.035, foot_h / fig_h, 0.93, 1 - (head_h + foot_h) / fig_h])
    ax.set_facecolor(SURFACE); ax.set_xlim(0, 1); ax.set_ylim(0, nrows + 1.6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])

    x, xs = 0.0, []
    for _, _, w in COLS:
        xs.append((x, w)); x += w
    total = x
    xs = [(xx / total, w / total) for xx, w in xs]

    # header row
    hy = nrows + 0.95
    for (label, _, _), (xx, w) in zip(COLS, xs):
        ax.text(xx + w / 2, hy, label, ha="center", va="center", color=INK2,
                fontsize=8.5, fontweight="bold", **FONT)
    ax.plot([0, 1], [nrows + 0.5] * 2, color=BASELINE, lw=1.2, clip_on=False)
    ax.text(xs[2][0] + xs[2][1] + xs[3][1] / 2 + 0.03, nrows + 1.45,
            a.label_a, ha="center", va="center", color=INK2,
            fontsize=8, fontweight="bold", **FONT)
    ax.text(xs[6][0] + xs[6][1], nrows + 1.45, a.label_b,
            ha="center", va="center", color=MUTED, fontsize=8, **FONT)

    rows = [(i + 1, r, False) for i, r in enumerate(df.itertuples())]
    if pre is not None:
        rows += [(None, r, True) for r in pre.itertuples()]

    for k, (rank, r, is_pre) in enumerate(rows):
        y = nrows - k
        if k % 2 == 0:
            ax.add_patch(plt.Rectangle((0, y - 0.5), 1, 1, facecolor=GRID,
                                       alpha=0.35, lw=0, zorder=0))
        if is_pre and rows[k - 1][2] is False:
            ax.plot([0, 1], [y + 0.5] * 2, color=BASELINE, lw=1.2, ls=(0, (4, 3)))
        lbl = "ctrl" if is_pre else str(rank)
        ax.text(xs[0][0] + xs[0][1] / 2, y, lbl, ha="center", va="center",
                color=MUTED, fontsize=7.5, **FONT)
        ax.text(xs[1][0] + 0.004, y, r.run, ha="left", va="center",
                color=MUTED if is_pre else INK, fontsize=8,
                fontstyle="italic" if is_pre else "normal", **FONT)
        for ci, val, pv, auc in ((2, r.rho_exh, r.p_exh, r.auc_exh),
                                 (6, r.rho_net, r.p_net, r.auc_net)):
            xx, w = xs[ci]
            rgb = DIVERGING(norm(val))[:3]
            ax.add_patch(plt.Rectangle((xx + 0.006, y - 0.42), w - 0.012, 0.84,
                                       facecolor=rgb, lw=0, zorder=1,
                                       joinstyle="round"))
            ax.text(xx + w / 2, y, f"{val:+.3f}", ha="center", va="center",
                    color=ink_on(rgb), fontsize=8, fontweight="bold", zorder=2, **FONT)
            ax.text(xs[ci + 1][0] + xs[ci + 1][1] / 2, y,
                    f"{pv:.3f}" if pv >= 0.001 else "<0.001",
                    ha="center", va="center", color=INK2, fontsize=7.5, **FONT)
            if ci == 2:
                ax.text(xs[4][0] + xs[4][1] / 2, y, stars(pv), ha="center",
                        va="center", color=INK, fontsize=8.5, fontweight="bold", **FONT)
                ax.text(xs[5][0] + xs[5][1] / 2, y, f"{auc:.3f}", ha="center",
                        va="center", color=INK2, fontsize=7.5, **FONT)
            else:
                ax.text(xs[8][0] + xs[8][1] / 2, y, f"{auc:.3f}", ha="center",
                        va="center", color=INK2, fontsize=7.5, **FONT)

    fig.text(0.035, 1 - 0.30 / fig_h, a.title, ha="left", va="top",
             color=INK, fontsize=13.5, fontweight="bold", **FONT)
    sub = (f"{len(df)} fine-tuned runs ranked by Spearman rho against signed expected "
           f"direction over n={int(df.n.iloc[0])} candidate regulators.\n"
           "Higher is better on both axes: the exhaustion axis is sign-flipped so a "
           "favourable regulator (which LOWERS exhaustion) scores positive.")
    fig.text(0.035, 1 - 0.62 / fig_h, sub, ha="left", va="top", color=INK2,
             fontsize=8.6, linespacing=1.5, **FONT)
    if a.note:
        fig.text(0.035, 1 - 1.26 / fig_h, a.note, ha="left", va="top", color=INK2,
                 fontsize=8.2, linespacing=1.5, **FONT)
    foot = "*** p<0.001   ** p<0.01   * p<0.05  (nominal, NOT corrected for selecting among runs)"
    if pre is not None:
        foot += "\nctrl rows = pretrained, no fine-tuning; shown as the baseline, excluded from the ranking"
    fig.text(0.035, 0.012, foot, ha="left", va="bottom", color=MUTED,
             fontsize=7.6, linespacing=1.6, **FONT)
    fig.savefig(a.out, facecolor=PLANE, bbox_inches=None)
    print(f"wrote {a.out}  ({fig_w:.1f} x {fig_h:.1f} in @200dpi, {nrows} rows)")


if __name__ == "__main__":
    main()
