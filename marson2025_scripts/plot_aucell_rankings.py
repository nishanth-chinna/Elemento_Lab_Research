#!/usr/bin/env python
"""Figures for the AUCell perturbation ranking (Stim8hr + Stim48hr).

Two figures:
  fig_rank_waterfall  -- every perturbation ordered by score, with the complexes that
                         dominate the favourable tail marked and named.
  fig_specificity     -- core6 score against activation score. The question a ranking
                         cannot answer on its own is whether a perturbation lowered the
                         exhaustion signature specifically or just lowered transcription.
                         A non-specific hit falls on the diagonal; a specific one sits
                         below the x axis and near activation 0.

NEGATIVE score = exhaustion reduced = favourable.

Rest is excluded throughout: >90% of its control cells score exactly 0 on core6.
"""
import argparse, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/athena/cayuga_0014/scratch/nic4030"
# dataviz reference palette, categorical slots 1-3 (the documented all-pairs-safe set)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, INK, MUTED = "#c9c8c3", "#0b0b0b", "#52514e"

FAMILIES = {
    "SAGA":            (["TADA2B","SGF29","SUPT20H","SUPT7L","TADA1","TAF6L","TAF13",
                         "TADA3","KAT2A","KAT2B"], BLUE),
    "Mediator":        (["MED12","MED24","MED13","MED23","MED16","MED1","MED4","MED30"], ORANGE),
    "TCR signalosome": (["PLCG1","VAV1","CD247","LCP2","ZAP70","LAT","CD3D","CD3E","CD3G",
                         "ITK","LCK","PTPN6"], AQUA),
}


def family_of(p):
    for k, (genes, _) in FAMILIES.items():
        if p in genes:
            return k
    return None


def fig_waterfall(r, out, label_n=10):
    r = r.sort_values("score").reset_index(drop=True)
    r["rank"] = np.arange(1, len(r) + 1)
    r["fam"] = r.pert.map(family_of)
    fig, ax = plt.subplots(figsize=(10, 5))
    bg = r[r.fam.isna()]
    ax.scatter(bg["rank"], bg.score, s=7, c=GRAY, lw=0, label="other perturbations",
               rasterized=True)
    for k, (_, colr) in FAMILIES.items():
        s = r[r.fam == k]
        if len(s):
            ax.scatter(s["rank"], s.score, s=42, c=colr, lw=1.2, edgecolors="white",
                       zorder=3, label=f"{k} (n={len(s)})")
    ax.axhline(0, lw=.8, c=MUTED, zorder=1)
    # the top ranks all sit within a few x-units of each other, so per-point labels
    # collide; a ranked list in the empty upper-left reads better and doubles as the
    # table view the accessibility pass asks for.
    top = r.head(label_n)
    lines = [f"{i+1:>2}. {row.pert:<8} {row.score:+.2f}"
             for i, (_, row) in enumerate(top.iterrows())]
    ax.text(.03, .97, "most exhaustion-reducing\n" + "\n".join(lines),
            transform=ax.transAxes, va="top", ha="left", fontsize=8, color=INK,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=GRAY, lw=.8))
    ax.set_xlabel("rank (most exhaustion-reducing first)", color=MUTED)
    ax.set_ylabel("combined score   (negative = exhaustion reduced)", color=MUTED)
    ax.set_title(f"core6 AUCell effect, {len(r):,} active perturbations, Stim8hr + Stim48hr",
                 fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", lw=.4, c=GRAY, alpha=.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  -> {out}")


def fig_specificity(c, out, label_n=8):
    c = c.copy()
    c["fam"] = c.index.map(family_of)
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    bg = c[c.fam.isna()]
    ax.scatter(bg.core6, bg.activation, s=7, c=GRAY, lw=0, label="other perturbations",
               rasterized=True)
    for k, (_, colr) in FAMILIES.items():
        s = c[c.fam == k]
        if len(s):
            ax.scatter(s.core6, s.activation, s=48, c=colr, lw=1.2, edgecolors="white",
                       zorder=3, label=f"{k} (n={len(s)})")
    lo = min(c.core6.min(), c.activation.min()); hi = max(c.core6.max(), c.activation.max())
    ax.plot([lo, hi], [lo, hi], lw=1, ls="--", c=MUTED, zorder=1)
    ax.annotate("dashed line: both signatures move together", (lo, lo), fontsize=7.5,
                color=MUTED, xytext=(10, -4), textcoords="offset points", va="top")
    ax.axhline(0, lw=.8, c=MUTED); ax.axvline(0, lw=.8, c=MUTED)
    ax.annotate("exhaustion down,\nactivation intact\n(specific)", (lo * .95, 2.2),
                fontsize=8.5, color=INK)
    ax.annotate("activation destroyed", (lo * .95, -16), fontsize=8.5, color=INK)
    # fan the labels vertically so the tightly-clustered SAGA points stay legible
    lab = c.sort_values("core6").head(label_n)
    ys = np.linspace(lab.activation.max() + 5.5, lab.activation.min() - 1.0, len(lab))
    for (nm, row), yl in zip(lab.iterrows(), ys):
        ax.annotate(nm, (row.core6, row.activation), xytext=(row.core6 - 7.0, yl),
                    fontsize=8, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", lw=.6, color=MUTED,
                                    shrinkA=0, shrinkB=4))
    ax.set_xlabel("core6 exhaustion score   (negative = exhaustion reduced)", color=MUTED)
    ax.set_ylabel("activation score", color=MUTED)
    ax.set_title("Is the exhaustion drop specific?", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(lw=.4, c=GRAY, alpha=.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  -> {out}")


def fig_top_table(r, out, top=50, per_col=25, direction="reducing"):
    """Ranked table of the leading perturbations, as a figure.

    A plain 50-row table is a wall of numbers, so the score is drawn as a bar beside each
    name: the ranking is read down the names and the SIZE of each effect is read across
    the bars, which a text table cannot show. Split into columns of `per_col` so the type
    stays large enough to read.

    Colour marks complex membership, and `n` is how many of the 8 possible
    donor x condition files the perturbation was measured in -- a row with n=8 is far
    better supported than n=4, and that caveat belongs next to the number.
    """
    asc = direction == "reducing"
    r = r.sort_values("score", ascending=asc).head(top).reset_index(drop=True)
    r["fam"] = r.pert.map(family_of)
    ncol = int(np.ceil(len(r) / per_col))
    fig, axes = plt.subplots(1, ncol, figsize=(5.8 * ncol, 0.30 * per_col + 1.9))
    axes = np.atleast_1d(axes)
    vmax = r.score.abs().max() * 1.12

    for ci, ax in enumerate(axes):
        blk = r.iloc[ci * per_col:(ci + 1) * per_col]
        y = np.arange(len(blk))
        cols = [FAMILIES[f][1] if isinstance(f, str) else GRAY for f in blk.fam]
        ax.barh(y, blk.score, color=cols, height=.62, zorder=3)
        for yy, (_, row) in zip(y, blk.iterrows()):
            rank = ci * per_col + yy + 1
            # bars run away from zero, so the far side of the axis is empty: put the
            # name there on the bar's own baseline. Above the bar reads as the row above.
            off = vmax * .03
            ax.text(off if asc else -off, yy, f"{rank}. {row.pert}", fontsize=8.2,
                    color=INK, va="center", ha="left" if asc else "right",
                    family="monospace")
            ax.text(row.score, yy, f"{row.score:+.2f} n={int(row.n_meas)} ", fontsize=7.2,
                    color=MUTED, va="center", ha="right" if asc else "left")
        ax.set_ylim(len(blk) - .5, -1.0)
        ax.set_xlim(-vmax, vmax * .62) if asc else ax.set_xlim(-vmax * .62, vmax)
        ax.axvline(0, lw=.8, c=MUTED, zorder=2)
        ax.set_yticks([]); ax.tick_params(axis="x", labelsize=7.5, colors=MUTED)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="x", lw=.4, c=GRAY, alpha=.6); ax.set_axisbelow(True)
        ax.set_xlabel("combined score", fontsize=8, color=MUTED)

    handles = [plt.Line2D([], [], marker="s", ls="", ms=8, color=c, label=k)
               for k, (_, c) in FAMILIES.items()]
    handles.append(plt.Line2D([], [], marker="s", ls="", ms=8, color=GRAY, label="other"))
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=4,
               loc="lower center", bbox_to_anchor=(.5, -0.005))
    verb = "reducing" if asc else "increasing"
    fig.suptitle(f"Top {len(r)} exhaustion-{verb} perturbations  "
                 f"(core6 AUCell, Stim8hr + Stim48hr, n_DE>=100)\n"
                 f"n = how many of the 8 donor x condition files the effect was measured in",
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  -> {out}")

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=f"{ROOT}/results/aucell")
    ap.add_argument("--de-stats", default=f"{ROOT}/data/marson2025_data/GWCD4i.DE_stats.h5ad")
    ap.add_argument("--outdir", default=f"{ROOT}/results/aucell/figures")
    ap.add_argument("--min-de", type=int, default=100)
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--min-meas", type=int, default=4)
    ap.add_argument("--top", type=int, default=50, help="rows in the table figure")
    ap.add_argument("--per-col", type=int, default=25)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import aucell_rank_perturbations as R

    conds = ("Stim8hr", "Stim48hr")
    sc = {}
    for sig in ("core6", "activation"):
        d = R.load(a.dir, a.de_stats, sig, a.min_de, a.min_cells, conds)
        t = R.rank(d); sc[sig] = t[t.n_meas >= a.min_meas].set_index("pert")
    c = pd.DataFrame({"core6": sc["core6"].score, "activation": sc["activation"].score}).dropna()

    fig_waterfall(sc["core6"].reset_index(),
                  os.path.join(a.outdir, "fig4_rank_waterfall.png"))
    fig_specificity(c, os.path.join(a.outdir, "fig5_specificity.png"))
    fig_top_table(sc["core6"].reset_index(),
                  os.path.join(a.outdir, f"fig6_top{a.top}_reducing.png"),
                  a.top, a.per_col, "reducing")
    fig_top_table(sc["core6"].reset_index(),
                  os.path.join(a.outdir, f"fig7_top{a.top}_increasing.png"),
                  a.top, a.per_col, "increasing")


if __name__ == "__main__":
    main()
