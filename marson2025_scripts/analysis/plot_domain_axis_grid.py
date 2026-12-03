#!/usr/bin/env python
"""In-screen rho vs LUAD rho, shown separately for the exhaustion and composite axes.

Form: the claim is about the RELATIONSHIP between two measures of the same run, so each
panel is a scatter of in-screen (x) against transferred (y), with y=x drawn. Two panels
because the two axes behave differently and must not be pooled -- across 49 configs they
correlate at only rho=+0.209 (p=0.15) and 17 disagree in sign.

Colour encodes RUN FAMILY (categorical, 2 slots from the validated theme). The seed-42
family (the original run plus its r* replicates) is separated from the five independently
seeded runs because that distinction is the point: on the composite axis the seed-42 family
is tight and all-positive (+0.335 +/- 0.037, 11/11) while other seeds scatter from -0.320 to
+0.240, i.e. the composite result is a property of one seed. On the exhaustion axis the two
families agree (+0.241 +/- 0.067 vs +0.235 +/- 0.158). Every other configuration is drawn in
muted grey as context, not as a third series.
"""
import argparse, os, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from scipy.stats import spearmanr

SURFACE, PLANE = "#fcfcfb", "#f9f9f7"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
C_SEED42, C_OTHER, C_BG = "#2a78d6", "#eb6834", "#b9b7ae"
FONT = {"family": ["DejaVu Sans"]}


def main():
    HERE = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True, help="dir holding rho_{domain}_{axis}.csv")
    ap.add_argument("--out", default="/athena/cayuga_0014/scratch/nic4030/results/analysis_cd4_perturb/plots/domain_axis_grid.png")
    ap.add_argument("--prefix", default="rho", help="scratch filename prefix")
    ap.add_argument("--composite", default="mem_eff_minus_exhaust",
                    help="the composite axis for this screen: mem_eff_minus_exhaust for "
                         "CD4, cyto_minus_exhaust for CD8")
    ap.add_argument("--composite-label", default="mem_eff - exhaust")
    ap.add_argument("--family-regex", default=r"^stim8hr_5e-6",
                    help="runs of ONE configuration to highlight; the _s<N> members are "
                         "treated as independent seeds and everything else in the family "
                         "as same-seed replicates")
    ap.add_argument("--family-label", default="stim8hr 5e-6")
    ap.add_argument("--screen-label", default="Marson",
                    help="name of the in-screen dataset for the x-axis label")
    ap.add_argument("--title", default="Does the ranking survive the transfer, and does the axis matter?")
    a = ap.parse_args()

    def load(dom, ax, tag):
        d = pd.read_csv(f"{a.scratch}/{a.prefix}_{dom}_{ax}.csv")[["run", "rho"]]
        d.columns = ["run", tag]
        return d

    m = (load("inscreen", "exhaust", "ms_exh")
         .merge(load("luad", "exhaust", "lu_exh"), on="run")
         .merge(load("inscreen", a.composite, "ms_net"), on="run")
         .merge(load("luad", a.composite, "lu_net"), on="run"))
    # A favourable regulator LOWERS exhaustion, so flip that axis: higher = better on both.
    m["ms_exh"] = -m.ms_exh
    m["lu_exh"] = -m.lu_exh
    m = m[~m.run.str.contains("pretrained")]

    def fam(r):
        if not re.match(a.family_regex, r):
            return "other configs"
        return "other seeds" if re.search(r"_s\d+$", r) else "seed-42 family"
    m["fam"] = m.run.map(fam)

    PANELS = [("Exhaustion axis", "ms_exh", "lu_exh"),
              (f"Composite axis  ({a.composite_label})", "ms_net", "lu_net")]
    fig_w, fig_h = 11.2, 6.0
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200, facecolor=PLANE)
    lim = (-0.55, 0.55)
    for i, (title, xc, yc) in enumerate(PANELS):
        ax = fig.add_axes([0.075 + i * 0.475, 0.175, 0.385, 0.60])
        ax.set_facecolor(SURFACE)
        ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect("equal")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(BASELINE); ax.spines[s].set_linewidth(1.2)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=3)
        ax.axhline(0, color=GRID, lw=1.0, zorder=0)
        ax.axvline(0, color=GRID, lw=1.0, zorder=0)
        ax.plot(lim, lim, color=BASELINE, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.text(lim[1] - 0.02, lim[1] - 0.07, "y = x", ha="right", va="top",
                color=MUTED, fontsize=7.8, **FONT)
        for f, col, z, sz in (("other configs", C_BG, 2, 42),
                              ("seed-42 family", C_SEED42, 3, 72),
                              ("other seeds", C_OTHER, 4, 92)):
            g = m[m.fam == f]
            ax.scatter(g[xc], g[yc], s=sz, c=col, zorder=z, linewidths=1.2,
                       edgecolors=SURFACE, alpha=0.95 if f != "other configs" else 0.75)
        r = spearmanr(m[xc], m[yc])
        ax.set_title(f"{title}\nall configs: spearman {r.correlation:+.3f}  (n={len(m)})",
                     loc="left", color=INK, fontsize=10.2, fontweight="bold",
                     pad=8, linespacing=1.5, **FONT)
        ax.set_xlabel(f"in-screen ({a.screen_label}) rho", color=INK2,
                      fontsize=9, labelpad=4)
        if i == 0:
            ax.set_ylabel("transferred (LUAD) rho", color=INK2, fontsize=9, labelpad=4)
        # family means, printed where they cannot collide with the cloud
        lines = []
        for f, col in (("seed-42 family", C_SEED42), ("other seeds", C_OTHER)):
            g = m[m.fam == f]
            lines.append((f"{f}: x {g[xc].mean():+.3f}  y {g[yc].mean():+.3f}  "
                          f"({int((g[yc] > 0).sum())}/{len(g)} y>0)", col))
        for j, (t, col) in enumerate(lines):
            ax.text(lim[0] + 0.03, lim[0] + 0.10 - j * 0.075, t, ha="left", va="bottom",
                    color=col, fontsize=7.9, fontweight="bold", **FONT)

    fig.text(0.075, 0.955, a.title,
             ha="left", va="top", color=INK, fontsize=14, fontweight="bold", **FONT)
    fig.text(0.075, 0.905,
             "Each point is one fine-tuned run. Higher is better on both axes "
             "(the exhaustion axis is sign-flipped). Points on y = x transfer unchanged.",
             ha="left", va="top", color=INK2, fontsize=9, **FONT)
    h = [mlines.Line2D([], [], marker="o", ls="none", ms=8, mfc=C_SEED42, mec=SURFACE,
                       label=f"{a.family_label}, same-seed replicates"),
         mlines.Line2D([], [], marker="o", ls="none", ms=8, mfc=C_OTHER, mec=SURFACE,
                       label=f"{a.family_label}, independent seeds (s*)"),
         mlines.Line2D([], [], marker="o", ls="none", ms=7, mfc=C_BG, mec=SURFACE,
                       label="all other configurations")]
    leg = fig.legend(handles=h, loc="lower center", ncol=3, frameon=False,
                     bbox_to_anchor=(0.5, 0.005), fontsize=8.6)
    for t in leg.get_texts():
        t.set_color(INK2)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, facecolor=PLANE)
    print(f"wrote {a.out}")
    for title, xc, yc in PANELS:
        print(f"\n{title}")
        for f, g in m.groupby("fam"):
            print(f"  {f:16} n={len(g):2}  in-screen {g[xc].mean():+.3f}+/-{g[xc].std():.3f}   "
                  f"LUAD {g[yc].mean():+.3f}+/-{g[yc].std():.3f}")
        print(f"  spearman(in-screen, LUAD) over all {len(m)} runs = "
              f"{spearmanr(m[xc], m[yc]).correlation:+.3f}")


if __name__ == "__main__":
    main()
