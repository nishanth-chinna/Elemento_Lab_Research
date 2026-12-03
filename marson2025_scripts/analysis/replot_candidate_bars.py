#!/usr/bin/env python
"""
Redraw LUAD bar/scatter plots from the saved score CSVs, for either screen and any scoring
mode. No prediction re-run: everything plotted here is already in the CSVs on disk.

Why this exists: the prediction script built the plotted candidate frame with
`split == "candidate"` while the CSVs used `candidates_only()` (membership in
candidate_perts). Reference regulators that are also screen perturbations carry
their real split, so PDCD1, LAG3, HAVCR2, BATF (test) and ICOS, ZAP70 (train)
were dropped from every candidate bar plot — 55 bars drawn out of 61 scored.
The predict script is fixed for future runs; this regenerates the existing
figures in place without rerunning prediction (the CSVs already hold every gene).

Style matches plot_net_bar() in perturbation_predict_marson2025.py so the
regenerated files are drop-in replacements.

It also supplies the two views the predict scripts do not emit at all:

  *_top20_bar_*   the top_n HIGHEST-scoring perturbations (head_only), as opposed to the
                  predict script's *_top_hits_bar_* which is top 10 + bottom 10.
  dscore          gene-wise Cohen's d plots. The predict scripts write these only for the
                  candidate view of the primary axis; this covers every group, axis and view.

  python replot_candidate_bars.py                                   # CD4, zscore, mem_eff axis
  python replot_candidate_bars.py --modes zscore dscore             # add the Cohen's d figures
  python replot_candidate_bars.py --screen cd8 --modes zscore       # CD8 / GSE119450
  python replot_candidate_bars.py --dry-run                         # list what would change

Note for CD8: `--modes dscore` writes nothing until the GSE119450 predict grid is re-run with
the current script -- the d-score columns live in `*_effect_size.csv`, and no CD8 run has one
yet. The CD8 predict script itself already computes them; only its outputs are stale.
"""
import argparse
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

# tag -> (net column suffix, the two panels named in the x-axis label, +legend, -legend)
# The metric name in the label comes from the MODE, not from here: the same net axis is read
# as a z-score, a Cohen's d or a corrected delta, and a label hardcoding "Net Z-Score" was
# wrong on every non-zscore figure.
AXES = {
    "mem_eff_vs_exhaust": ("mem_eff_minus_exhaust", ("mem_eff", "exhaust"),
                           "Mem/Eff-favoring", "Exhaustion-favoring"),
    "cyto_vs_exhaust": ("cyto_minus_exhaust", ("cyto", "exhaust"),
                        "Cytotoxicity-favoring", "Exhaustion-favoring"),
    "naive_cm_vs_exhaust": ("naive_cm_minus_exhaust", ("naive_cm", "exhaust"),
                            "Naive/CM-favoring", "Exhaustion-favoring"),
    "mem_eff_vs_treg": ("mem_eff_minus_treg", ("mem_eff", "treg"),
                        "Mem/Eff-favoring", "Treg-favoring"),
    "naive_cm_vs_treg": ("naive_cm_minus_treg", ("naive_cm", "treg"),
                         "Naive/CM-favoring", "Treg-favoring"),
}
# mode -> how the x axis names the quantity
METRIC_LABEL = {"zscore": "Net Z-Score", "zscore_robust": "Net robust Z-Score",
                "dscore": "Net Cohen's d", "raw": "Net delta", "reep5": "Net delta",
                "emc7": "Net delta"}
GROUPS = ["all", "exhausted", "pre_exhausted", "mem_eff", "treg"]
# marker styling for the split scatter, copied from the predict script so the
# regenerated figures are visually identical to the ones they replace
SPLIT_STYLE = {
    "train":     {"color": "#eeee22", "s": 40,  "marker": "o"},
    "val":       {"color": "#5599cc", "s": 60,  "marker": "s"},
    "test":      {"color": "#228833", "s": 80,  "marker": "D"},
    "candidate": {"color": "#ee7733", "s": 80,  "marker": "^"},
    "external":  {"color": "#cc3311", "s": 100, "marker": "*"},
}
CELL_LABEL = {"all": "all CD4 T Cells", "exhausted": "exhausted CD4 T Cells",
              "pre_exhausted": "pre_exhausted CD4 T Cells", "mem_eff": "mem_eff CD4 T Cells",
              "treg": "treg CD4 T Cells"}
CELL_LABEL.update({"cytotoxic": "cytotoxic CD8 T Cells"})

# mode -> (CSV token, net-column template, normalisation label shown in the title)
#
# The CSV token is NOT always the mode name: the gene-wise Cohen's d scores live in
# `*_effect_size.csv` (one file holds both the d_* panel-level and dg_* gene-wise columns)
# while the plot tree calls that mode `dscore`, matching CORRECTIONS in the predict scripts.
# Without this mapping `--modes dscore` looked for a file that does not exist and silently
# skipped every run.
MODES = {
    "zscore":        ("zscore",        "{stem}_zscore", "Z-score normalized"),
    "zscore_robust": ("zscore_robust", "{stem}_zscore", "robust (median/MAD) z"),
    "dscore":        ("effect_size",   "dg_{stem}",     "gene-wise Cohen's d"),
    "raw":           ("raw",           "{stem}_delta",  "RAW corrected"),
    "reep5":         ("reep5",         "{stem}_delta",  "REEP5 corrected"),
    "emc7":          ("emc7",          "{stem}_delta",  "EMC7 corrected"),
}

# --screen presets. CD8 (GSE119450) has no pre_exhausted/mem_eff/treg clusters and its
# favourable panel is cytotoxicity, not mem/eff, so the axis differs too.
SCREENS = {
    "cd4": dict(pattern="results/marson2025_*perturbation_results*", subdir="CD4_LUAD",
                groups=GROUPS, axes=["mem_eff_vs_exhaust"]),
    "cd8": dict(pattern="results/GSE119450_*perturbation_results*", subdir="CD8_LUAD",
                groups=["all", "cytotoxic", "exhausted"], axes=["cyto_vs_exhaust"]),
}


def plot_net_bar(plot_df, net_col, xlabel, title, out_path, top_n=None, head_only=False,
                 pos_label="Favorable net", neg_label="Unfavorable net"):
    """
    Horizontal bar chart of a net score column (mirrors the predict script).

    top_n with head_only=False keeps the extremes at both ends (top_n/2 each), which is the
    predict script's "top hits" view. head_only=True keeps the top_n highest-scoring
    perturbations instead — the ranking you read when picking reversal candidates.
    """
    plot_df = plot_df.sort_values(net_col, ascending=False)
    if top_n is not None and len(plot_df) > top_n:
        plot_df = plot_df.head(top_n) if head_only else \
            pd.concat([plot_df.head(top_n // 2), plot_df.tail(top_n // 2)])
    colors = ["#228833" if v >= 0 else "#cc3311" for v in plot_df[net_col]]
    fig, ax = plt.subplots(figsize=(10, max(6, 0.28 * len(plot_df))))
    ax.barh(plot_df["perturbation"].str.replace("+ctrl", "", regex=False),
            plot_df[net_col], color=colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.invert_yaxis()
    ax.legend(handles=[mpatches.Patch(color="#228833", label=pos_label),
                       mpatches.Patch(color="#cc3311", label=neg_label)],
              fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def quad_labels(y_adj, x_adj="Exhausted"):
    return [
        (f"More {x_adj}\nMore {y_adj}", (0.97, 0.97), "right", "top",    "#888888"),
        (f"Less {x_adj}\nMore {y_adj}", (0.03, 0.97), "left",  "top",    "#228833"),
        (f"More {x_adj}\nLess {y_adj}", (0.97, 0.03), "right", "bottom", "#cc3311"),
        (f"Less {x_adj}\nLess {y_adj}", (0.03, 0.03), "left",  "bottom", "#888888"),
    ]


def plot_delta_scatter(df, x_col, y_col, xlabel, ylabel, title, out_path, y_adj, x_adj="Exhausted"):
    """Scatter of the two signature z-scores with split styling (mirrors the predict script)."""
    fig, ax = plt.subplots(figsize=(11, 8))
    for split, style in SPLIT_STYLE.items():
        sub = df[df["split"] == split]
        if sub.empty:
            continue
        ax.scatter(sub[x_col], sub[y_col], c=style["color"], s=style["s"],
                   marker=style["marker"], alpha=0.75, label=split.capitalize(),
                   edgecolors="white", linewidths=0.4, zorder=3)
    for _, r in df.iterrows():
        ax.annotate(r["perturbation"].replace("+ctrl", ""), (r[x_col], r[y_col]),
                    fontsize=7.5, ha="left", va="bottom",
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    yx = [min(xl[0], yl[0]), max(xl[1], yl[1])]
    ax.plot(yx, yx, color="gray", lw=0.6, ls=":", alpha=0.5, zorder=1)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13)
    for txt, xy, ha, va, col in quad_labels(y_adj, x_adj):
        ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=col)
    handles = [mpatches.Patch(color=v["color"], label=k.capitalize()) for k, v in SPLIT_STYLE.items()]
    ax.legend(handles=handles, title="Split", loc="center left",
              bbox_to_anchor=(1.01, 0.5), fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", default="cd4", choices=list(SCREENS),
                    help="preset for pattern/subdir/groups/axes; any of those flags overrides it")
    ap.add_argument("--pattern")
    ap.add_argument("--subdir")
    ap.add_argument("--prefix", default="LUAD_signature_scores")
    ap.add_argument("--groups", nargs="+")
    ap.add_argument("--axes", nargs="+", choices=list(AXES))
    ap.add_argument("--modes", nargs="+", default=["zscore"], choices=list(MODES))
    ap.add_argument("--top-n", type=int, default=20,
                    help="how many highest-scoring perturbations in the *_top20_bar_* figure")
    ap.add_argument("--views", nargs="+", default=["candidates", "all_genes"],
                    choices=["candidates", "all_genes"],
                    help="candidates = the 61 reference regulators; all_genes = all 544 perturbations")
    ap.add_argument("--max-full-bars", type=int, default=120,
                    help="skip the every-perturbation bar above this many rows (unreadable, slow)")
    ap.add_argument("--no-scatter", action="store_true",
                    help="skip redrawing the candidate scatter (bars only)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    for k, v in SCREENS[args.screen].items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    written = skipped = 0
    for run_dir in sorted(glob.glob(str(ROOT / args.pattern))):
        base = Path(run_dir) / args.subdir
        for group in args.groups:
            for mode in args.modes:
                for view in args.views:
                    sfx = "_candidate" if view == "candidates" else ""
                    token, col_tpl, norm_label = MODES[mode]
                    csv = base / "signature_pert_results" / f"{args.prefix}_{group}_{token}{sfx}.csv"
                    if not csv.exists():
                        continue
                    df = pd.read_csv(csv)
                    for tag in args.axes:
                        stem, (fav, unf), pos, neg = AXES[tag]
                        xlabel = f"{METRIC_LABEL[mode]} ({fav} − {unf})"
                        col = col_tpl.format(stem=stem)
                        if col not in df.columns:
                            continue
                        # zscore plots live one level shallower than the corrected-baseline ones
                        # A run scored before `dscore` existed has no dscore/ directory, so
                        # requiring it to be present would make the backfill a no-op for exactly
                        # the runs that need it. Create it -- but only beneath a group (and axis)
                        # directory that the predict script already built, so a group that was
                        # never scored still cannot grow an empty tree.
                        group_dir = base / "plots" / group
                        if not group_dir.is_dir():
                            continue
                        plots = group_dir / tag / mode / view if (group_dir / tag).is_dir() \
                            else group_dir / mode / view
                        if not plots.is_dir():
                            if args.dry_run:
                                print(f"  would create {plots.relative_to(ROOT)}")
                            else:
                                plots.mkdir(parents=True, exist_ok=True)
                        label = CELL_LABEL.get(group, group)
                        norm = norm_label
                        what = " (candidates)" if view == "candidates" else ""
                        title = f"Top Hits - {label}{what}\n({pos.split('-')[0]}−Exhaust net, {norm})"
                        stem_name = f"{args.prefix.replace('_signature_scores','')}_{group}"
                        full = plots / f"{stem_name}_bar_{tag}_{mode}{sfx}.png"
                        top = plots / f"{stem_name}_top_hits_bar_{tag}_{mode}{sfx}.png"
                        top20 = plots / f"{stem_name}_top20_bar_{tag}_{mode}{sfx}.png"
                        # the every-perturbation bar is ~0.28in per row: at 544 rows that is a
                        # 150-inch canvas that takes minutes to render and cannot be read. It
                        # is also unaffected by the candidate bug, so leave the existing file.
                        draw_full = len(df) <= args.max_full_bars
                        if args.dry_run:
                            print(f"  would write {len(df)} bars ({view}) -> {full.relative_to(ROOT)}"
                                  f"{'' if draw_full else '   [full bar SKIPPED: too tall]'}")
                            skipped += 1
                            continue
                        if draw_full:
                            plot_net_bar(df, col, xlabel, title, full, pos_label=pos, neg_label=neg)
                            written += 1
                        plot_net_bar(df, col, xlabel, title, top, top_n=20,
                                     pos_label=pos, neg_label=neg)
                        plot_net_bar(df, col, xlabel,
                                     title.replace("Top Hits - ", f"Top {args.top_n} - "),
                                     top20, top_n=args.top_n, head_only=True,
                                     pos_label=pos, neg_label=neg)
                        written += 2
                        # the candidate scatter carried the same missing-gene bug as the bars.
                        # Its two axes are the per-panel scores, which are named per mode the
                        # same way the net column is -- dg_exhaust / dg_mem_eff for dscore,
                        # exhaust_zscore / mem_eff_zscore for z -- so derive them from the same
                        # template rather than hardcoding the z suffix.
                        x_col = col_tpl.format(stem=unf)
                        y_col = col_tpl.format(stem=fav)
                        if (args.no_scatter or view != "candidates"
                                or not tag.endswith("_vs_exhaust")
                                or x_col not in df.columns or y_col not in df.columns):
                            continue
                        pretty = pos.split("-")[0]
                        metric = METRIC_LABEL[mode].replace("Net ", "")
                        plot_delta_scatter(
                            df, x_col, y_col, f"Exhaustion {metric}", f"{pretty} {metric}",
                            f"Predicted Perturbation Effects - {label} (candidates)\n"
                            f"({pretty} vs Exhaustion, {norm})",
                            plots / f"{stem_name}_{tag}_scatter_{mode}{sfx}.png",
                            y_adj=pretty)
                        written += 1
        print(f"{Path(run_dir).name}: done")
    print(f"\nwrote {written} figures" if not args.dry_run else f"\ndry run: {skipped} targets")


if __name__ == "__main__":
    main()
