#!/usr/bin/env python
"""
Box/whisker distributions of the per-perturbation net score, z-based and d-based.

What the box is a distribution OF
---------------------------------
The 300 LUAD cells each perturbation is scored on, read from
`per_cell_panel_scores_<cellset>.npz` (shape: perturbations x cells x panels). Every other
table in this pipeline collapses that to one number per perturbation before comparing, so a
shift carried by a handful of cells is indistinguishable from one the whole population made.
These plots are the un-collapsed view.

The two panels are the same per-cell net axis (fav panel mean - unf panel mean, leave-one-out
on the perturbed gene) under the two standardisations we report:

  z-based   (net_cell - cohort_mean) / cohort_sd, where the reference is the mean and SD of
            the PANEL MEANS ACROSS PERTURBATIONS. So 0 is "the average perturbation", not
            "no effect", and the box width is per-cell spread measured in cohort units.
  d-based   (net_cell - ctrl_mean) / pooled_sd, against the per-cell REEP5 control
            prediction. 0 is "no effect", and the box median is the published Cohen's d up
            to the symmetry of the distribution.

Both panels carry the same perturbation order (by z median) so rows line up. Separate x
axes, never a shared one -- the two are different units.

    python perturbation_whisker_plots.py
    python perturbation_whisker_plots.py --run stim8hr_scgenept_5e-5 --cellset all
    python perturbation_whisker_plots.py --select top --top-n 30     # extremes, not candidates

Colour encodes the expected direction, which is polarity, so it uses the diverging pair
(blue favourable / red unfavourable, grey unlabelled) rather than the green/red of the
predict script's bars -- green-red is the one pair colourblind readers cannot separate.
Identity never rests on colour alone here: every box is named on the y axis.
"""
import argparse
import ast
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = "/athena/cayuga_0014/scratch/nic4030"
HERE = os.path.dirname(os.path.abspath(__file__))
W = {"high": 2.0, "med": 1.0, "low": 0.5}

# validated: node scripts/validate_palette.js "#2a78d6,#e34948" --pairs all  (light & dark)
FAV_C, UNF_C, NEU_C = "#2a78d6", "#e34948", "#8a8880"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dcdbd6"

PANELS = {
    "cyto":     ["PRF1", "GNLY", "NKG7", "GZMB", "GZMA", "GZMH", "CST7", "CTSW", "IFNG"],
    "mem_eff":  ["IL7R", "CXCR3", "TBX21", "IFNG", "TNF", "CCL3", "CCL4", "GZMK", "CD40LG"],
    "exhaust":  ["PDCD1", "CXCL13", "TOX", "CTLA4", "TIGIT", "HAVCR2", "LAG3", "ENTPD1",
                 "TNFRSF9", "RGS1", "RGS2", "DUSP4", "BTLA", "CD200", "IL21"],
    "naive_cm": ["CCR7", "TCF7", "LEF1", "SELL", "IL7R", "LTB"],
    "treg":     ["FOXP3", "IL2RA", "CTLA4", "IKZF2", "TNFRSF18", "TIGIT"],
}


def expected():
    src = open(f"{HERE}/evaluate_runs.py", encoding="utf-8").read()
    ed = next(ast.literal_eval(n.value) for n in ast.parse(src).body
              if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "id", None) == "EXPECTED_DIRECTION")
    return {g: (v[0], W.get(v[2], 1.0)) for g, v in ed.items() if v[0] in ("FAV", "UNF")}


def per_cell_net(npz, fav, unf):
    """(n_perts, n_cells) net axis per cell, plus the per-cell control baseline."""
    z = np.load(npz, allow_pickle=True)
    pan = [str(x) for x in z["panels"]]
    a, b = pan.index(fav), pan.index(unf)
    return (np.asarray(z["perturbations"], dtype=str),
            z["scores"][:, :, a] - z["scores"][:, :, b],
            z["ctrl_reep5"][:, a] - z["ctrl_reep5"][:, b])


def boxes(ax, data, colors, title, xlabel, zero_label):
    bp = ax.boxplot(data, vert=False, widths=0.62, showfliers=False,
                    patch_artist=True, medianprops=dict(color=SURFACE, lw=1.4),
                    whiskerprops=dict(color=INK2, lw=0.9),
                    capprops=dict(color=INK2, lw=0.9))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_edgecolor(SURFACE)      # 2px surface gap between adjacent fills
        patch.set_linewidth(1.0)
    ax.axvline(0, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.annotate(zero_label, xy=(0, 1.002), xycoords=("data", "axes fraction"),
                ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_title(title, fontsize=11, color=INK, pad=14, loc="left")
    ax.set_xlabel(xlabel, fontsize=9.5, color=INK2)
    ax.xaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)


def cohort_figure(rd, run, groups, fav, unf, label_n, out):
    """One box per cell class over ALL perturbations -- the view for spotting outliers.

    Reads the saved per-perturbation tables rather than the npz, so no per-cell
    reconstruction is involved and the numbers are exactly the published ones. The d side
    uses the GENE-WISE dg, which is the construction the tables report; the per-perturbation
    whisker plots use panel-level d only because the per-gene per-cell matrix is not saved.
    """
    sd = f"{rd}/CD4_LUAD/signature_pert_results"
    zcol, dcol = f"{fav}_minus_{unf}_zscore", f"dg_{fav}_minus_{unf}"
    zs, ds, used = [], [], []
    for g in groups:
        pz, pe = f"{sd}/LUAD_signature_scores_{g}_zscore.csv", f"{sd}/LUAD_signature_scores_{g}_effect_size.csv"
        if not (os.path.exists(pz) and os.path.exists(pe)):
            continue
        tz, te = pd.read_csv(pz), pd.read_csv(pe)
        if zcol not in tz.columns or dcol not in te.columns:
            continue
        zs.append(tz.set_index("perturbation")[zcol].dropna())
        ds.append(te.set_index("perturbation")[dcol].dropna())
        used.append(g)
    if not used:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 1.05 * len(used) + 3.1),
                             sharey=True, gridspec_kw=dict(wspace=0.06))
    fig.patch.set_facecolor(SURFACE)
    for ax, series, title, xlabel in ((axes[0], zs, "Cross-perturbation z", f"net z  ({fav} \u2212 {unf})"),
                                      (axes[1], ds, "Gene-wise Cohen's d", f"net d  ({fav} \u2212 {unf})")):
        ax.set_facecolor(SURFACE)
        bp = ax.boxplot([s.values for s in series], vert=False, widths=0.5,
                        showfliers=True, patch_artist=True,
                        flierprops=dict(marker="o", markersize=3.4, markerfacecolor=NEU_C,
                                        markeredgecolor=SURFACE, markeredgewidth=0.5, alpha=0.75),
                        medianprops=dict(color=SURFACE, lw=1.4),
                        whiskerprops=dict(color=INK2, lw=0.9), capprops=dict(color=INK2, lw=0.9))
        for patch in bp["boxes"]:
            patch.set_facecolor(FAV_C)
            patch.set_edgecolor(SURFACE)
            patch.set_linewidth(1.0)
        # Name the most extreme perturbations -- the point of this view. Labels are stacked
        # at increasing vertical offsets rather than all placed at one height: the outliers
        # cluster in x, so a single offset row made them overlap into an unreadable smear.
        counts = []
        for row, s in enumerate(series, start=1):
            q1, q3 = s.quantile(.25), s.quantile(.75)
            lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            out_s = s[(s < lo) | (s > hi)]
            counts.append(len(out_s))
            picked = out_s.reindex(out_s.abs().sort_values(ascending=False).index).head(label_n)
            for rank, (p, v) in enumerate(picked.items()):
                side = 1 if v < s.median() else -1
                ax.annotate(p.replace("+ctrl", ""), (v, row), fontsize=6.5, color=INK2,
                            xytext=(0, side * (9 + 9 * (rank % 3))), textcoords="offset points",
                            ha="center", va="bottom" if side > 0 else "top",
                            arrowprops=dict(arrowstyle="-", color=GRID, lw=0.6,
                                            shrinkA=0.5, shrinkB=2.5))
        # the per-box outlier count goes on the y tick label, not floating past the data,
        # where it was being clipped off the right edge
        ax._outlier_counts = counts
        ax.axvline(0, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=0)
        ax.set_title(title, fontsize=11, color=INK, pad=10, loc="left")
        ax.set_xlabel(xlabel, fontsize=9.5, color=INK2)
        ax.xaxis.grid(True, color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for sp_ in ("top", "right", "left"):
            ax.spines[sp_].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
    axes[0].set_yticks(range(1, len(used) + 1))
    axes[0].set_yticklabels(
        [f"{g}\n{a} / {b} out" for g, a, b in zip(used, axes[0]._outlier_counts,
                                                  axes[1]._outlier_counts)],
        fontsize=8.5, color=INK)
    for ax in axes:
        ax.margins(x=0.06)
        ax.set_ylim(0.4, len(used) + 0.75)
    n = len(zs[0])
    fig.suptitle(f"All {n} perturbations in one distribution per cell class  \u2014  {run}\n"
                 f"box = IQR, whiskers 1.5\u00d7IQR, every point beyond them drawn and the "
                 f"{label_n} most extreme named \u00b7 y labels give the outlier count (z / d)",
                 fontsize=12, color=INK, x=0.012, ha="left", y=0.985)
    h = fig.get_size_inches()[1]
    fig.subplots_adjust(top=1 - 1.3 / h, bottom=0.78 / h, left=0.095, right=0.99)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="stim8hr_5e-6")
    ap.add_argument("--cellset", default="exhausted")
    ap.add_argument("--fav", default="mem_eff")
    ap.add_argument("--unf", default="exhaust")
    ap.add_argument("--select", default="candidates", choices=["candidates", "top", "cohort"],
                    help="candidates = the labelled reference regulators; top = the extremes "
                         "of the whole cohort by z median; cohort = one box per cell "
                         "class over ALL perturbations, for spotting outlier perturbations")
    ap.add_argument("--groups", nargs="+",
                    default=["all", "exhausted", "pre_exhausted", "mem_eff", "treg"])
    ap.add_argument("--label-n", type=int, default=5,
                    help="how many of the most extreme outliers to name per box (cohort mode)")
    ap.add_argument("--top-n", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # Resolve by the CANONICAL run name, not a substring glob: the directories interleave
    # the condition and the learning rate ("marson2025_stim8hr_perturbation_results_5e-6"),
    # so "*stim8hr_5e-6*" matches nothing.
    def canonical(d):
        return (os.path.basename(d).replace("marson2025_", "")
                .replace("_perturbation_results", "").replace("perturbation_results_", ""))
    cands = {canonical(d): d for d in glob.glob(f"{ROOT}/results/marson2025_*perturbation_results*")
             if os.path.isdir(d)}
    rd = cands.get(args.run)
    if rd is None:
        raise SystemExit(f"no run named {args.run!r}. available:\n  "
                         + "\n  ".join(sorted(cands)))
    if args.select == "cohort":
        out = args.out or (f"{rd}/CD4_LUAD/plots/whisker_cohort_{args.fav}_vs_{args.unf}.png")
        w = cohort_figure(rd, args.run, args.groups, args.fav, args.unf, args.label_n, out)
        print(f"wrote {w}" if w else f"  no scored cell classes for {args.run}")
        return

    npz = f"{rd}/CD4_LUAD/signature_pert_results/per_cell_panel_scores_{args.cellset}.npz"
    if not os.path.exists(npz):
        raise SystemExit(f"missing {npz}")

    perts, net, ctrl = per_cell_net(npz, args.fav, args.unf)
    exp = expected()

    # z panel: ANCHORED to the published per-perturbation z, with the per-cell spread added
    # around it. Standardising the net panel mean directly does NOT reproduce the published
    # z -- that one is the mean over genes of each gene's own cross-perturbation z, and
    # every gene has a different SD, so z-of-the-average != average-of-the-z (measured on
    # stim8hr_5e-6/exhausted: rho +0.984 but median |diff| 0.139, max 3.30). Anchoring keeps
    # the box centre exactly equal to the number in the table and uses the panel-mean SD
    # only to put the within-perturbation spread on the same scale.
    pm = net.mean(1)
    saved_z = None
    sp_csv = f"{rd}/CD4_LUAD/signature_pert_results/LUAD_signature_scores_{args.cellset}_zscore.csv"
    zcol = f"{args.fav}_minus_{args.unf}_zscore"
    if os.path.exists(sp_csv):
        _t = pd.read_csv(sp_csv).set_index("perturbation")
        if zcol in _t.columns:
            saved_z = _t[zcol].reindex(perts).values
    spread = (net - pm[:, None]) / (pm.std() + 1e-9)
    if saved_z is not None and np.isfinite(saved_z).all():
        zc = saved_z[:, None] + spread
    else:
        print("  WARNING: no saved z table; falling back to standardising the panel mean, "
              "which is close to but not the published z")
        zc = (net - pm.mean()) / (pm.std() + 1e-9)
    # d panel: PANEL-LEVEL Cohen's d, also anchored to the published number. The npz stores
    # panel MEANS per cell, not per-gene values, so two things follow. First, it cannot
    # reproduce the leave-one-out correction: 533 of 544 perturbations match the saved d to
    # 2.6e-07, and the 11 that do not are exactly the 11 that knock out a gene inside one of
    # the two panels. Anchoring fixes those. Second, the gene-wise dg that the tables report
    # has no per-cell analogue here at all -- it is a mean over per-gene d values, and the
    # per-gene per-cell matrix is not saved. This panel is therefore the panel-level d, and
    # it is labelled as such rather than mixing the two constructions.
    n1 = n2 = net.shape[1]
    sp = np.sqrt(((n1 - 1) * net.var(1, ddof=1) + (n2 - 1) * ctrl.var(ddof=1)) / (n1 + n2 - 2))
    d_spread = (net - net.mean(1)[:, None]) / np.maximum(sp, 1e-12)[:, None]
    saved_d = None
    d_csv = f"{rd}/CD4_LUAD/signature_pert_results/LUAD_signature_scores_{args.cellset}_effect_size.csv"
    dcol = f"d_{args.fav}_minus_{args.unf}"
    if os.path.exists(d_csv):
        _t = pd.read_csv(d_csv).set_index("perturbation")
        if dcol in _t.columns:
            saved_d = _t[dcol].reindex(perts).values
    if saved_d is not None and np.isfinite(saved_d).all():
        dc = saved_d[:, None] + d_spread
    else:
        print("  WARNING: no saved effect-size table; d boxes are not leave-one-out corrected")
        dc = (net - ctrl.mean()) / np.maximum(sp, 1e-12)[:, None]

    gene = pd.Series(perts).str.replace(r"\+ctrl", "", regex=True).values
    zmed = np.median(zc, axis=1)
    if args.select == "candidates":
        keep = np.array([g in exp for g in gene])
        if not keep.any():
            raise SystemExit("no labelled perturbations in this run")
        idx = np.where(keep)[0]
        subtitle = f"{len(idx)} reference regulators with an expected direction"
    else:
        order = np.argsort(zmed)
        idx = np.concatenate([order[-args.top_n // 2:][::-1], order[:args.top_n // 2]])
        subtitle = f"{len(idx)} extremes of {len(perts)} perturbations"
    idx = idx[np.argsort(zmed[idx])]

    names = gene[idx]
    colors = [FAV_C if exp.get(g, ("", 0))[0] == "FAV"
              else UNF_C if exp.get(g, ("", 0))[0] == "UNF" else NEU_C for g in names]

    h = max(5.0, 0.235 * len(idx) + 2.0)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, h), sharey=True,
                             gridspec_kw=dict(wspace=0.06))
    fig.patch.set_facecolor(SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)

    boxes(axes[0], [zc[i] for i in idx], colors,
          "Cross-perturbation z", f"net z  ({args.fav} − {args.unf})", "cohort mean")
    boxes(axes[1], [dc[i] for i in idx], colors,
          "Cohen's d (panel-level)", f"net d  ({args.fav} − {args.unf})", "no effect")
    axes[0].set_yticks(range(1, len(idx) + 1))
    axes[0].set_yticklabels(names, fontsize=8, color=INK)

    n_fav = sum(c == FAV_C for c in colors)
    n_unf = sum(c == UNF_C for c in colors)
    handles = [mpatches.Patch(color=FAV_C, label=f"expected favourable (n={n_fav})"),
               mpatches.Patch(color=UNF_C, label=f"expected unfavourable (n={n_unf})")]
    if NEU_C in colors:
        handles.append(mpatches.Patch(color=NEU_C, label="no expected direction"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=9, labelcolor=INK2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Per-cell score distribution by perturbation  —  {args.run}, "
                 f"{args.cellset} CD4 cells\n{subtitle} · {net.shape[1]} cells per box "
                 f"· whiskers 1.5×IQR, outliers hidden",
                 fontsize=12, color=INK, x=0.012, ha="left", y=0.995)
    fig.subplots_adjust(top=1 - 1.45 / h, bottom=0.55 / h, left=0.085, right=0.995)

    out = args.out or (f"{rd}/CD4_LUAD/plots/{args.cellset}/"
                       f"whisker_{args.fav}_vs_{args.unf}_{args.select}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}  ({len(idx)} perturbations)")

    # correctness check: each z box must be centred on the published number
    if saved_z is not None:
        print(f"  z box centre vs saved {zcol}: "
              f"max|diff| {np.nanmax(np.abs(zc.mean(1) - saved_z)):.2e} over {len(perts)} perturbations")
    if saved_d is not None:
        print(f"  d box centre vs saved {dcol} (panel-level): "
              f"max|diff| {np.nanmax(np.abs(dc.mean(1) - saved_d)):.2e}")


if __name__ == "__main__":
    main()
