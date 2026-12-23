#!/usr/bin/env python3
"""
Full figure + table set for the fine-tuning test metrics, CD4 and CD8 side by side.

Same output structure as the earlier workbook-based summary (4 figures + 3 CSVs) but
reads the initial/final metric CSVs this pipeline writes, covers both datasets, and keeps
CD4/CD8 as columns so the same design factors line up.

Design factors, identical in both screens:
    condition x architecture (scGPT | scGenePT) x learning rate  =  3 x 2 x 5 = 30 runs
Conditions differ by screen (rest/stim8hr/stim48hr vs nostim/stim/full), so each column
carries its own legend -- the three categorical colours are dataset-local by necessity.

Outputs (to ../../../figures and alongside this script):
    F1  metrics_by_lr_condition_arch.png     all 8 metrics vs learning rate
    F2  metrics_heatmaps.png                 condition x arch rows, lr columns
    F3  scgenept_advantage_cd4_cd8.png       paired scGenePT - scGPT, sign-corrected
    F4  key_metrics_grouped_bars.png         4 headline metrics as grouped bars
    T1  best_config_per_metric.csv
    T2  overall_ranking.csv
    T3  scgenept_advantage_summary.csv
"""
import os
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FIG  = ROOT / "results/cd4_perturb/analysis/scgpt/finetune_metrics"; FIG.mkdir(parents=True, exist_ok=True)

# reference-palette categorical slots 1-3, fixed order, never cycled
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUT, SURF, GRID = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#e6e5e1"
SEQ = "Blues"          # sequential: one hue, light->dark
LR  = ["1e-6", "5e-6", "1e-5", "5e-5", "1e-4"]

# +1 = higher is better, -1 = lower is better
DIRECTION = {
    "pearson": +1, "pearson_de": +1, "pearson_delta": +1, "pearson_delta_de": +1,
    "pearson_delta_top20_de_non_dropout": +1, "pearson_top20_de_non_dropout": +1,
    "mse": -1, "mse_de": -1,
}
LABEL = {
    "pearson": "Pearson", "pearson_de": "Pearson_DE",
    "pearson_delta": "delta Pearson", "pearson_delta_de": "delta Pearson_DE",
    "pearson_delta_top20_de_non_dropout": "delta Pearson top-20 DE",
    "pearson_top20_de_non_dropout": "Pearson top-20 DE",
    "mse": "MSE", "mse_de": "MSE_DE",
}
METRICS = list(DIRECTION)
KEY = ["pearson_delta_de", "pearson_delta_top20_de_non_dropout", "pearson_de", "mse_de"]
STYLE = {"scGPT": ("-", "o"), "scGenePT": ("--", "s")}

DATASETS = [
    ("CD4  cd4_perturb", "59 test perts",
     Path("" + os.environ.get("PROJECT_ROOT", ".") + "/results/cd4_perturb/analysis/scgpt/rankings") / "initial_vs_final_metrics.csv", ["rest", "stim8hr", "stim48hr"]),
    ("CD8  GSE119450", "5 test perts",
     ROOT / "results/cd8_gse119450/analysis/rankings/cd8_finetune_metrics.csv",
     ["nostim", "stim", "full"]),
]


def load(path, conds):
    # dtype={"lr": str} is load-bearing: the column holds "1e-4"/"1e-5", and pandas
    # otherwise coerces it to float, so "1e-4" becomes 0.0001 and every isin(LR) match
    # fails silently -- an empty frame that still renders blank figures without erroring.
    d = pd.read_csv(path, dtype={"lr": str})
    missing = sorted(set(d.lr) - set(LR))
    if missing:
        sys.exit(f"{path}: unexpected lr values {missing}; expected {LR}")
    d = d[d.lr.isin(LR)].copy()
    if d.empty:
        sys.exit(f"{path}: no rows survived the lr filter")
    d["cond"] = pd.Categorical(d["cond"], conds, ordered=True)
    d["lr"] = pd.Categorical(d["lr"], LR, ordered=True)
    return d.sort_values(["cond", "arch", "lr"]), dict(zip(conds, (C1, C2, C3)))


def _tidy(ax, logy=False):
    ax.set_facecolor(SURF)
    ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.tick_params(labelsize=9, colors=INK2, length=3)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#d8d7d2")
    if logy: ax.set_yscale("log")


# --------------------------------------------------------------- F1: metric vs lr
def fig_metric_vs_lr(data):
    n = len(METRICS)
    fig, axes = plt.subplots(n, 2, figsize=(13.5, 3.5 * n))
    fig.patch.set_facecolor(SURF)
    for r, m in enumerate(METRICS):
        for c, (name, ntest, d, P) in enumerate(data):
            ax = axes[r, c]
            for cond, col in P.items():
                for arch, (ls, mk) in STYLE.items():
                    s = d[(d["cond"] == cond) & (d.arch == arch)].set_index("lr")
                    ax.plot(range(len(LR)), s[f"final_{m}"].reindex(LR).values, ls,
                            marker=mk, color=col, lw=1.9, ms=7.5, mec=SURF, mew=1.2)
            _tidy(ax, logy=DIRECTION[m] < 0)
            ax.set_xticks(range(len(LR))); ax.set_xticklabels(LR, fontsize=9.5, color=INK2)
            arrow = "higher is better" if DIRECTION[m] > 0 else "lower is better"
            ax.set_title(f"{LABEL[m]}   ({arrow})", fontsize=11, color=INK, pad=8)
            if r == n - 1: ax.set_xlabel("learning rate", fontsize=9.5, color=INK2)
            if c == 0: ax.set_ylabel(LABEL[m], fontsize=9.5, color=INK2)
            if r == 0:
                ax.text(0.5, 1.26, f"{name}   ({ntest})", transform=ax.transAxes,
                        ha="center", fontsize=13, color=INK, fontweight="bold")
        if DIRECTION[m] > 0:      # share y across the CD4/CD8 pair
            lo = min(axes[r, 0].get_ylim()[0], axes[r, 1].get_ylim()[0])
            hi = max(axes[r, 0].get_ylim()[1], axes[r, 1].get_ylim()[1])
            axes[r, 0].set_ylim(lo, hi); axes[r, 1].set_ylim(lo, hi)
    for c, (_, _, _, P) in enumerate(data):
        h = [plt.Line2D([], [], color=col, ls=ls, marker=mk, ms=7, lw=1.9,
                        label=f"{cond} · {arch}")
             for cond, col in P.items() for arch, (ls, mk) in STYLE.items()]
        axes[-1, c].legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.30),
                           ncol=3, frameon=False, fontsize=9.5, labelcolor=INK2,
                           columnspacing=1.0, handlelength=2.6)
    fig.suptitle("Held-out test metrics by learning rate, condition and architecture",
                 fontsize=15, color=INK, y=0.995)
    fig.text(0.5, 0.980, "solid = scGPT, dashed = scGenePT.  Rows share a y-axis across CD4/CD8.",
             ha="center", fontsize=10, color=MUT)
    fig.tight_layout(rect=[0, 0.028, 1, 0.972])
    fig.savefig(FIG / "metrics_by_lr_condition_arch.png", dpi=180, facecolor=SURF)
    plt.close(fig)


# --------------------------------------------------------------- F2: heatmaps
def fig_heatmaps(data):
    n = len(METRICS)
    fig, axes = plt.subplots(n, 2, figsize=(13, 2.55 * n))
    fig.patch.set_facecolor(SURF)
    for r, m in enumerate(METRICS):
        for c, (name, ntest, d, P) in enumerate(data):
            ax = axes[r, c]; conds = list(P)
            rows = [(cd, a) for cd in conds for a in ("scGPT", "scGenePT")]
            mat = np.full((len(rows), len(LR)), np.nan)
            for i, (cd, a) in enumerate(rows):
                for j, lr in enumerate(LR):
                    v = d[(d["cond"] == cd) & (d.arch == a) & (d.lr == lr)][f"final_{m}"]
                    if len(v): mat[i, j] = v.values[0]
            # sequential ramp, reversed when lower is better, so dark ALWAYS = better
            im = ax.imshow(mat, cmap=SEQ if DIRECTION[m] > 0 else SEQ + "_r",
                           aspect="auto")
            for i in range(len(rows)):
                for j in range(len(LR)):
                    if np.isnan(mat[i, j]): continue
                    lo, hi = np.nanmin(mat), np.nanmax(mat)
                    freq = (mat[i, j] - lo) / (hi - lo + 1e-12)
                    if DIRECTION[m] < 0: freq = 1 - freq
                    ax.text(j, i, f"{mat[i,j]:.3g}", ha="center", va="center",
                            fontsize=7.5, color="white" if freq > 0.6 else INK)
            ax.set_xticks(range(len(LR))); ax.set_xticklabels(LR, fontsize=8.5, color=INK2)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([f"{cd} · {a}" for cd, a in rows], fontsize=8, color=INK2)
            arrow = "higher is better" if DIRECTION[m] > 0 else "lower is better"
            ax.set_title(f"{LABEL[m]}   ({arrow}; dark = better)", fontsize=10.5,
                         color=INK, pad=6)
            for s in ax.spines.values(): s.set_visible(False)
            ax.tick_params(length=0)
            if r == 0:
                ax.text(0.5, 1.42, f"{name}   ({ntest})", transform=ax.transAxes,
                        ha="center", fontsize=13, color=INK, fontweight="bold")
    fig.suptitle("Every run, every metric  (rows = condition × architecture, cols = learning rate)",
                 fontsize=15, color=INK, y=0.996)
    fig.tight_layout(rect=[0, 0, 1, 0.978])
    fig.savefig(FIG / "metrics_heatmaps.png", dpi=180, facecolor=SURF)
    plt.close(fig)


# --------------------------------------------------------------- F3: scGenePT effect
def fig_scgenept(data):
    n = len(METRICS)
    fig, axes = plt.subplots(n, 2, figsize=(13.5, 3.1 * n))
    fig.patch.set_facecolor(SURF)
    x = np.arange(len(LR)); w = 0.26
    for r, m in enumerate(METRICS):
        for c, (name, ntest, d, P) in enumerate(data):
            ax = axes[r, c]; wins = tot = 0
            for k, (cond, col) in enumerate(P.items()):
                sg = d[(d["cond"] == cond) & (d.arch == "scGenePT")].set_index("lr")[f"final_{m}"].reindex(LR).values
                sp = d[(d["cond"] == cond) & (d.arch == "scGPT")].set_index("lr")[f"final_{m}"].reindex(LR).values
                adv = DIRECTION[m] * (sg - sp)
                ax.bar(x + (k - 1) * w, adv, w * 0.92, color=col, zorder=2,
                       edgecolor=SURF, linewidth=1.0)
                ok = ~np.isnan(adv); wins += int((adv[ok] > 0).sum()); tot += int(ok.sum())
            ax.axhline(0, color=INK2, lw=1.0, zorder=3)
            _tidy(ax)
            ax.set_xticks(x); ax.set_xticklabels(LR, fontsize=9.5, color=INK2)
            ax.set_title(f"{LABEL[m]}   —   scGenePT wins {wins}/{tot}",
                         fontsize=10.5, color=INK, pad=8)
            if r == n - 1: ax.set_xlabel("learning rate", fontsize=9.5, color=INK2)
            if c == 0: ax.set_ylabel("scGenePT advantage", fontsize=9, color=INK2)
            if r == 0:
                ax.text(0.5, 1.30, f"{name}   ({ntest})", transform=ax.transAxes,
                        ha="center", fontsize=13, color=INK, fontweight="bold")
        lo = min(axes[r, 0].get_ylim()[0], axes[r, 1].get_ylim()[0])
        hi = max(axes[r, 0].get_ylim()[1], axes[r, 1].get_ylim()[1])
        axes[r, 0].set_ylim(lo, hi); axes[r, 1].set_ylim(lo, hi)
    for c, (_, _, _, P) in enumerate(data):
        h = [plt.Rectangle((0, 0), 1, 1, color=col, label=cond) for cond, col in P.items()]
        axes[-1, c].legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.32),
                           ncol=3, frameon=False, fontsize=10, labelcolor=INK2)
    fig.suptitle("Does scGenePT help?  Paired difference at matched condition and learning rate",
                 fontsize=15, color=INK, y=0.995)
    fig.text(0.5, 0.980, "sign-corrected so positive always means scGenePT is better",
             ha="center", fontsize=10, color=MUT)
    fig.tight_layout(rect=[0, 0.024, 1, 0.972])
    fig.savefig(FIG / "scgenept_advantage_cd4_cd8.png", dpi=180, facecolor=SURF)
    plt.close(fig)


# --------------------------------------------------------------- F4: key metrics bars
def fig_key_bars(data):
    fig, axes = plt.subplots(len(KEY), 2, figsize=(13.5, 3.4 * len(KEY)))
    fig.patch.set_facecolor(SURF)
    x = np.arange(len(LR)); w = 0.14
    for r, m in enumerate(KEY):
        for c, (name, ntest, d, P) in enumerate(data):
            ax = axes[r, c]
            groups = [(cd, a) for cd in P for a in ("scGPT", "scGenePT")]
            for gi, (cd, a) in enumerate(groups):
                v = d[(d["cond"] == cd) & (d.arch == a)].set_index("lr")[f"final_{m}"].reindex(LR).values
                ax.bar(x + (gi - 2.5) * w, v, w * 0.9, color=P[cd],
                       hatch="" if a == "scGPT" else "///",
                       edgecolor=SURF, linewidth=0.8, zorder=2)
            _tidy(ax, logy=DIRECTION[m] < 0)
            ax.set_xticks(x); ax.set_xticklabels(LR, fontsize=9.5, color=INK2)
            arrow = "higher is better" if DIRECTION[m] > 0 else "lower is better"
            ax.set_title(f"{LABEL[m]}   ({arrow})", fontsize=11, color=INK, pad=8)
            if r == len(KEY) - 1: ax.set_xlabel("learning rate", fontsize=9.5, color=INK2)
            if c == 0: ax.set_ylabel(LABEL[m], fontsize=9.5, color=INK2)
            if r == 0:
                ax.text(0.5, 1.26, f"{name}   ({ntest})", transform=ax.transAxes,
                        ha="center", fontsize=13, color=INK, fontweight="bold")
        if DIRECTION[m] > 0:
            lo = min(axes[r, 0].get_ylim()[0], axes[r, 1].get_ylim()[0])
            hi = max(axes[r, 0].get_ylim()[1], axes[r, 1].get_ylim()[1])
            axes[r, 0].set_ylim(lo, hi); axes[r, 1].set_ylim(lo, hi)
    for c, (_, _, _, P) in enumerate(data):
        h = [plt.Rectangle((0, 0), 1, 1, facecolor=col, hatch=hh, edgecolor=SURF,
                           label=f"{cond} · {a}")
             for cond, col in P.items() for a, hh in (("scGPT", ""), ("scGenePT", "///"))]
        axes[-1, c].legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.32),
                           ncol=3, frameon=False, fontsize=9.5, labelcolor=INK2)
    fig.suptitle("Headline metrics as grouped bars  (hatched = scGenePT)",
                 fontsize=15, color=INK, y=0.995)
    fig.tight_layout(rect=[0, 0.026, 1, 0.975])
    fig.savefig(FIG / "key_metrics_grouped_bars.png", dpi=180, facecolor=SURF)
    plt.close(fig)


# --------------------------------------------------------------- F5: boxplots
BOX_METRICS = ["mse_de", "pearson_de", "pearson_delta_de", "pearson_delta_top20_de_non_dropout"]
PRE, FT = "#8a8984", C1
LINE_SEP = "#d8d7d2"           # neutral gray = baseline, slot-1 blue = fine-tuned


def fig_boxplots(data):
    """
    Pretrained vs fine-tuned held-out metrics, split by architecture, both screens.

    "Pretrained" is each run's initial_test_metrics.json -- the model scored before any
    fine-tuning. It depends on condition and architecture but not on learning rate (the
    five lr copies agree to ~1e-5), so it is collapsed to ONE point per condition:
    n=3 per (screen, architecture). A 3-point box is only a rough summary; the points
    themselves are the data. scGenePT's pretrained values differ from scGPT's because its
    GO-embedding layers start randomly initialised -- no pretrained scGenePT checkpoint exists.

    colour = architecture; hatched = pretrained, solid = fine-tuned.
    """
    rng = np.random.default_rng(0)
    ARCH_COL = {"scGPT": C1, "scGenePT": C2}
    ARCH_MK = {"scGPT": "o", "scGenePT": "s"}
    order = [("pre", "scGPT"), ("pre", "scGenePT"), ("ft", "scGPT"), ("ft", "scGenePT")]
    offs = [0.0, 0.8, 2.0, 2.8]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.8))
    fig.patch.set_facecolor(SURF)
    for ax, m in zip(axes.ravel(), BOX_METRICS):
        ticks, centres = {}, []
        for k, (name, ntest, d, P) in enumerate(data):
            base = k * 4.4
            centres.append((base + 1.4, name))
            pre = (d.groupby(["cond", "arch"], observed=True)[f"initial_{m}"]
                    .first().reset_index().rename(columns={f"initial_{m}": "v"}))
            ft = d[["cond", "arch", f"final_{m}"]].rename(columns={f"final_{m}": "v"})
            for (stage, arch), off in zip(order, offs):
                g = (pre if stage == "pre" else ft)
                v = g[g.arch == arch]["v"].values
                x, col = base + off, ARCH_COL[arch]
                ax.boxplot([v], positions=[x], widths=0.62, patch_artist=True,
                           showfliers=False, zorder=2,
                           medianprops=dict(color=INK, lw=1.8),
                           whiskerprops=dict(color=col, lw=1.3),
                           capprops=dict(color=col, lw=1.3),
                           boxprops=dict(facecolor=(col if stage == "ft" else SURF),
                                         edgecolor=col, lw=1.4,
                                         alpha=0.30 if stage == "ft" else 1.0,
                                         hatch=None if stage == "ft" else "////"))
                ax.scatter(x + rng.uniform(-0.17, 0.17, len(v)), v, marker=ARCH_MK[arch],
                           s=34, color=col, edgecolors=SURF, linewidths=0.9, zorder=3)
                ticks[x] = (f"{'pretrained' if stage == 'pre' else 'fine-tuned'}\n"
                            f"n={len(v)}\n{np.median(v):.3g}")
        _tidy(ax, logy=DIRECTION[m] < 0)
        ax.set_xticks(list(ticks)); ax.set_xticklabels(list(ticks.values()),
                                                     fontsize=7.8, color=INK2, linespacing=1.3)
        ax.tick_params(axis="x", length=0, pad=6)
        for xc, lbl in centres:
            ax.text(xc, -0.27, lbl, transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=10.5, color=INK, fontweight="bold")
        ax.axvline(3.8, color=LINE_SEP, lw=1.0, zorder=0)
        ax.set_xlim(-0.6, 7.8)
        arrow = "higher is better" if DIRECTION[m] > 0 else "lower is better, log scale"
        ax.set_title(f"{LABEL[m]}   ({arrow})", fontsize=11.5, color=INK, pad=8)
        if DIRECTION[m] > 0:
            ax.axhline(0, color=MUT, lw=0.8, ls=(0, (3, 3)), zorder=1)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=C1, alpha=0.45, edgecolor=C1, label="scGPT"),
         plt.Rectangle((0, 0), 1, 1, facecolor=C2, alpha=0.45, edgecolor=C2, label="scGenePT"),
         plt.Rectangle((0, 0), 1, 1, facecolor=SURF, edgecolor=INK2, hatch="////",
                       label="pretrained (hatched)"),
         plt.Rectangle((0, 0), 1, 1, facecolor="#c9c8c3", edgecolor=INK2,
                       label="fine-tuned (solid)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=10,
               labelcolor=INK2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Held-out test metrics: pretrained vs fine-tuned, by architecture",
                 fontsize=15, color=INK, y=0.99)
    fig.text(0.5, 0.957, "under each box: stage, n, median.  fine-tuned n=15 per architecture "
                         "(3 conditions x 5 lr); pretrained n=3 (one per condition).  "
                         "CD4 metrics on 59 test perturbations, CD8 on 5.",
             ha="center", fontsize=9, color=MUT)
    fig.tight_layout(rect=[0, 0.045, 1, 0.947], h_pad=4.5)
    fig.savefig(FIG / "metrics_boxplot_pretrained_vs_finetuned.png", dpi=180, facecolor=SURF)
    plt.close(fig)

def fig_boxplots_by_condition(data):
    """
    Same comparison as fig_boxplots, split by biological condition as small multiples.

    rows = metric, columns = condition (CD4's three, then CD8's three). In each panel:
    fine-tuned boxes per architecture, n=5 (one per learning rate), and the pretrained
    value as a single hollow marker beside its box -- n=1, because the pretrained
    evaluation does not depend on learning rate, so a box would be meaningless.
    y is shared across a row so conditions are directly comparable.
    """
    rng = np.random.default_rng(0)
    ARCH_COL = {"scGPT": C1, "scGenePT": C2}
    ARCH_MK = {"scGPT": "o", "scGenePT": "s"}
    cols = [(name, ntest, d, cond) for name, ntest, d, P in data for cond in P]
    nr, nc = len(BOX_METRICS), len(cols)
    fig, axes = plt.subplots(nr, nc, figsize=(2.9 * nc, 3.3 * nr), sharey="row", squeeze=False)
    fig.patch.set_facecolor(SURF)
    for r, m in enumerate(BOX_METRICS):
        for c, (name, ntest, d, cond) in enumerate(cols):
            ax = axes[r, c]
            sub = d[d["cond"] == cond]
            ticks = {}
            for k, arch in enumerate(("scGPT", "scGenePT")):
                col = ARCH_COL[arch]; xp, xf = k * 1.55, k * 1.55 + 0.62
                g = sub[sub.arch == arch]
                pre = g[f"initial_{m}"].iloc[0]
                ft = g[f"final_{m}"].values
                ax.scatter([xp], [pre], marker=ARCH_MK[arch], s=70, facecolors=SURF,
                           edgecolors=col, linewidths=1.8, zorder=3)
                ax.boxplot([ft], positions=[xf], widths=0.5, patch_artist=True,
                           showfliers=False, zorder=2,
                           medianprops=dict(color=INK, lw=1.7),
                           whiskerprops=dict(color=col, lw=1.2), capprops=dict(color=col, lw=1.2),
                           boxprops=dict(facecolor=col, edgecolor=col, lw=1.2, alpha=0.30))
                ax.scatter(xf + rng.uniform(-0.13, 0.13, len(ft)), ft, marker=ARCH_MK[arch],
                           s=26, color=col, edgecolors=SURF, linewidths=0.8, zorder=3)
                ticks[xp] = "pre"; ticks[xf] = "tuned"
            _tidy(ax, logy=DIRECTION[m] < 0)
            ax.set_xticks(list(ticks)); ax.set_xticklabels(list(ticks.values()), fontsize=8, color=INK2)
            ax.tick_params(axis="x", length=0)
            ax.set_xlim(-0.45, 2.62)
            if DIRECTION[m] > 0:
                ax.axhline(0, color=MUT, lw=0.8, ls=(0, (3, 3)), zorder=1)
            if r == 0:
                ax.set_title(cond, fontsize=11, color=INK, pad=6)
            if c == 0:
                arrow = "↑ better" if DIRECTION[m] > 0 else "↓ better, log"
                ax.set_ylabel(f"{LABEL[m]}\n({arrow})", fontsize=9.5, color=INK2)
    # screen headers over each 3-column block
    for k, (name, ntest, d, P) in enumerate(data):
        left, right = axes[0, 3 * k].get_position(), axes[0, 3 * k + 2].get_position()
    fig.tight_layout(rect=[0, 0.04, 1, 0.925], w_pad=0.6, h_pad=1.6)
    for k, (name, ntest, d, P) in enumerate(data):
        l = axes[0, 3 * k].get_position(); rgt = axes[0, 3 * k + 2].get_position()
        xc = (l.x0 + rgt.x1) / 2
        fig.text(xc, rgt.y1 + 0.028, f"{name}   ({ntest})", ha="center", fontsize=12.5,
                 color=INK, fontweight="bold")
        fig.add_artist(plt.Line2D([l.x0, rgt.x1], [rgt.y1 + 0.022] * 2, color="#d8d7d2",
                                  lw=1.0, transform=fig.transFigure))
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=C1, alpha=0.45, edgecolor=C1, label="scGPT"),
         plt.Rectangle((0, 0), 1, 1, facecolor=C2, alpha=0.45, edgecolor=C2, label="scGenePT"),
         plt.Line2D([], [], ls="", marker="o", ms=8, mfc=SURF, mec=INK2, mew=1.6,
                    label="pretrained (single value)"),
         plt.Rectangle((0, 0), 1, 1, facecolor="#c9c8c3", edgecolor=INK2,
                       label="fine-tuned (box, n=5 learning rates)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=10,
               labelcolor=INK2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Pretrained vs fine-tuned by biological condition and architecture",
                 fontsize=15, color=INK, y=0.99)
    fig.savefig(FIG / "metrics_boxplot_by_condition.png", dpi=170, facecolor=SURF)
    plt.close(fig)


# --------------------------------------------------------------- tables
def tables(data):
    best, overall, adv = [], [], []
    for name, ntest, d, P in data:
        ds = name.split()[0]
        for m in METRICS:
            col = f"final_{m}"
            b = d.sort_values(col, ascending=DIRECTION[m] < 0).iloc[0]
            best.append({"dataset": ds, "metric": LABEL[m], "best_value": b[col],
                         "condition": b["cond"], "architecture": b["arch"], "lr": b["lr"]})
        g = d.copy()
        for m in METRICS:                       # min-max to [0,1], 1 = best
            v = g[f"final_{m}"].astype(float)
            rng = v.max() - v.min() or 1.0
            s = (v - v.min()) / rng
            g[m + "_g"] = 1 - s if DIRECTION[m] < 0 else s
        g["overall"] = g[[m + "_g" for m in METRICS]].mean(axis=1)
        for _, x in g.sort_values("overall", ascending=False).iterrows():
            overall.append({"dataset": ds, "run": x["run"], "condition": x["cond"],
                            "architecture": x["arch"], "lr": x["lr"],
                            "overall_score": round(x["overall"], 4)})
        for m in METRICS:
            piv = d.pivot_table(index=["cond", "lr"], columns="arch",
                                values=f"final_{m}", observed=True)
            imp = DIRECTION[m] * (piv["scGenePT"] - piv["scGPT"])
            adv.append({"dataset": ds, "metric": LABEL[m],
                        "mean_scGenePT_advantage": round(imp.mean(), 5),
                        "frac_runs_scGenePT_better": round((imp > 0).mean(), 3),
                        "n_pairs": int(imp.notna().sum())})
    ranks = rank_table(data)
    for df, fn in ((pd.DataFrame(best), "best_config_per_metric.csv"),
                   (pd.DataFrame(overall), "overall_ranking.csv"),
                   (pd.DataFrame(adv), "scgenept_advantage_summary.csv"),
                   (ranks, "metric_rankings.csv")):
        df.to_csv(FIG / fn, index=False)
    return pd.DataFrame(best), pd.DataFrame(overall), pd.DataFrame(adv), ranks


def rank_table(data):
    """
    Rank every run under every metric independently. 1 = best, direction-corrected,
    so a low rank always means good regardless of whether the metric is maximised
    or minimised. `mean_rank` averages across all 8; `rank_spread` is max-min, which
    exposes runs that look excellent under one metric and terrible under another --
    the metrics do not agree, so a small spread is itself a quality signal.
    """
    out = []
    for name, ntest, d, P in data:
        g = d[["run", "cond", "arch", "lr"]].copy()
        g.insert(0, "dataset", name.split()[0])
        for m in METRICS:
            asc = DIRECTION[m] > 0          # higher better -> rank descending
            g[f"rank_{LABEL[m]}"] = d[f"final_{m}"].rank(ascending=not asc,
                                                          method="min").astype(int)
        rcols = [c for c in g.columns if c.startswith("rank_")]
        g["mean_rank"] = g[rcols].mean(axis=1).round(2)
        g["best_rank"] = g[rcols].min(axis=1)
        g["worst_rank"] = g[rcols].max(axis=1)
        g["rank_spread"] = g["worst_rank"] - g["best_rank"]
        out.append(g.sort_values("mean_rank"))
    return pd.concat(out, ignore_index=True)


def main():
    data = [(n, nt, *load(p, c)) for n, nt, p, c in DATASETS]
    data = [(n, nt, d, P) for (n, nt, d, P) in data]
    fig_metric_vs_lr(data); fig_heatmaps(data); fig_scgenept(data); fig_key_bars(data)
    fig_boxplots(data)
    fig_boxplots_by_condition(data)
    best, overall, adv, ranks = tables(data)
    print(f"4 figures + 4 CSVs -> {FIG}\n")
    print("=== best configuration per metric ===")
    print(best.to_string(index=False))
    print("\n=== top 5 overall per dataset (mean normalised score across all 8 metrics) ===")
    print(overall.groupby("dataset").head(5).to_string(index=False))
    print("\n=== scGenePT advantage ===")
    print(adv.to_string(index=False))
    show = ["dataset", "run"] + [f"rank_{LABEL[m]}" for m in KEY] + \
           ["mean_rank", "rank_spread"]
    for ds in ranks.dataset.unique():
        sub = ranks[ranks.dataset == ds]
        print(f"\n=== {ds}: runs ranked by mean rank across all 8 metrics "
              f"(1 = best; spread = max-min rank) ===")
        print(sub[show].head(10).to_string(index=False))
        print(f"  most CONSISTENT (smallest spread): "
              f"{', '.join(sub.nsmallest(3,'rank_spread').run)}")
        print(f"  least consistent                 : "
              f"{', '.join(sub.nlargest(3,'rank_spread').run)}")


if __name__ == "__main__":
    main()
