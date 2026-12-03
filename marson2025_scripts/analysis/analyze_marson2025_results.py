#!/usr/bin/env python3
"""
Analyze and visualize the Marson 2025 perturbation prediction results.

The summary workbook contains one row per experimental run, indexed as:
    {Condition}_{scGenePT flag}_{learning rate}
e.g.  Stim8hr_Scgenept_1e-5

Design factors
--------------
  * Condition      : Rest, Stim8hr, Stim48hr   (biological state)
  * scGenePT       : Scgenept vs Noscgenept    (model variant)
  * Learning rate  : 1e-6, 5e-6, 1e-5, 5e-5, 1e-4

Metrics (8): MSE, MSE_DE (lower is better) and six Pearson-style
correlations (higher is better).

Outputs a set of PNGs into ./plots and a couple of ranked-summary CSVs.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
XLSX = HERE / "marson2025_perturbation_results_summary.xlsx"
OUT = HERE / "plots"
OUT.mkdir(exist_ok=True)

CONDITIONS = ["Rest", "Stim8hr", "Stim48hr"]
LR_ORDER = ["1e-6", "5e-6", "1e-5", "5e-5", "1e-4"]
LR_NUM = {"1e-6": 1e-6, "5e-6": 5e-6, "1e-5": 1e-5, "5e-5": 5e-5, "1e-4": 1e-4}

# Direction of "better" for each metric: +1 = higher is better, -1 = lower is better
METRIC_DIRECTION = {
    "MSE": -1,
    "MSE_DE": -1,
    "Pearson": +1,
    "Pearson_DE": +1,
    "Pearson_Delta": +1,
    "Pearson_Delta_DE": +1,
    "Pearson_Delta_Top20_De_Non_Dropout": +1,
    "Pearson_Top20_DE_Non_Dropout": +1,
}
METRICS = list(METRIC_DIRECTION)

# Metrics considered the "headline" quality signals (delta correlations on DE genes
# are the most meaningful for perturbation prediction).
KEY_METRICS = [
    "Pearson_Delta_DE",
    "Pearson_Delta_Top20_De_Non_Dropout",
    "Pearson_DE",
    "MSE_DE",
]

COND_PALETTE = {"Rest": "#4C72B0", "Stim8hr": "#DD8452", "Stim48hr": "#55A868"}
SCG_DASH = {"Scgenept": "-", "Noscgenept": "--"}
SCG_MARKER = {"Scgenept": "o", "Noscgenept": "s"}
SCG_LABEL = {"Scgenept": "scGenePT", "Noscgenept": "No scGenePT"}

sns.set_theme(style="whitegrid", context="talk")
mpl.rcParams["figure.dpi"] = 110
mpl.rcParams["savefig.dpi"] = 160
mpl.rcParams["axes.titleweight"] = "bold"


# --------------------------------------------------------------------------- #
# Load & tidy
# --------------------------------------------------------------------------- #
def load() -> pd.DataFrame:
    raw = pd.read_excel(XLSX, sheet_name="Sheet1")
    raw = raw.rename(columns={raw.columns[0]: "run"})
    raw = raw.dropna(subset=["run"])
    # keep only real metric columns
    raw = raw[["run"] + METRICS].copy()

    def parse(run: str):
        m = re.match(r"^(Rest|Stim8hr|Stim48hr)_(Scgenept|Noscgenept)_(\S+)$", run)
        if not m:
            raise ValueError(f"Unparseable run label: {run!r}")
        return m.group(1), m.group(2), m.group(3)

    parsed = raw["run"].apply(parse)
    raw["Condition"] = parsed.apply(lambda t: t[0])
    raw["scGenePT"] = parsed.apply(lambda t: t[1])
    raw["LR"] = parsed.apply(lambda t: t[2])

    raw["Condition"] = pd.Categorical(raw["Condition"], CONDITIONS, ordered=True)
    raw["LR"] = pd.Categorical(raw["LR"], LR_ORDER, ordered=True)
    raw["LR_num"] = raw["LR"].map(LR_NUM).astype(float)
    raw["variant"] = raw["scGenePT"].map(SCG_LABEL)
    return raw.sort_values(["Condition", "scGenePT", "LR"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Plot 1 - metric vs learning rate, small multiples (one panel per metric)
# --------------------------------------------------------------------------- #
def plot_metric_vs_lr(df: pd.DataFrame):
    ncol = 4
    nrow = int(np.ceil(len(METRICS) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6 * ncol, 4.6 * nrow))
    axes = axes.ravel()

    for ax, metric in zip(axes, METRICS):
        for cond in CONDITIONS:
            for scg in ["Scgenept", "Noscgenept"]:
                sub = df[(df.Condition == cond) & (df.scGenePT == scg)].sort_values("LR")
                ax.plot(
                    range(len(LR_ORDER)),
                    sub[metric].values,
                    marker=SCG_MARKER[scg],
                    linestyle=SCG_DASH[scg],
                    color=COND_PALETTE[cond],
                    markersize=7,
                    linewidth=2,
                    alpha=0.9,
                    label=f"{cond} - {SCG_LABEL[scg]}",
                )
        arrow = "lower better" if METRIC_DIRECTION[metric] < 0 else "higher better"
        ax.set_title(f"{metric}   ({arrow})", fontsize=13)
        ax.set_xticks(range(len(LR_ORDER)))
        ax.set_xticklabels(LR_ORDER, rotation=0, fontsize=10)
        ax.set_xlabel("learning rate")
        ax.tick_params(axis="y", labelsize=9)

    for ax in axes[len(METRICS):]:
        ax.set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3, fontsize=11,
        frameon=False, bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle("Metric vs. learning rate - by condition & model variant", fontsize=17, y=1.0)
    fig.tight_layout(rect=[0, 0.05, 1, 0.99])
    fig.savefig(OUT / "01_metric_vs_learning_rate.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Plot 2 - heatmaps: (Condition x variant) rows vs LR columns, one per metric
# --------------------------------------------------------------------------- #
def plot_heatmaps(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 4, figsize=(22, 9))
    axes = axes.ravel()
    row_order = [(c, s) for c in CONDITIONS for s in ["Noscgenept", "Scgenept"]]
    row_labels = [f"{c}\n{SCG_LABEL[s]}" for c, s in row_order]

    for ax, metric in zip(axes, METRICS):
        mat = np.full((len(row_order), len(LR_ORDER)), np.nan)
        for i, (c, s) in enumerate(row_order):
            for j, lr in enumerate(LR_ORDER):
                v = df[(df.Condition == c) & (df.scGenePT == s) & (df.LR == lr)][metric]
                if len(v):
                    mat[i, j] = v.values[0]
        better_high = METRIC_DIRECTION[metric] > 0
        cmap = "viridis" if better_high else "viridis_r"
        sns.heatmap(
            mat, ax=ax, cmap=cmap, annot=True, fmt=".3g",
            annot_kws={"fontsize": 7.5},
            xticklabels=LR_ORDER,
            yticklabels=row_labels if ax in (axes[0], axes[4]) else False,
            cbar_kws={"shrink": 0.7},
        )
        arrow = "lower better" if not better_high else "higher better"
        ax.set_title(f"{metric} ({arrow})", fontsize=11)
        ax.set_xlabel("LR", fontsize=9)
        ax.tick_params(labelsize=8)

    fig.suptitle("Per-metric heatmaps (rows = condition x variant, cols = learning rate)",
                 fontsize=16, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "02_heatmaps_by_metric.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Plot 3 - scGenePT vs No-scGenePT paired comparison (per metric, per condition)
# --------------------------------------------------------------------------- #
def plot_scgenept_effect(df: pd.DataFrame):
    """Bar of (scGenePT - NoscGenePT), oriented so positive = scGenePT better."""
    fig, axes = plt.subplots(2, 4, figsize=(22, 9))
    axes = axes.ravel()
    x = np.arange(len(LR_ORDER))
    width = 0.25

    for ax, metric in zip(axes, METRICS):
        direction = METRIC_DIRECTION[metric]
        for k, cond in enumerate(CONDITIONS):
            sc = df[(df.Condition == cond) & (df.scGenePT == "Scgenept")].set_index("LR")[metric]
            no = df[(df.Condition == cond) & (df.scGenePT == "Noscgenept")].set_index("LR")[metric]
            sc = sc.reindex(LR_ORDER).values
            no = no.reindex(LR_ORDER).values
            improvement = direction * (sc - no)  # >0 => scGenePT better
            ax.bar(x + (k - 1) * width, improvement, width,
                   color=COND_PALETTE[cond], label=cond, alpha=0.9)
        ax.axhline(0, color="k", lw=1)
        ax.set_title(metric, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(LR_ORDER, fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlabel("LR", fontsize=9)

    axes[0].set_ylabel("scGenePT advantage\n(positive = scGenePT better)", fontsize=10)
    axes[4].set_ylabel("scGenePT advantage\n(positive = scGenePT better)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=12, frameon=False)
    fig.suptitle("Effect of scGenePT (direction-corrected: positive = scGenePT wins)",
                 fontsize=16, y=1.02)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(OUT / "03_scgenept_effect.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Plot 4 - condition comparison for the key metrics (grouped bars)
# --------------------------------------------------------------------------- #
def plot_condition_comparison(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    axes = axes.ravel()
    x = np.arange(len(LR_ORDER))
    width = 0.11

    for ax, metric in zip(axes, KEY_METRICS):
        groups = [(c, s) for c in CONDITIONS for s in ["Noscgenept", "Scgenept"]]
        for gi, (c, s) in enumerate(groups):
            vals = (df[(df.Condition == c) & (df.scGenePT == s)]
                    .set_index("LR")[metric].reindex(LR_ORDER).values)
            hatch = "" if s == "Noscgenept" else "//"
            ax.bar(x + (gi - 2.5) * width, vals, width,
                   color=COND_PALETTE[c], hatch=hatch, edgecolor="white", linewidth=0.4,
                   label=f"{c} - {SCG_LABEL[s]}")
        arrow = "lower better" if METRIC_DIRECTION[metric] < 0 else "higher better"
        ax.set_title(f"{metric}  ({arrow})", fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(LR_ORDER)
        ax.set_xlabel("learning rate")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=10, frameon=False)
    fig.suptitle("Key metrics across conditions, variants, and learning rates", fontsize=16, y=1.0)
    fig.tight_layout(rect=[0, 0.06, 1, 0.99])
    fig.savefig(OUT / "04_key_metrics_grouped_bars.png", bbox_inches="tight")
    plt.close(fig)



# --------------------------------------------------------------------------- #
# Plot 5 - within-condition ranking by Pearson_Delta_DE, with resolution band
# --------------------------------------------------------------------------- #
# A scalar ranking implies an ordering the data cannot always support. Two runs are
# only distinguishable if their difference exceeds the noise in the metric itself.
#
# Pearson_Delta_DE is a mean over the per-perturbation values of one test split. Runs
# within a condition share that split, so comparing them is PAIRED and the (large)
# between-perturbation variance cancels. The half-widths below are the 95% CI of that
# paired difference, measured over all 45 within-condition run pairs:
#
#     condition   paired SD   n_perts   95% half-width
#     Rest          0.158        59         0.040
#     Stim8hr       0.244        60         0.062
#     Stim48hr      0.278        60         0.070
#
# Conditions are shown in separate panels on purpose: they were screened on almost
# disjoint gene sets (only 21 of ~240 perturbations shared between Rest and Stim8hr),
# and ~91% of this metric's variance is between perturbations, so a cross-condition
# comparison of the mean is confounded by which genes each condition happened to test.
PAIRED_CI_HALFWIDTH = {"Rest": 0.040, "Stim8hr": 0.062, "Stim48hr": 0.070}


def plot_ranking_with_resolution(df: pd.DataFrame, metric: str = "Pearson_Delta_DE"):
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(6.5 * len(CONDITIONS), 6.4),
                             sharex=False)
    for ax, cond in zip(np.atleast_1d(axes), CONDITIONS):
        sub = df[df.Condition == cond].sort_values(metric, ascending=True)
        if sub.empty:
            ax.set_visible(False)
            continue
        hw = PAIRED_CI_HALFWIDTH[cond]
        best = sub[metric].max()
        labels = [f"{lr}  {'sg' if s == 'Scgenept' else '  '}"
                  for lr, s in zip(sub.LR.astype(str), sub.scGenePT)]
        y = np.arange(len(sub))

        # everything within one half-width of the best is tied with it
        tied = sub[metric] >= best - hw
        ax.axvspan(best - hw, best, color=COND_PALETTE[cond], alpha=0.13, zorder=0,
                   label=f"within noise of best (+/-{hw:.3f})")
        ax.axvline(best, color=COND_PALETTE[cond], lw=1.4, ls="--", zorder=1)

        ax.errorbar(sub[metric], y, xerr=hw, fmt="none",
                    ecolor="0.55", elinewidth=1.1, capsize=3, zorder=2)
        ax.scatter(sub[metric], y, s=90, zorder=3, edgecolor="white", linewidth=0.8,
                   color=[COND_PALETTE[cond] if t else "0.7" for t in tied],
                   marker="o")
        for yi, (v, t) in enumerate(zip(sub[metric], tied)):
            ax.text(v + hw + 0.004, yi, f"{v:.3f}", va="center", fontsize=9,
                    color="0.25" if t else "0.55")

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=10, family="monospace")
        ax.set_xlabel(metric)
        ax.set_title(f"{cond}   ({int(tied.sum())} of {len(sub)} tied for best)", fontsize=13)
        ax.margins(x=0.18)
        ax.legend(loc="lower right", fontsize=9, frameon=True)

    fig.suptitle(
        f"{metric}: within-condition ranking with paired 95% resolution\n"
        "error bars = smallest difference the split can resolve; grey = not separable from best",
        fontsize=15, y=1.04)
    fig.tight_layout()
    fig.savefig(OUT / "05_ranking_with_resolution.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Overall normalized score (used by the summary tables, no figure)
# --------------------------------------------------------------------------- #
def compute_normalized(df: pd.DataFrame) -> pd.DataFrame:
    """Min-max normalize each metric to [0,1] where 1 = best, then average
    the normalized 'goodness' across all 8 metrics for each run."""
    norm = df.copy()
    for metric in METRICS:
        col = df[metric].astype(float)
        lo, hi = col.min(), col.max()
        rng = hi - lo if hi > lo else 1.0
        g = (col - lo) / rng
        if METRIC_DIRECTION[metric] < 0:  # lower is better -> invert
            g = 1 - g
        norm[metric + "_g"] = g
    gcols = [m + "_g" for m in METRICS]
    norm["overall"] = norm[gcols].mean(axis=1)
    return norm


# --------------------------------------------------------------------------- #
# Summary tables
# --------------------------------------------------------------------------- #
def write_summaries(df: pd.DataFrame, norm: pd.DataFrame):
    # Best run per metric
    rows = []
    for metric in METRICS:
        asc = METRIC_DIRECTION[metric] < 0
        best = df.sort_values(metric, ascending=asc).iloc[0]
        rows.append({
            "metric": metric,
            "best_value": best[metric],
            "Condition": best["Condition"],
            "variant": SCG_LABEL[best["scGenePT"]],
            "LR": best["LR"],
        })
    best_tbl = pd.DataFrame(rows)
    best_tbl.to_csv(OUT / "best_config_per_metric.csv", index=False)

    # Overall ranking (by mean normalized score)
    overall = (norm[["Condition", "variant", "LR", "overall"]]
               .sort_values("overall", ascending=False).reset_index(drop=True))
    overall.to_csv(OUT / "overall_ranking.csv", index=False)

    # scGenePT vs No: mean direction-corrected improvement per metric
    imp_rows = []
    for metric in METRICS:
        d = METRIC_DIRECTION[metric]
        piv = df.pivot_table(index=["Condition", "LR"], columns="scGenePT",
                             values=metric, observed=True)
        improvement = d * (piv["Scgenept"] - piv["Noscgenept"])
        imp_rows.append({
            "metric": metric,
            "mean_scGenePT_advantage": improvement.mean(),
            "frac_runs_scGenePT_better": (improvement > 0).mean(),
        })
    pd.DataFrame(imp_rows).to_csv(OUT / "scgenept_advantage_summary.csv", index=False)

    return best_tbl, overall, pd.DataFrame(imp_rows)


# --------------------------------------------------------------------------- #
def main():
    df = load()
    print(f"Loaded {len(df)} runs  "
          f"({df.Condition.nunique()} conditions x "
          f"{df.scGenePT.nunique()} variants x {df.LR.nunique()} learning rates)")

    plot_metric_vs_lr(df)
    plot_heatmaps(df)
    plot_scgenept_effect(df)
    plot_condition_comparison(df)
    plot_ranking_with_resolution(df)
    norm = compute_normalized(df)
    best_tbl, overall, imp = write_summaries(df, norm)

    print(f"\nWrote {len(list(OUT.glob('*.png')))} figures + 3 CSV summaries to: {OUT}")
    print("\n=== Best configuration per metric ===")
    print(best_tbl.to_string(index=False))
    print("\n=== Top 5 overall (mean normalized score) ===")
    print(overall.head(5).to_string(index=False))
    print("\n=== scGenePT advantage (direction-corrected) ===")
    print(imp.to_string(index=False))


if __name__ == "__main__":
    main()
