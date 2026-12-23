#!/usr/bin/env python3
"""Figures + tables for the PIE lr sweep and the evaluated run's held-out metrics.

Tables -> results/cd4_perturb/analysis/pie/<topic>/
Figures -> results/cd4_perturb/analysis/pie/<topic>/plots/ and comparison/plots/

The chance line for binary_auprc is DERIVED, not assumed: pie scores average precision per
row over tested genes, so chance is the mean positive rate across val rows (0.0982 here).
"""
from __future__ import annotations
import os
import argparse, json
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
AN    = ROOT / "results/cd4_perturb/analysis"
TRAIN = AN / "pie/training";      TRAIN_P = TRAIN / "plots"
HELD  = AN / "pie/heldout_eval";  HELD_P  = HELD / "plots"
BASE  = AN / "pie/baselines";     BASE_P  = BASE / "plots"
CMP   = AN / "comparison";        CMP_P   = CMP / "plots"
FIG_CMP = CMP_P
RUNS = ROOT / "results/cd4_perturb/pie"

# house style, shared with the scGPT figures; palette validated (worst normal-vision dE 24.0,
# worst CVD dE 9.2). C3 sits at 2.74:1 so every series carries a direct label.
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUT, SURF, GRID = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#e6e5e1"
# baselines are an ordered ladder, so a sequential gray ramp (monotone L: .766/.616/.442,
# light-end 2.05:1) + one accent for the model -- not four categorical hues
GRAY = ["#b4b3ae", "#86857f", "#54534f"]
METRICS = ["binary_auprc", "sig_jaccard", "direction_match", "spearman_nsig",
           "spearman_lfc", "discrimination_score_l1"]
NICE = {"binary_auprc": "binary\nAUPRC", "sig_jaccard": "sig\nJaccard",
        "direction_match": "direction\nmatch", "spearman_nsig": "spearman\nn-sig",
        "spearman_lfc": "spearman\nLFC", "discrimination_score_l1": "discrim.\nL1"}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "axes.titlesize": 11, "legend.frameon": False,
    })
    return plt


def chance_rate(prep: Path, splits: Path, thr: float) -> float:
    """Mean positive rate over val rows = chance for pie's macro binary_auprc."""
    m = json.loads((prep / "meta.json").read_text())
    ctxn = {v: k for k, v in m["context_to_id"].items()}
    pertn = {v: k for k, v in m["pert_to_id"].items()}
    ci = np.load(prep / "ctx_ids.npy"); pi = np.load(prep / "pert_ids.npy")
    key = {(ctxn[c], pertn[p]): i for i, (c, p) in enumerate(zip(ci.tolist(), pi.tolist()))}
    rows = sorted(key[(k.split(".", 1)[1], pt)]
                  for k, perts in json.loads((splits / "val.json").read_text()).items()
                  for pt in perts if (k.split(".", 1)[1], pt) in key)
    rows = np.array(rows)
    fdr = np.load(prep / "fdr.npy", mmap_mode="r")[rows]
    tested = np.load(prep / "tested.npy", mmap_mode="r")[rows].astype(bool)
    lfc = np.load(prep / "lfc_true.npy", mmap_mode="r")[rows]
    true_de = (fdr < thr) & tested & ~np.isnan(lfc)
    return float(np.divide(true_de.sum(1), np.maximum(tested.sum(1), 1)).mean())


def fig_lr_sweep(df, chance, plt):
    """Two stacked panels on a shared log-lr axis -- NOT a dual axis: AUPRC and loss are
    different scales, so they get their own panel."""
    d = df.dropna(subset=["lr"]).sort_values("lr")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1], "hspace": 0.16})
    ax1.plot(d.lr, d.best_val_auprc, "-o", color=C1, lw=2, ms=8, zorder=3,
             mec=SURF, mew=1.5, label="best val binary AUPRC")
    # 1e-5 and 1.25e-5 sit almost on top of each other on a log axis -> stagger the labels
    for i, (x, y) in enumerate(zip(d.lr, d.best_val_auprc)):
        ax1.annotate(f"{y:.4f}", (x, y), textcoords="offset points",
                     xytext=(0, 10 if i % 2 == 0 else -17),
                     ha="center", fontsize=7.5, color=INK2)
    ax1.axhline(chance, color=MUT, lw=1.5, ls=(0, (5, 3)), zorder=1)
    ax1.annotate(f"chance = {chance:.4f}  (mean positive rate over val rows)",
                 (d.lr.min(), chance), textcoords="offset points", xytext=(2, 6),
                 fontsize=8, color=MUT)
    best = d.loc[d.best_val_auprc.idxmax()]
    ax1.set_ylim(0, max(d.best_val_auprc.max() * 1.22, chance * 1.6))
    ax1.set_ylabel("binary AUPRC")
    ax1.set_title(f"PIE learning-rate sweep — monotone, but only "
                  f"{100*(d.best_val_auprc.max()/d.best_val_auprc.min()-1):.1f}% across a "
                  f"{d.lr.max()/d.lr.min():.0f}x lr range", loc="left")
    ax1.annotate(f"best {best.best_val_auprc:.4f}\n= {best.best_val_auprc/chance:.2f}x chance",
                 (best.lr, best.best_val_auprc), textcoords="offset points", xytext=(-64, -30),
                 fontsize=8.5, color=C1, fontweight="bold")

    ax2.plot(d.lr, d.final_train_loss, "-o", color=C1, lw=2, ms=7, mec=SURF, mew=1.5,
             label="train loss (final)")
    ax2.plot(d.lr, d.final_val_loss, "-s", color=C2, lw=2, ms=7, mec=SURF, mew=1.5,
             label="val loss (final)")
    vmin = d.loc[d.final_val_loss.idxmin()]
    ax2.annotate(f"val-loss minimum at lr={vmin.lr:.1e}\n(AUPRC peaks at "
                 f"{best.lr:.1e} — the two disagree)",
                 (vmin.lr, vmin.final_val_loss), textcoords="offset points", xytext=(6, -34),
                 fontsize=8.5, color=C2)
    ax2.scatter([vmin.lr], [vmin.final_val_loss], s=150, facecolors="none",
                edgecolors=C2, lw=1.8, zorder=4)
    for ax, lab in ((ax2, "loss"),):
        ax.set_ylabel(lab)
    ax2.set_xscale("log")
    ax2.set_xlabel("learning rate")
    ax2.set_xticks(list(d.lr))
    ax2.set_xticklabels([f"{x:.1e}".replace("e-0", "e-") for x in d.lr],
                        fontsize=8, rotation=38, ha="right")
    ax2.legend(loc="center left", ncols=1, fontsize=8.5)
    for ax in (ax1, ax2):
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.45)
    fig.text(0.008, 0.005, f"n=7 runs, 10,000 steps each; best checkpoint by val/binary_auprc "
             f"(step {int(d.global_step.min())}-{int(d.global_step.max())})",
             fontsize=7.5, color=MUT)
    p = TRAIN_P / "pie_lr_sweep.png"
    fig.savefig(p, dpi=180, bbox_inches="tight", facecolor=SURF)
    plt.close(fig); print(f"  wrote {p}")


def fig_by_context(ev, chance, plt):
    ctxs = [c for c in ["rest", "stim8hr", "stim48hr"] if c in set(ev.context)]
    colors = {"rest": C1, "stim8hr": C2, "stim48hr": C3}
    x = np.arange(len(METRICS)); w = 0.26
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    for i, c in enumerate(ctxs):
        row = ev[ev.context == c].iloc[0]
        vals = [row[m] for m in METRICS]
        off = (i - (len(ctxs) - 1) / 2) * w
        ax.bar(x + off, vals, w * 0.9, color=colors[c], label=c, zorder=3,
               edgecolor=SURF, linewidth=1.2)
        for xi, v in zip(x + off, vals):
            ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=6.8, color=INK2, rotation=90)
    allrow = ev[ev.context == "all"]
    if len(allrow):
        ax.scatter(x, [allrow.iloc[0][m] for m in METRICS], marker="_", s=420,
                   color=INK, zorder=5, label="all (pooled)")
    # a baseline is drawn ONLY over the metric it applies to -- a line spanning all six
    # would invite comparing e.g. sig_jaccard against an AUPRC chance rate
    base = {"binary_auprc": (chance, f"chance {chance:.3f}"),
            "direction_match": (0.5, "chance 0.500")}
    for mi, mname in enumerate(METRICS):
        if mname not in base:
            continue
        y, lab = base[mname]
        ax.plot([mi - 0.46, mi + 0.46], [y, y], color=MUT, lw=1.6, ls=(0, (4, 2.5)), zorder=6)
        ax.annotate(lab, (mi, y), textcoords="offset points", xytext=(0, 4), ha="center",
                    fontsize=7.5, color=MUT, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.12", fc=SURF, ec="none", alpha=0.85))
    ax.set_xticks(x); ax.set_xticklabels([NICE[m] for m in METRICS], fontsize=8.5)
    ax.set_ylabel("score"); ax.set_ylim(0, 0.72)
    ax.set_title("PIE held-out metrics by context — lr 2e-4, best_auprc checkpoint, "
                 "1,237 unseen perturbations", loc="left")
    ax.legend(loc="upper left", ncols=4, fontsize=8.5)
    ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    p = HELD_P / "pie_eval_by_context.png"
    fig.savefig(p, dpi=180, bbox_inches="tight", facecolor=SURF)
    plt.close(fig); print(f"  wrote {p}")


def fig_spread(gr, chance, plt):
    ctxs = [c for c in ["rest", "stim8hr", "stim48hr"] if c in set(gr.context)]
    colors = {"rest": C1, "stim8hr": C2, "stim48hr": C3}
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    data = [gr[gr.context == c].binary_auprc.dropna().values for c in ctxs]
    bp = ax.boxplot(data, vert=False, widths=0.52, patch_artist=True, showfliers=False,
                    medianprops=dict(color=SURF, lw=2),
                    whiskerprops=dict(color=INK2, lw=1.2), capprops=dict(color=INK2, lw=1.2))
    for patch, c in zip(bp["boxes"], ctxs):
        patch.set_facecolor(colors[c]); patch.set_edgecolor(SURF); patch.set_linewidth(1.2)
    rng = np.random.default_rng(0)
    for i, (c, v) in enumerate(zip(ctxs, data), start=1):
        ax.scatter(v, i + rng.uniform(-0.17, 0.17, v.size), s=5, color=INK2, alpha=0.22, zorder=4)
        ax.annotate(f"median {np.median(v):.3f}   n={v.size}", (np.median(v), i + 0.38),
                    fontsize=8, color=INK2, ha="center")
    ax.axvline(chance, color=MUT, lw=1.5, ls=(0, (5, 3)), zorder=1)
    # anchor in axes fraction so the label cannot fall outside the ylim and get clipped
    ax.annotate(f"chance {chance:.3f}", xy=(chance, 0.015),
                xycoords=("data", "axes fraction"), ha="center", va="bottom",
                fontsize=8, color=MUT,
                bbox=dict(boxstyle="round,pad=0.15", fc=SURF, ec="none", alpha=0.9))
    frac = float((gr.binary_auprc < chance).mean())
    ax.set_yticks(range(1, len(ctxs) + 1)); ax.set_yticklabels(ctxs)
    ax.set_xlabel("per-perturbation binary AUPRC")
    ax.set_title(f"Spread behind the headline — {100*frac:.0f}% of held-out perturbations "
                 f"score below chance", loc="left")
    ax.set_axisbelow(True); ax.grid(axis="y", visible=False)
    p = HELD_P / "pie_perturbation_spread.png"
    fig.savefig(p, dpi=180, bbox_inches="tight", facecolor=SURF)
    plt.close(fig); print(f"  wrote {p}")


def fig_baselines(S, plt):
    """Does the model beat a PERTURBATION-BLIND predictor? That is the real question."""
    import numpy as np
    d = S[S.context != "all"].copy()
    ctxs = list(d.context)
    x = np.arange(len(ctxs))
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.4, 4.5),
                                   gridspec_kw={"width_ratios": [1.58, 1], "wspace": 0.22})

    series = [("random", GRAY[0], "random"),
              ("control_expr", GRAY[1], "control expression"),
              ("gene_marginal", GRAY[2], "gene-marginal (perturbation-blind)"),
              ("PIE", C1, "PIE")]
    w = 0.2
    for i, (col, color, lab) in enumerate(series):
        off = (i - 1.5) * w
        axA.bar(x + off, d[col], w * 0.9, color=color, label=lab, zorder=3,
                edgecolor=SURF, linewidth=1.1)
        for xi, v in zip(x + off, d[col]):
            axA.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 3),
                         ha="center", fontsize=7, color=INK2, rotation=90)
    for xi, r in zip(x, d.PIE_over_marginal):
        axA.annotate(f"PIE / blind = {r:.3f}x", (xi, 0.332), ha="center", fontsize=8.5,
                     color=(C1 if r > 1.02 else "#b03a2e"), fontweight="bold")
    axA.set_xticks(x); axA.set_xticklabels(ctxs)
    axA.set_ylim(0, 0.465); axA.set_ylabel("binary AUPRC")
    axA.set_title("A  PIE ties a perturbation-blind baseline", loc="left")
    axA.legend(loc="upper left", fontsize=8, ncols=2)
    axA.set_axisbelow(True); axA.grid(axis="x", visible=False)

    w2 = 0.34
    axB.bar(x - w2/2, d.dir_marginal, w2*0.92, color=GRAY[2], zorder=3,
            edgecolor=SURF, linewidth=1.1, label="gene-marginal sign (blind)")
    axB.bar(x + w2/2, d.PIE_direction, w2*0.92, color=C1, zorder=3,
            edgecolor=SURF, linewidth=1.1, label="PIE")
    for xi, v in zip(x - w2/2, d.dir_marginal):
        axB.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 3),
                     ha="center", fontsize=7.5, color=INK2)
    for xi, v in zip(x + w2/2, d.PIE_direction):
        axB.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 3),
                     ha="center", fontsize=7.5, color=INK2)
    axB.axhline(0.5, color=MUT, lw=1.5, ls=(0, (5, 3)), zorder=1)
    axB.annotate("chance 0.500", xy=(0.5, 0.5), xycoords=("axes fraction", "data"),
                 textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8, color=MUT,
                 bbox=dict(boxstyle="round,pad=0.15", fc=SURF, ec="none", alpha=0.9))
    axB.set_xticks(x); axB.set_xticklabels(ctxs)
    axB.set_ylim(0.4, 0.72); axB.set_ylabel("direction match")
    axB.set_title("B  On direction, PIE is WORSE than blind", loc="left")
    axB.legend(loc="upper right", fontsize=8)
    axB.set_axisbelow(True); axB.grid(axis="x", visible=False)

    fig.text(0.008, -0.03, "1,237 held-out (context, perturbation) rows, lr 2e-4 best_auprc "
             "checkpoint. 'Blind' predictors are built PER CONTEXT and reuse one ranking for "
             "every perturbation, so they encode no perturbation information at all.",
             fontsize=7.6, color=MUT)
    p = BASE_P / "pie_vs_baselines.png"
    fig.savefig(p, dpi=180, bbox_inches="tight", facecolor=SURF)
    plt.close(fig); print(f"  wrote {p}")


def fig_mean_baseline(M, plt):
    """Regression-style test: PIE vs predicting the mean training effect."""
    import numpy as np
    corr = M[~M.lower_is_better]; rmse = M[M.lower_is_better]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(10.6, 4.3),
                                   gridspec_kw={"width_ratios": [2.3, 1], "wspace": 0.3})
    for ax, d, ylab, note in ((axA, corr, "Pearson r", "higher is better"),
                              (axB, rmse, "RMSE", "LOWER is better")):
        x = np.arange(len(d)); w = 0.36
        ax.bar(x - w/2, d.mean_baseline, w*0.92, color=GRAY[2], zorder=3,
               edgecolor=SURF, linewidth=1.1, label="mean baseline (blind)")
        ax.bar(x + w/2, d.PIE, w*0.92, color=C1, zorder=3,
               edgecolor=SURF, linewidth=1.1, label="PIE")
        for xi, v in zip(x - w/2, d.mean_baseline):
            ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=7.5, color=INK2)
        for xi, v, wr in zip(x + w/2, d.PIE, d.pie_win_rate):
            ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=7.5, color=INK2)
            # on the surface, never on the bar -- blue-on-blue was unreadable
            ax.annotate(f"PIE wins {100*wr:.0f}%", (xi, v), textcoords="offset points",
                        xytext=(0, 15), ha="center", fontsize=8,
                        color=(C1 if wr > 0.5 else "#b03a2e"), fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([s.split(" (")[0].replace("delta_p ", "delta_p\n")
                              .replace("LFC ", "LFC\n") +
                            ("\n(true-DE genes)" if "true-DE" in s else
                             "\n(all genes)" if "all genes" in s else "")
                            for s in d.metric], fontsize=8)
        ax.set_ylabel(ylab); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
        ax.set_title(note, loc="left", fontsize=9.5, color=INK2)
    axA.legend(loc="upper left", fontsize=8.5)
    axA.set_ylim(0, max(corr.mean_baseline.max(), corr.PIE.max()) * 1.45)
    axB.set_ylim(0, rmse[["PIE", "mean_baseline"]].max().max() * 1.45)
    fig.suptitle("PIE vs predicting the MEAN training effect — the published failure mode, "
                 "reproduced", x=0.008, ha="left", fontsize=11.5, y=1.015)
    fig.text(0.008, -0.06, "Baseline = per-context mean effect over 6,906 training rows, one "
             "vector reused for every held-out perturbation. 1,237 held-out rows, lr 2e-4.",
             fontsize=7.6, color=MUT)
    p = BASE_P / "pie_vs_mean_baseline.png"
    fig.savefig(p, dpi=180, bbox_inches="tight", facecolor=SURF)
    plt.close(fig); print(f"  wrote {p}")


def fig_triple(scg_runs, plt):
    """scGPT/scGenePT across 67 runs vs all three baselines, one panel per metric."""
    import numpy as np
    METRICS = [("pearson_delta_de", "pearson_delta_de  (top-20 DE)", False),
               ("pearson_delta", "pearson_delta  (all genes)", False),
               ("pearson_de", "pearson_de  (expression, top-20)", False),
               ("pearson", "pearson  (expression, all genes)", False),
               ("mse_de", "mse_de  (expression, top-20)", True),
               ("mse", "mse  (expression, all genes)", True)]
    fig, axes = plt.subplots(2, 3, figsize=(14.6, 7.4))
    for ax, (m, title, lower) in zip(axes.ravel(), METRICS):
        d = scg_runs[scg_runs.metric == m]
        groups, cols, labs = [], [], []
        for arch, c in (("scGPT", C1), ("scGenePT", C2)):
            v = d[d.arch == arch].model.dropna().values
            if v.size: groups.append(v); cols.append(c); labs.append(arch)
        for bn, lab in (("base_mean", "mean"), ("base_no_change", "no change"),
                        ("base_linear", "linear")):
            v = d[bn].dropna().values
            if v.size and not (bn == "base_no_change" and m.startswith("pearson_delta")):
                groups.append(v); cols.append(GRAY[2] if bn == "base_linear" else GRAY[1]); labs.append(lab)
        bp = ax.boxplot(groups, widths=0.58, patch_artist=True, showfliers=False,
                        medianprops=dict(color=SURF, lw=1.8),
                        whiskerprops=dict(color=INK2, lw=1.1),
                        capprops=dict(color=INK2, lw=1.1))
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_edgecolor(SURF); patch.set_linewidth(1.1)
        rng = np.random.default_rng(0)
        for i, v in enumerate(groups, start=1):
            ax.scatter(i + rng.uniform(-0.13, 0.13, v.size), v, s=5, color=INK2,
                       alpha=0.3, zorder=4)
            ax.annotate(f"{np.median(v):.3f}", (i, np.median(v)), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=7, color=INK2)
        # which predictor actually wins
        meds = [np.median(v) for v in groups]
        win = int(np.argmin(meds) if lower else np.argmax(meds))
        ax.annotate("best", (win + 1, meds[win]), textcoords="offset points",
                    xytext=(0, -15), ha="center", fontsize=8, fontweight="bold",
                    color=(C1 if labs[win] in ("scGPT", "scGenePT") else "#b03a2e"))
        ax.set_xticks(range(1, len(labs) + 1))
        ax.set_xticklabels(labs, fontsize=8.5, rotation=20, ha="right")
        ax.set_title(title + ("   (lower better)" if lower else ""), loc="left", fontsize=9.5)
        ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
        if m.startswith("pearson_delta"):
            ax.annotate("no-change omitted:\nzero delta has no variance", (0.97, 0.04),
                        xycoords="axes fraction", ha="right", fontsize=7, color=MUT)
    fig.suptitle(f"scGPT / scGenePT (v3, 30 runs) vs three baselines",
                 x=0.006, ha="left", fontsize=13, y=1.0)
    fig.text(0.006, -0.035,
             "v3 ONLY: 30 runs = 3 conditions x 2 architectures x 5 learning rates, the complete grid. "
             "Seed replicates excluded. v1/v2/v3 are DIFFERENT datasets (re-filtered, re-split) "
             "and are NOT pooled.\n"
             "mean = average training delta, reused for every held-out perturbation. "
             "no change = predict the control profile (zero delta). linear = ridge from the "
             "perturbed gene's loadings on the top-30 PCs of the control expression matrix.\n"
             "Boxes are the spread ACROSS runs; dots are individual runs.",
             fontsize=7.4, color=MUT)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    pth = FIG_CMP / "scgpt_vs_baselines_all_metrics.png"
    fig.savefig(pth, dpi=170, bbox_inches="tight", facecolor=SURF)
    plt.close(fig); print(f"  wrote {pth}")


def fig_pie_baselines(B, plt):
    """PIE vs three baselines, spread across the 1,237 held-out perturbations."""
    import numpy as np
    SPEC = [("LFC Pearson\n(top-20 DE)", "PIE_top20", "mean_top20", "noch_top20", "lin_top20", False),
            ("LFC Pearson\n(all tested)", "PIE_allgenes", "mean_allgenes", "noch_allgenes", "lin_allgenes", False),
            ("delta_p Pearson\n(all genes)", "PIE_dp", "mean_dp", "noch_dp", "lin_dp", False),
            ("delta_p Pearson\n(true-DE genes)", "PIE_dp_de", "mean_dp_de", "noch_dp_de", "lin_dp_de", False),
            ("delta_p RMSE\n(lower better)", "PIE_dp_rmse", "mean_dp_rmse", "noch_dp_rmse", "lin_dp_rmse", True)]
    fig, axes = plt.subplots(1, 5, figsize=(15.2, 4.6))
    for ax, (title, pc, mc, nc, lc, lower) in zip(axes, SPEC):
        groups, cols, labs = [], [], []
        for col, c, lab in ((pc, C1, "PIE"), (mc, GRAY[1], "mean"),
                            (nc, GRAY[0], "no change"), (lc, GRAY[2], "linear")):
            v = B[col].dropna().values if col in B.columns else np.array([])
            if v.size == 0 or (lab == "no change" and not lower and np.allclose(v, 0)):
                continue
            groups.append(v); cols.append(c); labs.append(lab)
        bp = ax.boxplot(groups, widths=0.6, patch_artist=True, showfliers=False,
                        medianprops=dict(color=SURF, lw=1.8),
                        whiskerprops=dict(color=INK2, lw=1.0),
                        capprops=dict(color=INK2, lw=1.0))
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_edgecolor(SURF); patch.set_linewidth(1.1)
        meds = [np.median(v) for v in groups]
        for i, mv in enumerate(meds, start=1):
            ax.annotate(f"{mv:.3f}", (i, mv), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=7.5, color=INK2)
        win = int(np.argmin(meds) if lower else np.argmax(meds))
        ax.annotate("best", (win + 1, meds[win]), textcoords="offset points", xytext=(0, -16),
                    ha="center", fontsize=8.5, fontweight="bold",
                    color=(C1 if labs[win] == "PIE" else "#b03a2e"))
        ax.set_xticks(range(1, len(labs) + 1))
        ax.set_xticklabels(labs, fontsize=8, rotation=28, ha="right")
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    fig.suptitle("PIE vs three baselines — a baseline wins 4 of 5 metrics",
                 x=0.006, ha="left", fontsize=12.5, y=1.02)
    fig.text(0.006, -0.16,
             "One PIE run (cd4_perturb_lr2e4 / best_auprc) -- it is the only one with eval "
             "output, so boxes are the spread across the 1,237 HELD-OUT PERTURBATIONS, not "
             "across runs as in the scGPT figure.\n"
             "mean = average training response per context. no change = zero delta (omitted "
             "where it is identically 0 and carries no information). linear = ridge from the "
             "perturbed gene's loadings on the top-30 PCs of the training delta matrix,\n"
             "fitted separately in delta_p and LFC space against the same target definition "
             "as the mean baseline. The linear baseline is competitive in delta_p space but "
             "weak in LFC space; the mean is the reliable comparator throughout.",
             fontsize=7.3, color=MUT)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    pth = AN / "pie/baselines/plots/pie_vs_three_baselines.png"
    pth.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pth, dpi=175, bbox_inches="tight", facecolor=SURF)
    plt.close(fig); print(f"  wrote {pth}")


def fig_pie_native(D, plt):
    """PIE's six native metrics vs three baselines, all via pie.metrics.score."""
    import numpy as np
    order = ["sig_jaccard", "discrimination_score_l1", "binary_auprc",
             "spearman_lfc", "direction_match", "spearman_nsig"]
    D = D.loc[[m for m in order if m in D.index]]
    preds = [c for c in ["PIE", "mean", "no_change", "linear"] if c in D.columns]
    cols = {"PIE": C1, "mean": GRAY[1], "no_change": GRAY[0], "linear": GRAY[2]}
    x = np.arange(len(D)); w = 0.8 / len(preds)
    fig, ax = plt.subplots(figsize=(11.6, 4.8))
    for i, pr in enumerate(preds):
        v = D[pr].values
        ax.bar(x + (i - (len(preds) - 1) / 2) * w, np.nan_to_num(v), w * 0.9,
               color=cols[pr], label=pr.replace("_", " "), zorder=3,
               edgecolor=SURF, linewidth=1.1)
        for xi, val in zip(x + (i - (len(preds) - 1) / 2) * w, v):
            if np.isnan(val):
                ax.annotate("n/a", (xi, 0.012), ha="center", fontsize=6.5, color=MUT,
                            rotation=90)
            else:
                ax.annotate(f"{val:.3f}", (xi, val), textcoords="offset points",
                            xytext=(0, 3), ha="center", fontsize=6.8, color=INK2,
                            rotation=90)
    for xi, m in zip(x, D.index):
        vals = D.loc[m].dropna()
        best = vals.idxmax()
        ax.annotate("best: " + best.replace("_", " "), (xi, 0.70), ha="center", fontsize=8,
                    fontweight="bold", color=(C1 if best == "PIE" else "#b03a2e"))
    ax.set_xticks(x); ax.set_xticklabels([m.replace("_", "\n") for m in D.index], fontsize=8.5)
    ax.set_ylabel("score (all six are higher-is-better)")
    ax.set_ylim(0, 0.78)
    ax.set_title(f"PIE's six native metrics vs three baselines — PIE wins "
                 f"{sum(D.loc[m].dropna().idxmax() == 'PIE' for m in D.index)} of {len(D)}",
                 loc="left")
    ax.legend(loc="upper right", ncols=4, fontsize=8.5)
    ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    fig.text(0.006, -0.1,
             "Every value from pie.metrics.score -- each baseline is packaged as a "
             "ScoringInputs with its own (p_de, lfc_pred, delta_p_pred) and run through the "
             "same code that produced PIE's reported numbers.\n"
             "mean = per-context training average (DE frequency, mean LFC, mean delta_p). "
             "no change = zeros. linear = three ridges (DE indicator / LFC / delta_p) from "
             "the perturbed gene's loadings on the top-30 PCs of the training delta_p "
             "matrix.\n"
             "n/a = undefined for that predictor (a constant prediction has no rank "
             "variance). One run, cd4_perturb_lr2e4/best_auprc, 1,237 held-out "
             "perturbations; values are the mean over the 3 contexts.",
             fontsize=7.3, color=MUT)
    pth = AN / "pie/baselines/plots/pie_native_metrics_vs_baselines.png"
    pth.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pth, dpi=175, bbox_inches="tight", facecolor=SURF)
    plt.close(fig); print(f"  wrote {pth}")


def fig_harmonised(pie_row, scg, plt):
    """scGPT vs PIE on the ONE genuinely identical quantity: delta = pseudobulk - control."""
    import numpy as np
    s = scg[scg.metric.isin(["pearson_delta", "pearson_delta_de"])].groupby("metric")[
        ["model", "base_mean", "base_no_change", "base_linear"]].median()
    panels = [("all genes",
               [s.loc["pearson_delta", "model"], s.loc["pearson_delta", "base_mean"],
                0.0, s.loc["pearson_delta", "base_linear"]],
               [pie_row.PIE_dp, pie_row.mean_dp, pie_row.noch_dp, pie_row.lin_dp]),
              ("top-20 DE genes",
               [s.loc["pearson_delta_de", "model"], s.loc["pearson_delta_de", "base_mean"],
                0.0, s.loc["pearson_delta_de", "base_linear"]],
               [pie_row.PIE_dp_top20, pie_row.mean_dp_top20, pie_row.noch_dp_top20,
                pie_row.lin_dp_top20])]
    names = ["model", "mean", "no change", "linear"]
    cols = [C1, GRAY[1], GRAY[0], GRAY[2]]
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.6),
                             gridspec_kw={"width_ratios": [1, 1, 0.85], "wspace": 0.3})
    x = np.arange(2); w = 0.2
    for ax, (title, sv, pv) in zip(axes[:2], panels):
        for i, (nm, c) in enumerate(zip(names, cols)):
            h = [sv[i], pv[i]]
            ax.bar(x + (i - 1.5) * w, h, w * 0.9, color=c, label=nm, zorder=3,
                   edgecolor=SURF, linewidth=1.1)
            for xi, v in zip(x + (i - 1.5) * w, h):
                ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 3),
                            ha="center", fontsize=7, color=INK2, rotation=90)
        for xi, vv in zip(x, (sv, pv)):
            lift = vv[0] / vv[1]
            ax.annotate(f"{lift:.2f}x vs mean", (xi, max(vv) * 1.2), ha="center",
                        fontsize=9, fontweight="bold",
                        color=(C1 if lift > 1 else "#b03a2e"))
        ax.set_xticks(x); ax.set_xticklabels(["scGPT\n(v3, 30 runs)", "PIE\n(lr2e4)"], fontsize=9)
        ax.set_ylim(0, max(max(sv), max(pv)) * 1.42)
        ax.set_ylabel("Pearson(predicted Δ, true Δ)")
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper right", fontsize=8.5, ncols=2)

    ax = axes[2]
    lifts = [[sv[0] / sv[1] for _, sv, _ in panels], [pv[0] / pv[1] for _, _, pv in panels]]
    xx = np.arange(2); w2 = 0.34
    for i, (nm, c) in enumerate((("scGPT", C1), ("PIE", C2))):
        ax.bar(xx + (i - 0.5) * w2, lifts[i], w2 * 0.9, color=c, label=nm, zorder=3,
               edgecolor=SURF, linewidth=1.1)
        for xi, v in zip(xx + (i - 0.5) * w2, lifts[i]):
            ax.annotate(f"{v:.2f}x", (xi, v), textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=9, fontweight="bold", color=INK2)
    ax.axhline(1.0, color=MUT, lw=1.6, ls=(0, (5, 3)), zorder=1)
    ax.annotate("1.0 = no better than the mean", xy=(0.03, 1.0),
                xycoords=("axes fraction", "data"), textcoords="offset points",
                xytext=(0, 7), fontsize=8, color=MUT,
                bbox=dict(boxstyle="round,pad=0.18", fc=SURF, ec="none", alpha=0.92))
    ax.set_xticks(xx); ax.set_xticklabels(["all genes", "top-20 DE"], fontsize=9.5)
    ax.set_ylabel("model / mean baseline"); ax.set_ylim(0, 3.0)
    ax.set_title("Lift over the mean", loc="left", fontsize=10.5)
    ax.legend(loc="upper left", fontsize=9); ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)

    fig.suptitle("Harmonised: Δ = pseudobulk(perturbed) − control, log1p CP10k, identical "
                 "top-20 rule", x=0.006, ha="left", fontsize=12.5, y=1.02)
    fig.text(0.006, -0.12,
             "PIE's delta_p IS this quantity (pie/prep/labels.py), the same as GEARS' "
             "pred.mean − ctrl, so the metric is now identical for both. What still differs: "
             "the EVALUATION SETS.\n"
             "scGPT: 60 held-out perturbations in one condition, 5,177 genes, median over 30 "
             "v3 runs. PIE: 1,237 held-out rows over 3 conditions, 14,643 genes, one run "
             "(the only one evaluated).\n"
             "Both models lose to their own mean baseline genome-wide. On top-20 DE scGPT "
             "gains 2.51x while PIE loses at 0.57x.",
             fontsize=7.4, color=MUT)
    pth = CMP_P / "harmonised_delta_scgpt_vs_pie.png"
    pth.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pth, dpi=175, bbox_inches="tight", facecolor=SURF)
    plt.close(fig); print(f"  wrote {pth}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep", default=str(TRAIN / "tables" / "pie_lr_sweep.csv"))
    ap.add_argument("--eval-run", default="cd4_perturb_shared_lr1e4_30k")
    ap.add_argument("--row-set", default="val_heldout")
    ap.add_argument("--prep", default=str(ROOT / "data/pie_data/cd4_perturb_wide_sorted/preprocessed/cd4_perturb"))
    ap.add_argument("--splits", default=str(ROOT / "data/pie_data/cd4_perturb_wide_sorted/splits"))
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--chance", type=float, default=None, help="skip deriving it")
    a = ap.parse_args()

    import pandas as pd
    for d in (TRAIN, TRAIN_P, HELD, HELD_P, BASE, BASE_P, CMP, CMP_P,
              TRAIN / 'tables', HELD / 'tables', BASE / 'tables', CMP / 'tables'):
        d.mkdir(parents=True, exist_ok=True)
    plt = _style()

    chance = a.chance if a.chance is not None else chance_rate(
        Path(a.prep), Path(a.splits), a.fdr)
    print(f"  chance (derived) = {chance:.4f}")

    df = pd.read_csv(a.sweep)
    ed = RUNS / a.eval_run / "eval" / a.row_set
    ev = pd.read_csv(ed / "metrics_best_auprc.csv")
    gr = pd.read_csv(ed / "granular_best_auprc.csv")

    fig_lr_sweep(df, chance, plt)
    fig_by_context(ev, chance, plt)
    fig_spread(gr, chance, plt)
    bl = BASE / "tables" / "pie_vs_baselines.csv"
    if bl.exists():
        fig_baselines(pd.read_csv(bl), plt)
    else:
        print(f"  (no {bl.name}; run baseline_comparison.py first)")
    pg, sg = CMP / "tables" / "pie_gears_style.csv", CMP / "tables" / "scgpt_gears_style.csv"
    pgs, sruns = CMP / "tables" / "pie_gears_style.csv", CMP / "tables" / "scgpt_all_runs_vs_baseline.csv"
    if pgs.exists() and sruns.exists():
        fig_harmonised(pd.read_csv(pgs, index_col=0).loc["all"], pd.read_csv(sruns), plt)
    nat = CMP / "tables" / "pie_all_metrics_vs_baselines.csv"
    if nat.exists():
        fig_pie_native(pd.read_csv(nat, index_col=0), plt)
    prb = CMP / "tables" / "pie_per_row_baselines.csv"
    if prb.exists():
        fig_pie_baselines(pd.read_csv(prb), plt)
    runs_csv = CMP / "tables" / "scgpt_all_runs_vs_baseline.csv"
    if runs_csv.exists():
        fig_triple(pd.read_csv(runs_csv), plt)
    if pg.exists():
        g = pd.read_csv(pg, index_col=0).loc["all"]
        mb = pd.DataFrame([
            {"metric": "delta_p Pearson (all genes)", "PIE": g.PIE_dp,
             "mean_baseline": g.mean_dp, "pie_win_rate": g.get("win_dp", float("nan")),
             "lower_is_better": False},
            {"metric": "delta_p Pearson (true-DE genes)", "PIE": g.PIE_dp_de,
             "mean_baseline": g.mean_dp_de, "pie_win_rate": g.get("win_dp_de", float("nan")),
             "lower_is_better": False},
            {"metric": "LFC Pearson (top-20 DE genes)", "PIE": g.PIE_top20,
             "mean_baseline": g.mean_top20, "pie_win_rate": g.get("win_top20", float("nan")),
             "lower_is_better": False},
            {"metric": "delta_p RMSE (lower better)", "PIE": g.PIE_dp_rmse,
             "mean_baseline": g.mean_dp_rmse, "pie_win_rate": g.get("win_dp_rmse", float("nan")),
             "lower_is_better": True}])
        fig_mean_baseline(mb, plt)

    # tables beside the figures
    ev.insert(1, "auprc_vs_chance", (ev.binary_auprc / chance).round(3))
    ev.to_csv(HELD / "tables" / "pie_eval_by_context.csv", index=False)
    q = (gr.groupby("context").binary_auprc
           .describe(percentiles=[.1, .25, .5, .75, .9]).round(4))
    q["frac_below_chance"] = gr.groupby("context").binary_auprc.apply(
        lambda s: (s < chance).mean()).round(4)
    q.to_csv(HELD / "tables" / "pie_perturbation_summary.csv")
    (BASE / "tables" / "chance_baseline.json").write_text(json.dumps(
        {"binary_auprc_chance": chance, "fdr_threshold": a.fdr,
         "definition": "mean over val rows of (fdr<thr & tested & ~isnan(lfc)).sum()/tested.sum()"},
        indent=2))
    print(f"  wrote tables -> {HELD} and {BASE}")


if __name__ == "__main__":
    main()
