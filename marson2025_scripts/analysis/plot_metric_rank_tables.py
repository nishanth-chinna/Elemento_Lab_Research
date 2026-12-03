#!/usr/bin/env python3
"""
Render one ranked table per metric as a PNG, CD4 and CD8 side by side.

The CSV version of this is unreadable at 60 rows x 17 columns. Here each metric gets
its own figure with every run ordered best-to-worst under that metric alone, so the
disagreement between metrics is visible by flipping between pages rather than by
scanning across columns.

Row shading is a single-hue sequential tint keyed to rank (darker = better), light
enough that the text stays legible; rank is also printed, so colour is never the only
encoding. A final summary page ranks by mean rank across all 8 metrics and shows the
spread between each run's best and worst rank.

    python plot_metric_rank_tables.py        ->  figures/rankings/*.png
"""
import ast
import os
import sys, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT  = ROOT / "figures" / "rankings"; OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, MUT, SURF, LINE = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#e6e5e1"
TINT = np.array([42, 120, 214]) / 255.0          # sequential hue: palette slot 1
LR = ["1e-6", "5e-6", "1e-5", "5e-5", "1e-4"]

DIRECTION = {"pearson": +1, "pearson_de": +1, "pearson_delta": +1, "pearson_delta_de": +1,
             "pearson_delta_top20_de_non_dropout": +1, "pearson_top20_de_non_dropout": +1,
             "mse": -1, "mse_de": -1}
LABEL = {"pearson": "Pearson", "pearson_de": "Pearson_DE", "pearson_delta": "delta Pearson",
         "pearson_delta_de": "delta Pearson_DE",
         "pearson_delta_top20_de_non_dropout": "delta Pearson top-20 DE",
         "pearson_top20_de_non_dropout": "Pearson top-20 DE",
         "mse": "MSE", "mse_de": "MSE_DE"}
SLUG = {k: re.sub(r"[^a-z0-9]+", "_", v.lower()).strip("_") for k, v in LABEL.items()}
METRICS = list(DIRECTION)

DATASETS = [("CD4  marson2025", "59 test perturbations",
             HERE / "initial_vs_final_metrics.csv"),
            ("CD8  GSE119450", "5 test perturbations",
             ROOT / "scripts/GSE119450_scripts/analysis/cd8_finetune_metrics.csv")]


def load(path):
    d = pd.read_csv(path, dtype={"lr": str})     # never let pandas turn 1e-4 into 0.0001
    assert set(d.lr) <= set(LR), f"unexpected lr values in {path}: {sorted(set(d.lr)-set(LR))}"
    return d


def draw(ax, rows, header, title, sub, widths, shade):
    """rows: list of tuples already formatted as strings. shade: 0=best .. 1=worst."""
    n = len(rows)
    ax.set_xlim(0, 1); ax.set_ylim(0, n + 2.2); ax.axis("off")
    ax.text(0, n + 1.55, title, fontsize=12.5, color=INK, fontweight="bold", va="bottom")
    ax.text(0, n + 0.95, sub, fontsize=9, color=MUT, va="bottom")
    xs = np.concatenate([[0], np.cumsum(widths)])
    for j, h in enumerate(header):
        ax.text(xs[j] + (0.012 if j < 2 else widths[j] - 0.012), n + 0.35, h,
                fontsize=8.5, color=INK2, fontweight="bold",
                ha="left" if j < 2 else "right", va="bottom")
    ax.plot([0, 1], [n + 0.22, n + 0.22], color=INK2, lw=1.0)
    for i, row in enumerate(rows):
        y = n - i - 0.5
        a = 0.06 + 0.30 * (1 - shade[i])          # darker tint = better rank
        ax.add_patch(plt.Rectangle((0, y - 0.42), 1, 0.84,
                                   facecolor=np.append(TINT, a), edgecolor="none", zorder=0))
        for j, cell in enumerate(row):
            ax.text(xs[j] + (0.012 if j < 2 else widths[j] - 0.012), y, cell,
                    fontsize=8.2, color=INK if j < 2 else INK2,
                    ha="left" if j < 2 else "right", va="center", zorder=2,
                    family="monospace" if j != 1 else None)
        ax.plot([0, 1], [y - 0.42, y - 0.42], color=LINE, lw=0.5, zorder=1)


# (label, subdir, filename-prefix, axis, evaluate_runs.py, results glob)
PRED = [
    ("CD4  marson2025", "CD4_LUAD/signature_pert_results", "LUAD_signature_scores",
     "mem_eff_minus_exhaust", HERE / "evaluate_runs.py",
     "results/marson2025_*perturbation_results*",
     ("marson2025_", "_perturbation_results", "perturbation_results_")),
    ("CD8  GSE119450", "CD8_LUAD/signature_pert_results", "LUAD_signature_scores",
     "cyto_minus_exhaust",
     ROOT / "scripts/GSE119450_scripts/analysis/evaluate_runs.py",
     "results/GSE119450_*perturbation_results*",
     ("GSE119450_", "_perturbation_results", "perturbation_results_")),
]
WEIGHT = {"high": 2.0, "med": 1.0, "low": 0.5}

# Set WEIGHTS_V2=1 to score with the proposed restratification in
# EXPECTED_DIRECTION_v2_proposed.py (|3| in-vivo evidence / |2| strong in-vitro /
# |1| suggestive / |0.5| contested) instead of the frozen high/med/low grading.
# Output goes to *_v2.png so the frozen figures are never overwritten.
USE_V2 = os.environ.get("WEIGHTS_V2", "") not in ("", "0", "false")
V2_SUFFIX = "_v2" if USE_V2 else ""
if USE_V2:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from EXPECTED_DIRECTION_v2_proposed import weights as _v2_weights
    V2 = _v2_weights()


def _rho_table(evalscript, glob_pat, subdir, prefix, axis, cellset, chops):
    """Spearman of the predicted net z-score vs EXPECTED_DIRECTION, one row per run."""
    import glob as _glob
    from scipy.stats import mannwhitneyu, spearmanr
    src = open(evalscript, encoding="utf-8").read()
    ed = next(ast.literal_eval(n.value) for n in ast.parse(src).body
              if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "id", None) == "EXPECTED_DIRECTION")
    grade = {g: WEIGHT.get(v[2], 1.0) * (1.0 if v[0] == "FAV" else -1.0)
             for g, v in ed.items() if v[0] in ("FAV", "UNF")}
    if USE_V2:
        # v2 covers CD4; genes it does not list (CD8-specific entries) keep the frozen
        # weight so the gene set does not silently shrink
        grade = {g: V2.get(g, w) for g, w in grade.items()}
    rows = []
    for d in sorted(_glob.glob(str(ROOT / glob_pat))):
        run = Path(d).name
        for c in chops: run = run.replace(c, "")
        f = Path(d) / subdir / f"{prefix}_{cellset}_zscore_candidate.csv"
        if not f.exists(): continue
        df = pd.read_csv(f)
        df["gene"] = df["perturbation"].str.replace(r"\+ctrl", "", regex=True)
        df["g"] = df["gene"].map(grade)
        sub = df.dropna(subset=["g", f"{axis}_zscore"])
        r = spearmanr(sub["g"], sub[f"{axis}_zscore"])
        # AUC = P(a favourable gene ranks above an unfavourable one). Reported next to rho
        # because it uses ONLY the sign of the label, so it cannot be moved by how the
        # confidence weights are graded -- and 46 of the 58 CD4 genes sit at +/-2.0, so the
        # weighting carries little information anyway. Chance is 0.5; the null SE is
        # sqrt((n1+n2+1)/(12*n1*n2)), ~0.077 at 32 FAV vs 26 UNF.
        fav = sub.loc[sub["g"] > 0, f"{axis}_zscore"]
        unf = sub.loc[sub["g"] < 0, f"{axis}_zscore"]
        if len(fav) and len(unf):
            a = float(mannwhitneyu(fav, unf, alternative="two-sided").statistic
                      / (len(fav) * len(unf)))
            se = float(np.sqrt((len(fav) + len(unf) + 1) / (12.0 * len(fav) * len(unf))))
        else:
            a = se = float("nan")
        hi = sub[sub["g"].abs() == 2.0]
        hf, hu = hi.loc[hi["g"] > 0, f"{axis}_zscore"], hi.loc[hi["g"] < 0, f"{axis}_zscore"]
        a_hi = (float(mannwhitneyu(hf, hu, alternative="two-sided").statistic / (len(hf) * len(hu)))
                if len(hf) and len(hu) else float("nan"))
        rows.append({"run": run, "n": len(sub), "rho": r.correlation, "p": r.pvalue,
                     "auc": a, "auc_hi": a_hi, "auc_se": se})
    if not rows:          # this cell group does not exist in this screen
        return pd.DataFrame(columns=["run", "n", "rho", "p", "auc", "auc_hi", "auc_se"])
    return pd.DataFrame(rows).sort_values("rho", ascending=False).reset_index(drop=True)


def prediction_table(cellset, note):
    """
    Rank runs by the PREDICTION result on ONE cell population. `all` pools every LUAD
    cell; `exhausted` restricts to the exhausted cluster, which is the population the
    therapeutic question is about. The z-score is computed within each group, so the
    two are independent rankings rather than a subset of one another.
    """
    # a cell group may exist in only one screen (CD8 has no pre_exhausted cluster),
    # so score first and lay out only the panels that have data
    have = []
    for spec in PRED:
        name, subdir, prefix, axis, es, gp, chops = spec
        t = _rho_table(es, gp, subdir, prefix, axis, cellset, chops)
        if not t.empty:
            have.append((spec, t))
    if not have:
        print(f"  skipped '{cellset}': present in neither screen")
        return
    fig, axes = plt.subplots(1, len(have), figsize=(7.25 * len(have), 11.0),
                             squeeze=False)
    axes = axes.ravel()
    fig.patch.set_facecolor(SURF)
    for ax, ((name, subdir, prefix, axis, es, gp, chops), t) in zip(axes, have):
        # Ranked and starred on rho, which is the primary metric. AUC rides along as
        # extra columns: it uses only the SIGN of each label, so it is unaffected by how
        # the confidence weights are graded, which makes it the check on rho rather than a
        # replacement for it.
        se = float(t["auc_se"].iloc[0])
        rows = [(f"{i+1:>2d}", r["run"], f"{r['rho']:+.3f}", f"{r['p']:.3f}",
                 f"{r['auc']:.3f}", f"{r['auc_hi']:.3f}",
                 "*" if r["p"] < 0.05 else "") for i, r in t.iterrows()]
        shade = np.clip(0.5 - t["rho"].values / (2 * max(abs(t["rho"]).max(), 1e-9)), 0, 1)
        draw(ax, rows, ("#", "run", "rho", "p", "AUC", "AUC|w|=2", ""), name,
             f"{axis} · {int(t.n.iloc[0])} candidate genes   ·   {len(t)} runs scored",
             [0.06, 0.38, 0.13, 0.14, 0.13, 0.11, 0.05], shade)
        ax.text(0, -0.9, f"mean rho {t['rho'].mean():+.3f}   ·   positive "
                         f"{int((t['rho']>0).sum())}/{len(t)}   ·   p<0.05 "
                         f"{int((t['p']<0.05).sum())}/{len(t)}   ·   mean AUC "
                         f"{t['auc'].mean():.3f}   ·   AUC>0.5 "
                         f"{int((t['auc']>0.5).sum())}/{len(t)}",
                fontsize=9, color=MUT, va="top")
    # a one-panel figure is half the width, so the title has to shrink with it
    fs = 15 if len(have) > 1 else 12.5
    fig.suptitle(f"Runs ranked by PREDICTION performance — {note}",
                 fontsize=fs, color=INK, y=0.992)
    sub2 = ("Ranked by rho, the confidence-weighted Spearman vs EXPECTED_DIRECTION "
            f"({'PROPOSED v2 weights: |3|/|2|/|1|/|0.5|' if USE_V2 else 'frozen weights'}); "
            "* marks p<0.05.  AUC = P(favourable gene ranked above "
            f"unfavourable), chance 0.5, null SE {se:.3f}; AUC|w|=2 restricts to "
            "high-confidence genes.")
    if len(have) < len(PRED):
        sub2 += f"\n{', '.join(n for (n, *_), _ in have)} only — the other screen has no "\
                f"'{cellset}' cluster."
    fig.text(0.5, 0.945, sub2, ha="center", fontsize=9, color=MUT, va="top")
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(OUT / f"rank_01_prediction_{cellset}{V2_SUFFIX}.png", dpi=170, facecolor=SURF)
    plt.close(fig)


def main():
    data = [(n, nt, load(p)) for n, nt, p in DATASETS]
    # ---------- one page per metric ----------
    for m in METRICS:
        col = f"final_{m}"
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 10.2))
        fig.patch.set_facecolor(SURF)
        for ax, (name, ntest, d) in zip(axes, data):
            s = d.sort_values(col, ascending=DIRECTION[m] < 0).reset_index(drop=True)
            rows = [(f"{i+1:>2d}", r["run"], f"{r[col]:.4g}") for i, r in s.iterrows()]
            shade = np.linspace(0, 1, len(rows))
            arrow = "higher is better" if DIRECTION[m] > 0 else "lower is better"
            draw(ax, rows, ("#", "run", "value"),
                 f"{name}", f"{ntest}   ·   {arrow}", [0.10, 0.58, 0.32], shade)
        fig.suptitle(f"Runs ranked by {LABEL[m]}", fontsize=15, color=INK, y=0.992)
        fig.text(0.5, 0.945, "all 30 runs per screen, best at the top; shading tracks rank",
                 ha="center", fontsize=9.5, color=MUT)
        fig.tight_layout(rect=[0, 0, 1, 0.935])
        fig.savefig(OUT / f"rank_{SLUG[m]}.png", dpi=170, facecolor=SURF)
        plt.close(fig)
    # ---------- summary page: mean rank across all 8 ----------
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 10.2))
    fig.patch.set_facecolor(SURF)
    for ax, (name, ntest, d) in zip(axes, data):
        g = d[["run"]].copy()
        for m in METRICS:
            g[m] = d[f"final_{m}"].rank(ascending=DIRECTION[m] < 0, method="min").astype(int)
        g["mean"] = g[METRICS].mean(axis=1)
        g["spread"] = g[METRICS].max(axis=1) - g[METRICS].min(axis=1)
        g = g.sort_values("mean").reset_index(drop=True)
        rows = [(f"{i+1:>2d}", r["run"], f"{r['mean']:.2f}",
                 f"{int(r[METRICS].min())}-{int(r[METRICS].max())}", f"{int(r['spread']):>2d}")
                for i, r in g.iterrows()]
        draw(ax, rows, ("#", "run", "mean rank", "best-worst", "spread"),
             name, f"{ntest}   ·   mean rank over all 8 metrics",
             [0.08, 0.42, 0.18, 0.18, 0.14], np.linspace(0, 1, len(rows)))
    fig.suptitle("Overall: mean rank across all 8 metrics", fontsize=15, color=INK, y=0.992)
    fig.text(0.5, 0.945, "`spread` is the gap between a run's best and worst rank — "
                         "large values mean the metrics disagree about that run",
             ha="center", fontsize=9.5, color=MUT)
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(OUT / "rank_00_overall_mean_rank.png", dpi=170, facecolor=SURF)
    plt.close(fig)
    prediction_table("all", "ALL LUAD cells")
    prediction_table("exhausted", "EXHAUSTED cells only")
    prediction_table("pre_exhausted", "PRE-EXHAUSTED cells only")
    print(f"wrote {len(list(OUT.glob('*.png')))} tables -> {OUT}")
    for f in sorted(OUT.glob("*.png")): print("   ", f.name)


if __name__ == "__main__":
    main()
