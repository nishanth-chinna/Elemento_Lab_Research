"""
Is the predicted candidate ranking biologically relevant?

Direction accuracy scored as "percentile < 50" collapses each gene to one bit and
discards how far up or down the ranking it landed. This tests the same question with
the full ranking, three ways:

  Spearman  predicted net score vs expected direction. Graded uses the confidence
            field (high 2 / med 1 / low 0.5, signed by FAV/UNF); signed uses +/-1.
  AUC       Mann-Whitney U over (FAV vs UNF) / (n_fav * n_unf). 0.5 = no discrimination.
            An effect size, so a null reads as "0.51 +/- 0.11" rather than "not significant".
  accuracy  the original binary test, kept for continuity.

Stratification matters here. EXPECTED_DIRECTION carries a confidence for every gene, and
the low-confidence calls (TOX2, ARID1A, CD5) are literature judgement rather than settled
biology -- including them adds label noise to the very thing being measured. --confidence
high restricts to the calls that would survive a referee. --by-class asks whether the model
discriminates within one mechanism even if it cannot across the whole panel, which is a
plausible way for real signal to hide inside a global null.

AMB genes are excluded throughout: they have no defensible direction on this axis, so
scoring them would be scoring noise.

Usage:
    python candidate_ranking_stats.py
    python candidate_ranking_stats.py --confidence high
    python candidate_ranking_stats.py --by-class
"""
import argparse
import ast
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, ttest_1samp, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/athena/cayuga_0014/scratch/nic4030"
WEIGHT = {"high": 2.0, "med": 1.0, "low": 0.5, "": 0.0}


def expected_table(script="evaluate_runs.py"):
    """EXPECTED_DIRECTION, parsed from `script` so there is only one copy of the table.

    Default is evaluate_runs.py (the frozen FAV/UNF table). Pass EXPECTED_DIRECTION_v3.py
    for the favourable-only cited table. v3 entries are 4-tuples (direction, class,
    confidence, citation); everything here indexes v[0]/v[1]/v[2] so the extra field is
    inert. NOTE the rho-based scripts (candidate_spearman_by_run.py, run_summary_table.py,
    plot_metric_rank_tables.py) CANNOT use an all-FAV table: Spearman against a constant
    direction vector is undefined and returns nan for every run. Sign test and AUC, which
    is what this script computes, are the valid readouts for v3.
    """
    path = script if os.path.isabs(script) else os.path.join(HERE, script)
    src = open(path, encoding="utf-8").read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "EXPECTED_DIRECTION":
            return ast.literal_eval(node.value)
    raise SystemExit(f"EXPECTED_DIRECTION not found in {path}")



# Axes whose RAW score is lower-is-better: a favourable regulator LOWERS exhaustion, so the
# score is negated before ranking. Composite axes (mem_eff - exhaust, cyto - exhaust) are
# already oriented higher-is-better and must NOT be flipped.
FLIP_AXES = {"exhaust", "treg"}


def resolve_axes(pattern, subdir=None, fname=None):
    """Both rankings are produced by DEFAULT: the screen's composite axis and the bare
    exhaustion axis. They are not interchangeable -- across 49 CD4 configs they correlate at
    only rho=+0.209 (p=0.15), 17 runs disagree in SIGN, and they nominate different winning
    configurations. Reporting only one hides that disagreement, so both are always emitted.

    The composite differs per screen (mem_eff_minus_exhaust for CD4, cyto_minus_exhaust for
    CD8), so it is detected from the columns actually present rather than assumed.
    """
    for d in sorted(glob.glob(os.path.join(ROOT, "results", pattern))):
        f = os.path.join(d, subdir or "CD4_LUAD/signature_pert_results",
                         fname or "LUAD_signature_scores_all_zscore_candidate.csv")
        if not os.path.exists(f):
            continue
        cols = set(pd.read_csv(f, nrows=0).columns)
        comp = next((c for c in ("mem_eff_minus_exhaust", "cyto_minus_exhaust")
                     if f"{c}_zscore" in cols), None)
        axes = ([comp] if comp else []) + (["exhaust"] if "exhaust_zscore" in cols else [])
        if not axes:
            raise SystemExit(f"no usable signature axis in {f}; columns: {sorted(cols)}")
        return axes
    raise SystemExit(f"no scoring tables found for pattern {pattern!r}")


def load_runs(axis, pattern, subdir=None, fname=None, flip=False, strip="marson2025_"):
    """Per-run candidate scores on one signature axis, oriented so HIGHER IS BETTER.

    `flip` is not optional bookkeeping. The composite axes (mem_eff - exhaust,
    cyto - exhaust) are already oriented so that a favourable regulator scores high. The
    bare exhaustion axis is the opposite: a favourable regulator LOWERS exhaustion, so its
    raw score must be negated before ranking, or the whole table comes out upside down and
    the worst candidates are reported as the best.
    """
    out = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "results", pattern))):
        f = os.path.join(d, subdir or "CD4_LUAD/signature_pert_results",
                         fname or "LUAD_signature_scores_all_zscore_candidate.csv")
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f)
        col = [c for c in df.columns if c.startswith(axis) and "zscore" in c]
        if not col:
            continue
        df["gene"] = df["perturbation"].str.replace(r"\+ctrl", "", regex=True)
        name = os.path.basename(d).replace(strip, "").replace("perturbation_results_", "")
        sub = df[["gene", col[0]]].rename(columns={col[0]: "score"}).copy()
        if flip:
            sub["score"] = -sub["score"]
        out[name] = sub
    return out


def stats_for(df, exp, keep_conf, keep_class=None):
    """Spearman / AUC / accuracy for one run over the selected gene subset."""
    sel = {g: v for g, v in exp.items()
           if v[0] in ("FAV", "UNF")
           and (keep_conf is None or v[2] in keep_conf)
           and (keep_class is None or v[1] == keep_class)}
    sub = df[df.gene.isin(sel)].copy()
    if len(sub) < 8:
        return None
    sub["graded"] = [WEIGHT.get(sel[g][2], 1.0) * (1 if sel[g][0] == "FAV" else -1) for g in sub.gene]
    sub["signed"] = [1 if sel[g][0] == "FAV" else -1 for g in sub.gene]
    fav = sub.loc[sub.signed == 1, "score"].values
    unf = sub.loc[sub.signed == -1, "score"].values
    if len(fav) < 4 or len(unf) < 4:
        return None
    rg, pg = spearmanr(sub["graded"], sub["score"])
    rs, _ = spearmanr(sub["signed"], sub["score"])
    U, pu = mannwhitneyu(fav, unf, alternative="greater")
    auc = U / (len(fav) * len(unf))
    pct = sub["score"].rank(ascending=False, pct=True) * 100
    ok = int(((sub.signed == 1) & (pct < 50)).sum() + ((sub.signed == -1) & (pct > 50)).sum())
    return dict(n=len(sub), n_fav=len(fav), n_unf=len(unf), rho_graded=rg, p_rho=pg,
                rho_signed=rs, auc=auc, p_auc=pu, acc=100 * ok / len(sub),
                p_acc=binomtest(ok, len(sub), 0.5).pvalue)


def report(runs, exp, keep_conf, label, keep_class=None):
    rows = []
    for name, df in runs.items():
        s = stats_for(df, exp, keep_conf, keep_class)
        if s:
            rows.append({"run": name, **s})
    if not rows:
        print(f"  {label}: too few genes to score")
        return None
    R = pd.DataFrame(rows).sort_values("rho_graded", ascending=False)
    n = R.iloc[0]
    print(f"\n  === {label} ===  {int(n.n)} genes ({int(n.n_fav)} FAV / {int(n.n_unf)} UNF), "
          f"{len(R)} runs")
    print(f"  {'run':28s} {'rho':>8s} {'p':>7s} {'AUC':>7s} {'p':>7s} {'acc%':>7s} {'p':>7s}")
    for _, r in R.iterrows():
        star = "*" if r.p_rho < 0.05 else ("." if r.p_rho < 0.10 else " ")
        print(f"  {r['run']:28s} {r.rho_graded:>+8.3f}{star}{r.p_rho:>7.3f} "
              f"{r.auc:>7.3f} {r.p_auc:>7.3f} {r.acc:>7.1f} {r.p_acc:>7.3f}")
    g = R.rho_graded.values
    a = R.auc.values
    print(f"  pooled: rho {g.mean():+.3f} +/- {g.std(ddof=1):.3f} (p={ttest_1samp(g,0).pvalue:.3f}), "
          f"AUC {a.mean():.3f} +/- {a.std(ddof=1):.3f} (p={ttest_1samp(a,0.5).pvalue:.3f}), "
          f"positive in {int((g>0).sum())}/{len(g)}")
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axes", default="auto",
                    help="comma-separated signature axes. DEFAULT 'auto' emits BOTH the "
                         "screen's composite axis and the bare exhaustion axis, because "
                         "they disagree (rho=+0.209 across 49 CD4 configs, 17 differing in "
                         "sign) and reporting one alone hides that. Sign orientation is "
                         "handled per axis automatically.")
    ap.add_argument("--subdir", default=None,
                    help="path from a run dir to the scoring tables, e.g. "
                         "marson2025_ctrl/signature_pert_results for in-screen, or "
                         "CD8_LUAD/signature_pert_results for CD8")
    ap.add_argument("--fname", default=None, help="scoring-table filename override")
    ap.add_argument("--strip", default="marson2025_", help="run-name prefix to strip")
    ap.add_argument("--pattern", default="marson2025_*perturbation_results_*")
    ap.add_argument("--confidence", default="compare",
                    choices=["compare", "all", "high", "high_med"])
    ap.add_argument("--by-class", action="store_true")
    ap.add_argument("--eval-script", default="evaluate_runs.py",
                    help="file to lift EXPECTED_DIRECTION from; "
                         "EXPECTED_DIRECTION_v3.py for the favourable-only cited table")
    ap.add_argument("--outdir", default=HERE)
    a = ap.parse_args()

    exp = expected_table(a.eval_script)
    axes = (resolve_axes(a.pattern, a.subdir, a.fname) if a.axes == "auto"
            else [x.strip() for x in a.axes.split(",") if x.strip()])
    scored = {g: v for g, v in exp.items() if v[0] in ("FAV", "UNF")}
    conf_counts = pd.Series([v[2] for v in scored.values()]).value_counts().to_dict()
    print(f"  axes: {', '.join(axes)}")
    print(f"  expected-direction table: {len(scored)} scorable genes, confidence {conf_counts}")

    sets = {"all": None, "high": {"high"}, "high_med": {"high", "med"}}
    todo = list(sets) if a.confidence == "compare" else [a.confidence]
    all_frames, written = [], []
    for axis in axes:
        flip = axis in FLIP_AXES
        runs = load_runs(axis, a.pattern, a.subdir, a.fname, flip, a.strip)
        if not runs:
            print(f"\n  !! no scored runs for axis {axis}; skipping")
            continue
        print(f"\n{'=' * 78}\n  AXIS: {axis}"
              f"{'   (sign-flipped so higher = better)' if flip else ''}"
              f"   |   {len(runs)} scored runs\n{'=' * 78}")
        frames = []
        for key in todo:
            R = report(runs, exp, sets[key], f"axis = {axis} | confidence = {key}")
            if R is not None:
                R.insert(0, "subset", key)
                frames.append(R)
        if a.by_class:
            for c in sorted({v[1] for v in scored.values()}):
                R = report(runs, exp, None, f"axis = {axis} | class = {c}", keep_class=c)
                if R is not None:
                    R.insert(0, "subset", f"class:{c}")
                    frames.append(R)
        if frames:
            F = pd.concat(frames)
            F.insert(0, "axis", axis)
            F.insert(1, "flipped", flip)
            out = os.path.join(a.outdir, f"candidate_ranking_stats_{axis}.csv")
            F.to_csv(out, index=False)
            written.append(out)
            all_frames.append(F)

    if all_frames:
        combined = os.path.join(a.outdir, "candidate_ranking_stats.csv")
        pd.concat(all_frames).to_csv(combined, index=False)
        print(f"\n  wrote {combined}  (both axes, 'axis' column distinguishes them)")
        for w in written:
            print(f"        {w}")
        # The two axes disagree often enough that the comparison belongs in the output.
        piv = (pd.concat(all_frames).query("subset == 'all'")
                 .pivot_table(index="run", columns="axis", values="rho_graded"))
        if piv.shape[1] == 2:
            from scipy.stats import spearmanr
            x, y = piv.columns
            ok = piv.dropna()
            r = spearmanr(ok[x], ok[y])
            disagree = int(((ok[x] > 0) != (ok[y] > 0)).sum())
            print(f"\n  AXIS AGREEMENT over {len(ok)} runs: spearman {r.correlation:+.3f} "
                  f"(p={r.pvalue:.3g}); {disagree} runs disagree in sign.")
            print(f"    best by {x}: {ok[x].idxmax()} ({ok[x].max():+.3f})")
            print(f"    best by {y}: {ok[y].idxmax()} ({ok[y].max():+.3f})")


if __name__ == "__main__":
    main()
