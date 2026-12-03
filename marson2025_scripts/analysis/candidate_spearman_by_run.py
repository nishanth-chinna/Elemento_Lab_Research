# DEPRECATED 2026-11-12: the rho evaluation is archived. See _archived_rho/README.md
# for why (constant direction vector on the v3 table, the required-gene confound, and
# an exhaust-dominated composite axis) and use fav_sign_test.py instead.
"""Rank-correlate each run's predicted signature shift against the expected direction.

One number per run: Spearman rho between the predicted net signature score for each
candidate regulator and that gene's expected direction of effect, graded by confidence
(high=2, med=1, low=0.5; signed FAV positive, UNF negative). The expected directions are
read straight out of EXPECTED_DIRECTION in evaluate_runs.py so the two never drift apart.

This is the project's objective metric -- does the model rank perturbations in a way that
matches known immunology -- as opposed to the gene-level expression metrics in run.log.

    python candidate_spearman_by_run.py
    python candidate_spearman_by_run.py --scoring reep5 --axis cyto_minus_exhaust

Note on interpretation: the per-run p-values are unadjusted and each run is scored on the
same 58 genes, so the best run's rho is an optimistic estimate of that configuration's
performance. Treat the table as a comparison across configurations, not as 23 independent
tests. See NEXT_STEPS.md.
"""
import argparse
import ast
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr


def ranking_auc(scores, labels):
    """P(a favourable gene ranks above an unfavourable one), plus its null SE.

    Why alongside rho: the labels are nearly binary -- 46 of the 58 CD4 genes sit at
    +/-2.0 -- so a confidence-weighted rank correlation uses little of the weighting, and
    rho is pulled around by the score DISTRIBUTION (offsets, a few extreme perturbations
    inflating the reference). AUC uses ranks only and answers the question directly:
    how often does the model put a true favourable gene above a true unfavourable one.
    0.5 = coin flip, 1.0 = perfect separation, below 0.5 = inverted.

    SE under the null is sqrt((n1+n2+1)/(12*n1*n2)) -- with 32 FAV and 26 UNF that is
    0.077, so anything inside roughly 0.35-0.65 is within two SE of chance.
    """
    fav = np.asarray(scores)[np.asarray(labels) > 0]
    unf = np.asarray(scores)[np.asarray(labels) < 0]
    if len(fav) == 0 or len(unf) == 0:
        return np.nan, np.nan, len(fav), len(unf)
    auc = float(mannwhitneyu(fav, unf, alternative="two-sided").statistic / (len(fav) * len(unf)))
    se = float(np.sqrt((len(fav) + len(unf) + 1) / (12.0 * len(fav) * len(unf))))
    return auc, se, len(fav), len(unf)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--pattern", default="results/marson2025_*perturbation_results*",
                help="glob for run directories, relative to the project root")
ap.add_argument("--domain", default="luad", choices=["luad", "inscreen"],
                help="which cell population the predictions were scored on. 'luad' is the "
                     "transferred prediction on LUAD tumour-infiltrating cells; 'inscreen' "
                     "is the same perturbation applied to the screen's own control cells. "
                     "Same labels, same genes, same axis -- only the cells differ, so the "
                     "pair isolates the cost of domain transfer.")
ap.add_argument("--fname", default=None,
                help="override the scoring-table filename. The in-screen table is named "
                     "after the screen -- Marson_ctrl_signature_scores_<scoring>.csv for "
                     "CD4 but GSE_ctrl_signature_scores_<scoring>.csv for CD8 -- so a CD8 "
                     "in-screen run needs this.")
ap.add_argument("--subdir", default=None,
                help="override the path from a run directory to the scoring tables")
ap.add_argument("--weights", default="sign", choices=["sign", "graded"],
                help="sign (default) = +/-1 direction only. graded = the confidence tiers, "
                     "which are NOT blind and should be reported as a sensitivity analysis.")
ap.add_argument("--scoring", default="zscore",
                choices=["zscore", "raw", "reep5", "emc7"],
                help="baseline correction whose candidate table to read")
ap.add_argument("--cellset", default="all",
                help="cell subset in the filename (all, exhausted, ...)")
ap.add_argument("--axes", default="auto",
                help="comma-separated signature axes. DEFAULT 'auto' scores BOTH the "
                     "screen's composite contrast (mem_eff_minus_exhaust for CD4, "
                     "cyto_minus_exhaust for CD8, detected from the columns present) AND "
                     "the bare exhaustion axis. They disagree often enough that reporting "
                     "one alone decides the answer silently: across 39 CD8 runs they "
                     "correlate at rho=+0.347 and 15 differ in SIGN, and the two nominate "
                     "different winning configurations in both screens.")
ap.add_argument("--eval-script", default=os.path.join(HERE, "evaluate_runs.py"),
                help="script to lift EXPECTED_DIRECTION from")
ap.add_argument("--out", default="/athena/cayuga_0014/scratch/nic4030/results/analysis_cd4_perturb/candidate_spearman_by_run.csv")
args = ap.parse_args()

# Confidence weights. A high-confidence regulator should move the score twice as far as a
# medium one; the graded vector is what rho is computed against.
WEIGHT = {"high": 2.0, "med": 1.0, "low": 0.5, "": 0.0}

src = open(args.eval_script, encoding="utf-8").read()
try:
    ed = next(ast.literal_eval(n.value) for n in ast.parse(src).body
              if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "id", None) == "EXPECTED_DIRECTION")
except StopIteration:
    sys.exit(f"no EXPECTED_DIRECTION found in {args.eval_script}")

# direction, class, confidence -> signed graded expectation. Genes marked anything other
# than FAV/UNF (ambiguous, context-dependent) carry no expectation and are dropped.
# DEFAULT +/-1: direction only. AUC already ignored the graded weights (it reads only the
# sign), frozen put 47 of 59 genes at |2| so they were near-binary regardless, and the v2
# tiers were assigned after the rankings were seen. --weights graded restores them as a
# clearly non-blind sensitivity analysis.
if args.weights == "sign":
    grade = {g: (1.0 if v[0] == "FAV" else -1.0) for g, v in ed.items() if v[0] in ("FAV", "UNF")}
else:
    grade = {g: WEIGHT.get(v[2], 1.0) * (1.0 if v[0] == "FAV" else -1.0)
             for g, v in ed.items() if v[0] in ("FAV", "UNF")}

# The LUAD tables are pre-filtered to candidates; the in-screen table carries every
# scored perturbation, so it is restricted below by membership in EXPECTED_DIRECTION.
# Both sides therefore end up on the same gene set.
if args.domain == "luad":
    subdir = args.subdir or "CD4_LUAD/signature_pert_results"
    fname = args.fname or f"LUAD_signature_scores_{args.cellset}_{args.scoring}_candidate.csv"
else:
    subdir = args.subdir or "marson2025_ctrl/signature_pert_results"
    fname = args.fname or f"Marson_ctrl_signature_scores_{args.scoring}.csv"
# Axes whose RAW score is lower-is-better: a favourable regulator LOWERS exhaustion, so it
# is negated before scoring. Composite contrasts are already higher-is-better.
FLIP_AXES = {"exhaust", "treg"}


def resolve_axes(sample_path):
    cols = set(pd.read_csv(sample_path, nrows=0).columns)
    comp = next((c for c in ("mem_eff_minus_exhaust", "cyto_minus_exhaust")
                 if f"{c}_zscore" in cols or c in cols), None)
    axes = ([comp] if comp else []) + (["exhaust"] if any(
        c.startswith("exhaust") for c in cols) else [])
    if not axes:
        raise SystemExit(f"no usable signature axis in {sample_path}; got {sorted(cols)}")
    return axes


def score_axis(axis):
    flip = axis in FLIP_AXES
    rows, skipped = [], []
    for d in sorted(glob.glob(os.path.join(ROOT, args.pattern))):
        run = os.path.basename(d)
        for chop in ("marson2025_", "GSE119450_", "_perturbation_results", "perturbation_results_"):
            run = run.replace(chop, "")
        path = os.path.join(d, subdir, fname)
        if not os.path.exists(path):
            skipped.append(run)
            continue
        df = pd.read_csv(path)
        df["gene"] = df["perturbation"].str.replace(r"\+ctrl", "", regex=True)
        cols = [c for c in df.columns if c.startswith(axis)]
        if not cols:
            raise SystemExit(f"axis {axis!r} not in {path}\n  available: {list(df.columns)}")
        df["expected"] = df["gene"].map(grade)
        sub = df.dropna(subset=["expected", cols[0]]).copy()
        if flip:
            # Negate BEFORE rho and AUC are computed, so both reflect "higher = better".
            # Flipping rho afterwards would leave AUC pointing the wrong way.
            sub[cols[0]] = -sub[cols[0]]
        r = spearmanr(sub["expected"], sub[cols[0]])
        auc, se, n_fav, n_unf = ranking_auc(sub[cols[0]], sub["expected"])
        # restricted to the high-confidence genes, where the label is least arguable
        hi = sub[sub["expected"].abs() == 2.0]
        auc_hi, _, _, _ = ranking_auc(hi[cols[0]], hi["expected"])
        rows.append({"run": run, "n": len(sub), "rho": r.correlation, "p": r.pvalue,
                     "auc": auc, "auc_se": se, "auc_high_conf": auc_hi,
                     "n_fav": n_fav, "n_unf": n_unf})
    
    if not rows:
        raise SystemExit(f"no runs matched {args.pattern} with a scored {fname}")
    
    t = pd.DataFrame(rows).sort_values("auc", ascending=False)
    print(f"\n  predicted {axis} ({args.scoring}) vs expected direction")
    print(f"  AUC = P(favourable gene ranked above unfavourable); chance 0.5, "
          f"null SE {t['auc_se'].iloc[0]:.3f}\n")
    print(f"  {'run':26s} {'n':>3s} {'AUC':>7s} {'AUC(|w|=2)':>11s} {'rho':>8s} {'p':>7s}")
    print("  " + "-" * 68)
    for _, x in t.iterrows():
        flag = " *" if abs(x['auc'] - 0.5) > 2 * x['auc_se'] else ""
        print(f"  {x['run']:26s} {x['n']:>3d} {x['auc']:>7.3f} {x['auc_high_conf']:>11.3f} "
              f"{x['rho']:>+8.3f} {x['p']:>7.3f}{flag}")
    print("  " + "-" * 68)
    print(f"  {'mean AUC':26s} {'':>3s} {t['auc'].mean():>7.3f} {t['auc_high_conf'].mean():>11.3f}")
    print(f"  {'mean':26s} {'':>3s} {t['rho'].mean():>+8.3f}")
    print(f"  {'median':26s} {'':>3s} {t['rho'].median():>+8.3f}")
    print(f"  {'sd':26s} {'':>3s} {t['rho'].std():>8.3f}")
    print(f"\n  {(abs(t['auc'] - 0.5) > 2 * t['auc_se']).sum()} of {len(t)} runs more than 2 SE "
          f"from chance AUC    AUC > 0.5: {(t['auc'] > 0.5).sum()}/{len(t)}")
    print(f"  Spearman agrees: rho vs AUC across runs = "
          f"{spearmanr(t['rho'], t['auc']).correlation:+.3f}")
    if skipped:
        print(f"  {len(skipped)} run(s) not yet scored: {', '.join(sorted(skipped))}")
    
    
    t["axis"] = axis
    t["flipped"] = flip
    return t


_sample = next((os.path.join(d, subdir, fname)
                for d in sorted(glob.glob(os.path.join(ROOT, args.pattern)))
                if os.path.exists(os.path.join(d, subdir, fname))), None)
if _sample is None:
    sys.exit(f"no scoring tables found for {args.pattern!r} ({subdir}/{fname})")
AXES = resolve_axes(_sample) if args.axes == "auto" else \
    [x.strip() for x in args.axes.split(",") if x.strip()]
print(f"\n  axes: {', '.join(AXES)}   domain: {args.domain}")

tables = []
for _axis in AXES:
    print(f"\n{'=' * 72}\n  AXIS: {_axis}"
          f"{'   (sign-flipped so higher = better)' if _axis in FLIP_AXES else ''}"
          f"\n{'=' * 72}")
    tables.append(score_axis(_axis))

t = pd.concat(tables, ignore_index=True)
if len(tables) == 2:
    piv = t.pivot_table(index="run", columns="axis", values="rho").dropna()
    x, y = piv.columns
    ragree = spearmanr(piv[x], piv[y])
    print(f"\n  AXIS AGREEMENT over {len(piv)} runs: spearman {ragree.correlation:+.3f} "
          f"(p={ragree.pvalue:.3g}); "
          f"{int(((piv[x] > 0) != (piv[y] > 0)).sum())} runs disagree in sign.")
    print(f"    best by {x}: {piv[x].idxmax()} ({piv[x].max():+.3f})")
    print(f"    best by {y}: {piv[y].idxmax()} ({piv[y].max():+.3f})")
    for _ax, _tb in zip(AXES, tables):
        base, ext = os.path.splitext(args.out)
        _tb.to_csv(f"{base}_{_ax}{ext}", index=False)
        print(f"  written: {base}_{_ax}{ext}")

t.to_csv(args.out, index=False)
print(f"\n  written: {args.out}")
