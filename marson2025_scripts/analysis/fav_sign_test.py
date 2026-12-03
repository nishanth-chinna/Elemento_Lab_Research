"""One-group significance for a favourable-only expected-direction table.

WHY THIS EXISTS. The v3 table (EXPECTED_DIRECTION_v3.py) is all-FAV by design: the frozen
table's UNF genes were all `required` (TCR signalosome / essential), so direction was
perfectly confounded with functional class and a model that merely separated essential
genes from regulators scored well without knowing anything about exhaustion. Removing them
makes the usual metrics unusable:
  - Spearman rho    -> nan. The expected-direction vector is constant, so it has no variance.
  - AUC             -> undefined. It compares two groups and the second group is now empty.
What is left are ONE-GROUP tests against a fixed null, which is what this script runs.

THE TESTS
  sign test (binomial)   counts how many FAV genes moved the predicted way, tests k/n vs 0.5.
                         Throws away magnitude, so it is the weakest of the three.
  Wilcoxon signed-rank   same null, but ranks genes by HOW FAR they moved. More power at
                         small n, which matters: only ~35 of the 67 v3 genes are scorable
                         in the v2-era datasets.
  one-sample t           reported only as a cross-check. It assumes symmetry, and these
                         distributions are left-skewed, so trust Wilcoxon over it.

THE NULL IS NOT AUTOMATIC. All three test against "centre = 0", which is only the right
null if the score distribution is actually centred at 0. The primary mean/SD z-scores are
NOT: the across-perturbation distribution is left-skewed (skew -2.4 on stim8hr), so the
mean sits well below the median and ~72% of ALL perturbations land above zero. Run the
tests on those and a FAV set that is doing nothing still reads 80% positive at p=0.0005.
The median/MAD (`_zscore_robust`) tables are centred at the median by construction, so 50%
is the true null there. This script therefore DEFAULTS to the robust tables and prints the
all-perturbation positive fraction next to every result as a running sanity check -- if
that number is not near 50%, the p-values on that row are not interpretable.

Dropping extreme perturbations does NOT fix the mean/SD centring (removing the 20 most
extreme leaves the median at +0.151, unmoved), so robust scoring is the fix, not trimming.

    python fav_sign_test.py
    python fav_sign_test.py --axis mem_eff_minus_exhaust --scoring zscore
"""
import argparse, ast, glob, os, sys
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

# Axes whose RAW score is lower-is-better: a favourable regulator LOWERS exhaustion, so the
# score is negated before testing. Composite axes are already oriented higher-is-better.
FLIP_AXES = {"exhaust", "treg"}


def expected_table(script):
    path = script if os.path.isabs(script) else os.path.join(HERE, script)
    for node in ast.parse(open(path, encoding="utf-8").read()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "EXPECTED_DIRECTION":
            return ast.literal_eval(node.value)
    raise SystemExit(f"EXPECTED_DIRECTION not found in {path}")


def score_run(path, axis, fav, drop_unexpressed, background="expressed", expr_min=0.0):
    """One-group tests on the FAV set, plus two-group tests against a background group.

    BACKGROUND CHOICE. The non-candidate perturbations are a usable comparison group, with
    one caveat each way:
      - They are an UNLABELLED mixture, so some real regulators sit in there. That pulls the
        background toward the FAV set and biases AUC TOWARD 0.5 -- conservative, so it
        understates rather than overstates an effect. Acceptable.
      - They also contain perturbations whose TARGET GENE IS NOT EXPRESSED. A knockout of an
        unexpressed gene cannot act, yet these produce extreme predictions (25% positive,
        mean -1.16 on stim8hr robust scores). They drag the background down and INFLATE AUC
        for free. That bias is anti-conservative, i.e. the dangerous direction.
    So the default background is `expressed` (expr_frac > expr_min), which keeps the
    conservative bias and removes the anti-conservative one. `all` keeps everything and is
    only for showing how much the artefact was worth; `dead` uses ONLY the unexpressed
    perturbations, treating them as a pure biological null.
    """
    df = pd.read_csv(path)
    col = f"{axis}_zscore"
    if col not in df.columns:
        return None
    df["gene"] = df["perturbation"].str.replace(r"\+ctrl$", "", regex=True)
    df = df[df.gene != "non-targeting"]
    if drop_unexpressed and "pert_gene_expr_frac" in df.columns:
        df = df[df.pert_gene_expr_frac > 0]
    s = -df[col] if axis in FLIP_AXES else df[col]
    is_fav = df.gene.isin(fav)
    sub = s[is_fav].dropna()
    n = len(sub)
    if n < 6:
        return None
    k = int((sub > 0).sum())
    # sign test: ties at exactly 0 are dropped, which is the standard treatment
    nz = sub[sub != 0]
    p_sign = stats.binomtest(int((nz > 0).sum()), len(nz), 0.5).pvalue
    p_wil = stats.wilcoxon(sub, zero_method="wilcox").pvalue if n >= 6 else np.nan
    p_t = stats.ttest_1samp(sub, 0.0).pvalue
    out = dict(n=n, k=k, frac=k / n, median=float(sub.median()), mean=float(sub.mean()),
               p_sign=p_sign, p_wilcoxon=p_wil, p_t=p_t,
               null_frac=float((s > 0).mean()), n_all=len(s))

    # ---- two-group tests vs background ------------------------------------------------
    ef = df.get("pert_gene_expr_frac")
    if background == "all" or ef is None:
        bg_mask = ~is_fav
    elif background == "expressed":
        bg_mask = (~is_fav) & (ef > expr_min)
    elif background == "dead":
        bg_mask = (~is_fav) & (ef == 0)
    else:
        raise ValueError(background)
    bg = s[bg_mask].dropna()
    if len(bg) >= 10:
        u, p_auc = stats.mannwhitneyu(sub, bg, alternative="two-sided")
        kb = int((bg > 0).sum())
        p_fish = stats.fisher_exact([[k, n - k], [kb, len(bg) - kb]])[1]
        out.update(n_bg=len(bg), auc=u / (n * len(bg)), p_auc=p_auc,
                   bg_frac=kb / len(bg), p_fisher=p_fish, bg_mean=float(bg.mean()))
    else:
        out.update(n_bg=len(bg), auc=np.nan, p_auc=np.nan, bg_frac=np.nan,
                   p_fisher=np.nan, bg_mean=np.nan)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axis", default="exhaust",
                    help="signature axis, e.g. exhaust, mem_eff_minus_exhaust")
    ap.add_argument("--scoring", default="zscore_robust", choices=["zscore_robust", "zscore"],
                    help="DEFAULT zscore_robust (median/MAD). 'zscore' is mean/SD, where the "
                         "centre is NOT 0 and the p-values are not interpretable")
    ap.add_argument("--group", default="exhausted", help="cell group in the table filename")
    ap.add_argument("--eval-script", default="EXPECTED_DIRECTION_v3.py")
    ap.add_argument("--pattern", default="marson2025_*perturbation_results_*")
    ap.add_argument("--subdir", default="CD4_LUAD/signature_pert_results")
    ap.add_argument("--drop-unexpressed", action="store_true",
                    help="drop perturbations whose target gene has zero expression; a "
                         "knockout of an unexpressed gene cannot act, so these are model "
                         "noise. Off by default -- it changes which genes are IN the cohort")
    ap.add_argument("--background", default="expressed",
                    choices=["expressed", "all", "dead"],
                    help="comparison group for AUC/Fisher. DEFAULT expressed = "
                         "non-candidates with expr_frac>0 (removes the anti-conservative "
                         "zero-expression artefact). all = every non-candidate. "
                         "dead = ONLY zero-expression perts, as a pure biological null")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    exp = expected_table(a.eval_script)
    fav = {g for g, v in exp.items() if v[0] == "FAV"}
    unf = {g for g, v in exp.items() if v[0] == "UNF"}
    print(f"\n  table {a.eval_script}: {len(fav)} FAV, {len(unf)} UNF")
    if unf:
        print("  NOTE: table has UNF genes; this script tests the FAV set only. "
              "With a mixed table prefer AUC/rho.")
    print(f"  axis {a.axis}{'  (sign-flipped so + = as expected)' if a.axis in FLIP_AXES else ''}"
          f"   scoring {a.scoring}")
    if a.scoring == "zscore":
        print("  WARNING: mean/SD scoring -- the null is not 50%. Read 'all>0' before any p.")

    fname = f"LUAD_signature_scores_{a.group}_{a.scoring}.csv"
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, "results", a.pattern))):
        p = os.path.join(d, a.subdir, fname)
        if not os.path.isfile(p):
            continue
        r = score_run(p, a.axis, fav, a.drop_unexpressed, a.background)
        if r:
            rows.append(dict(run=os.path.basename(d).replace("marson2025_", "")
                             .replace("_perturbation_results", ""), **r))
    if not rows:
        sys.exit(f"no runs matched {fname}")

    df = pd.DataFrame(rows).sort_values("p_wilcoxon").reset_index(drop=True)
    print(f"\n  {len(df)} runs scored on {df.n.iloc[0]} FAV genes\n")
    hdr = (f"  {'run':30} {'FAV%':>6} {'BG%':>6} {'p_fish':>7} {'AUC':>6} {'p_auc':>7} "
           f"{'p_sign':>7} {'p_wilcox':>9} {'all>0':>7}")
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for _, r in df.iterrows():
        star = "*" if r.p_wilcoxon < 0.05 else " "
        print(f"  {r.run:30} {100*r.frac:5.1f} {100*r.bg_frac:6.1f} {r.p_fisher:7.3f} "
              f"{r.auc:6.3f} {r.p_auc:7.3f} {r.p_sign:7.3f} {r.p_wilcoxon:8.3f}{star} "
              f"{100*r.null_frac:6.1f}")

    print("\n  --- summary across runs ---")
    print(f"  median %FAV-positive   : {100*df.frac.median():.1f}%")
    print(f"  median 'all>0'         : {100*df.null_frac.median():.1f}%   "
          f"(must be ~50% for the p-values above to mean anything)")
    print(f"  median AUC             : {df.auc.median():.3f}   "
          f"(background n={int(df.n_bg.iloc[0])}, group '{a.background}')")
    print(f"  median %BG-positive    : {100*df.bg_frac.median():.1f}%")
    for col, lab in [("p_sign", "sign test"), ("p_wilcoxon", "Wilcoxon"),
                     ("p_fisher", "Fisher"), ("p_auc", "AUC")]:
        n_sig = int((df[col] < 0.05).sum())
        print(f"  runs with {lab:10} p<0.05 : {n_sig}/{len(df)}   "
              f"(expected ~{0.05*len(df):.1f} by chance)")

    if a.out:
        df.to_csv(a.out, index=False)
        print(f"\n  wrote {a.out}")


if __name__ == "__main__":
    main()
