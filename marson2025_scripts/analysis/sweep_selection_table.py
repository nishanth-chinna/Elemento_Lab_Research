#!/usr/bin/env python
"""Join in-screen (Marson-space) accuracy to candidate rho across a config sweep, and give
the winner a SELECTION-CORRECTED p value.

Why the correction is not optional
----------------------------------
The candidate rho is a Spearman over ~58 expected-direction genes, so under H0 its standard
error is ~1/sqrt(n-3) ~= 0.135. Picking the best of k configurations therefore has an
expected maximum well above zero even when every model is worthless:

    best-of-15 : expected max +0.234, 95th pct +0.365
    best-of-30 : expected max +0.275, 95th pct +0.395

Measured on the v1 sweep: the winner was stim8hr_5e-6 at rho = +0.345 with a NOMINAL
p = 0.008, but p(max >= 0.345 | 30 tries) = 0.145. The second best was +0.339, from a
different architecture AND a different condition -- the signature of taking the maximum of a
noisy set rather than of finding a good configuration. The spread across the 30 configs
(sd 0.165) was barely above the null's 0.135.

So this script reports, for the nominated winner, the probability that a best-of-k maximum
reaches its rho under the global null. Nominal p values are shown too, clearly labelled,
because they are what a reader will otherwise assume.

In-screen accuracy is reported alongside and is NOT cell-class stratified: the Marson screen
is a single cell type (cell classes like exhausted / pre_exhausted exist only in the LUAD
transfer). Across the v1 sweep the in-screen metric that best predicted candidate rho was
pearson_delta (rho = +0.453, p = 0.012); pearson_delta_de was not significant (+0.288,
p = 0.123) and pearson_de was useless (-0.091). That contradicts an earlier project note
preferring pearson_delta_de as the selection metric, so both are shown.
"""
import argparse, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
IN_METRICS = ["pearson_delta", "pearson_delta_de", "pearson_de",
              "pearson_delta_top20_de_non_dropout", "pearson_top20_de_non_dropout"]


def best_of_k_p(observed, k, n_cand, n_sim=400_000, seed=0):
    """P(max of k null rhos >= observed). Fisher-z would be tidier but at n~58 the normal
    approximation on rho itself is within a few thousandths and far easier to audit."""
    se = 1.0 / np.sqrt(max(n_cand - 3, 1))
    rng = np.random.default_rng(seed)
    mx = rng.normal(0.0, se, size=(n_sim, k)).max(axis=1)
    return float((mx >= observed).mean()), float(se), float(mx.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta-metrics", default="/athena/cayuga_0014/scratch/nic4030/results/analysis_cd4_perturb/delta_metrics.csv")
    ap.add_argument("--candidate", default="/athena/cayuga_0014/scratch/nic4030/results/analysis_cd4_perturb/candidate_spearman_by_run.csv")
    ap.add_argument("--select-on", default="rho_cand",
                    help="column to nominate the winner by (default: candidate rho)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    for f in (a.delta_metrics, a.candidate):
        if not os.path.exists(f):
            sys.exit(f"FATAL: {f} not found")
    dm = pd.read_csv(a.delta_metrics)
    cs = pd.read_csv(a.candidate).rename(columns={"n": "n_cand", "rho": "rho_cand",
                                                  "p": "p_nominal", "auc": "auc_cand"})
    keep = ["run"] + [c for c in IN_METRICS if c in dm.columns]
    j = dm[keep].merge(cs[["run", "n_cand", "rho_cand", "p_nominal", "auc_cand"]],
                       on="run", how="inner")
    if j.empty:
        sys.exit("FATAL: no runs joined -- do delta_metrics and candidate_spearman share "
                 "'run' values? (check the data tag in the run names)")
    k = len(j)
    j = j.sort_values(a.select_on, ascending=False).reset_index(drop=True)

    pd.set_option("display.width", 250, "display.max_rows", 300)
    print(f"{k} configurations joined\n")
    print(j.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    win = j.iloc[0]
    n_cand = int(win.n_cand)
    p_sel, se, exp_max = best_of_k_p(float(win.rho_cand), k, n_cand)
    print(f"\n=== nominated winner, selected on {a.select_on} ===")
    print(f"  run                     : {win.run}")
    print(f"  candidate rho           : {win.rho_cand:+.4f}  (n = {n_cand})")
    print(f"  p NOMINAL               : {win.p_nominal:.4f}   <- do NOT report alone")
    print(f"  p SELECTION-CORRECTED   : {p_sel:.4f}   (best of k = {k})")
    print(f"  null SE / expected max  : {se:.3f} / {exp_max:+.3f}")
    if len(j) > 1:
        print(f"  runner-up               : {j.iloc[1]['run']} at {j.iloc[1].rho_cand:+.4f}"
              f"  (gap {float(win.rho_cand) - float(j.iloc[1].rho_cand):+.4f})")
    print(f"  spread across configs   : sd {j.rho_cand.std():.3f} vs null sd {se:.3f}")
    if p_sel >= 0.05:
        print("\n  VERDICT: the winner is NOT significant once selection over "
              f"{k} configurations is accounted for. Report it as the best observed "
              "configuration, not as evidence the ranking works.")
    else:
        print("\n  VERDICT: survives best-of-k correction.")

    print("\n=== which in-screen metric predicts candidate rho? ===")
    from scipy.stats import spearmanr
    for c in IN_METRICS:
        if c not in j.columns:
            continue
        s = j[[c, "rho_cand"]].dropna()
        if len(s) < 8:
            continue
        r = spearmanr(s[c], s.rho_cand)
        print(f"  {c:38} rho {r.correlation:+.3f}  p {r.pvalue:.4f}  (n={len(s)})")

    out = a.out or "/athena/cayuga_0014/scratch/nic4030/results/analysis_cd4_perturb/sweep_selection_table.csv"
    j.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
