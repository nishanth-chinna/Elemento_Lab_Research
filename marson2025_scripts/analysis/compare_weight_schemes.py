# DEPRECATED 2026-11-12: the rho evaluation is archived. See _archived_rho/README.md
# for why (constant direction vector on the v3 table, the required-gene confound, and
# an exhaust-dominated composite axis) and use fav_sign_test.py instead.
#!/usr/bin/env python
"""
Frozen weights vs the proposed restratification: does the finer grading change anything?

Reports, per run, rho under both schemes plus the ranking AUC (which is identical by
construction -- AUC uses only the SIGN of the label, and the proposal changes magnitudes
only). That is the point of showing it: AUC is the part of the evaluation that the
restratification cannot flatter.

    python compare_weight_schemes.py
    python compare_weight_schemes.py --cellset exhausted
"""
import argparse
import ast
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
import sys
sys.path.insert(0, HERE)
from EXPECTED_DIRECTION_v2_proposed import weights as v2_weights  # noqa: E402

W = {"high": 2.0, "med": 1.0, "low": 0.5}


def frozen_weights(path):
    src = open(path, encoding="utf-8").read()
    ed = next(ast.literal_eval(n.value) for n in ast.parse(src).body
              if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "id", None) == "EXPECTED_DIRECTION")
    return {g: W.get(v[2], 1.0) * (1.0 if v[0] == "FAV" else -1.0)
            for g, v in ed.items() if v[0] in ("FAV", "UNF")}


def auc(scores, labels):
    f = np.asarray(scores)[np.asarray(labels) > 0]
    u = np.asarray(scores)[np.asarray(labels) < 0]
    if not len(f) or not len(u):
        return np.nan
    return float(mannwhitneyu(f, u, alternative="two-sided").statistic / (len(f) * len(u)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="results/marson2025_*perturbation_results*")
    ap.add_argument("--subdir", default="CD4_LUAD/signature_pert_results")
    ap.add_argument("--cellset", default="all")
    ap.add_argument("--scoring", default="zscore")
    ap.add_argument("--axis", default="mem_eff_minus_exhaust")
    ap.add_argument("--eval-script", default=os.path.join(HERE, "evaluate_runs.py"))
    args = ap.parse_args()

    w1, w2 = frozen_weights(args.eval_script), v2_weights()
    common = sorted(set(w1) & set(w2))
    print(f"genes in both schemes: {len(common)}")
    a = pd.Series({g: w1[g] for g in common})
    b = pd.Series({g: w2[g] for g in common})
    print(f"  frozen   tiers: {a.value_counts().sort_index(ascending=False).to_dict()}")
    print(f"  proposed tiers: {b.value_counts().sort_index(ascending=False).to_dict()}")
    print(f"  direction changes: {int((np.sign(a) != np.sign(b)).sum())} (should be 0)")
    print(f"  Spearman between the two weight vectors: {spearmanr(a, b).correlation:+.3f}")

    rows = []
    fname = f"LUAD_signature_scores_{args.cellset}_{args.scoring}_candidate.csv"
    for d in sorted(glob.glob(os.path.join(ROOT, args.pattern))):
        p = os.path.join(d, args.subdir, fname)
        if not os.path.exists(p):
            continue
        run = os.path.basename(d)
        for c in ("marson2025_", "GSE119450_", "_perturbation_results", "perturbation_results_"):
            run = run.replace(c, "")
        t = pd.read_csv(p)
        t["gene"] = t["perturbation"].str.replace(r"\+ctrl", "", regex=True)
        col = next(c for c in t.columns if c.startswith(args.axis))
        t = t[t.gene.isin(common)].dropna(subset=[col])
        e1 = t.gene.map(w1)
        e2 = t.gene.map(w2)
        rows.append({"run": run, "n": len(t),
                     "rho_frozen": spearmanr(e1, t[col]).correlation,
                     "rho_proposed": spearmanr(e2, t[col]).correlation,
                     "auc": auc(t[col], e1)})
    r = pd.DataFrame(rows).sort_values("rho_frozen", ascending=False)
    r["delta"] = r.rho_proposed - r.rho_frozen
    print(f"\n  {'run':26s} {'n':>3s} {'rho frozen':>11s} {'rho proposed':>13s} "
          f"{'delta':>7s} {'AUC':>7s}")
    print("  " + "-" * 72)
    for _, x in r.head(12).iterrows():
        print(f"  {x['run']:26s} {x['n']:>3d} {x['rho_frozen']:>+11.3f} "
              f"{x['rho_proposed']:>+13.3f} {x['delta']:>+7.3f} {x['auc']:>7.3f}")
    print("  " + "-" * 72)
    print(f"  mean delta {r.delta.mean():+.3f}   max |delta| {r.delta.abs().max():.3f}   "
          f"rank agreement {spearmanr(r.rho_frozen, r.rho_proposed).correlation:+.3f}")
    out = "/athena/cayuga_0014/scratch/nic4030/results/analysis_cd4_perturb/weight_scheme_comparison.csv"
    r.to_csv(out, index=False)
    print(f"  written: {out}")


if __name__ == "__main__":
    main()
