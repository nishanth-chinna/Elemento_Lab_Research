#!/usr/bin/env python
"""
Re-score the LUAD signature z with an OUTLIER-RESISTANT cohort reference.

The problem
-----------
The z is computed per gene across the perturbation cohort:
    z[g,p] = (pred_mean[g,p] - mean_p pred_mean[g,:]) / sd_p pred_mean[g,:]
so the reference every perturbation is measured against is itself built from all the
perturbations. A handful of extreme predictions therefore distort the score of all 544. In
stim8hr_scgenept_5e-5, 5 of 544 perturbations supply 29% of the cohort SD on the net axis,
and the net z runs -7.2 to +1.2 -- an eight-fold tail asymmetry.

Why not median/MAD
------------------
The robust variant already in the predict script replaces mean/sd with median/MAD. That
makes this WORSE, not better: MAD is much smaller than SD when a tail is present, so
dividing by it amplifies the outliers. Measured on stim8hr_scgenept_5e-5/exhausted the net
z min goes from -7.2 to -28.0, and on stim48hr_scgenept_5e-5 from -6.3 to -43.8. Robust
centring fixes the location of the reference, not the contamination of its scale.

What this does instead
----------------------
Outliers are excluded from the REFERENCE but still SCORED. Nothing is dropped from the
ranking: the per-gene mean and sd are computed on a trimmed cohort, then every
perturbation -- including the trimmed ones -- is z-scored against that reference. This is
deliberate. The extremes in stim8hr_scgenept_5e-5 include CD3E, ZAP70, LAT and CD28, which
are labelled UNF and are the strongest TRUE negatives in the panel; deleting them would
remove real signal and silently flatter the correlation. Only their leverage on everyone
else's reference is removed.

Two ways to pick the trim, both reported:
  --mode quantile   per gene, drop the top and bottom q of values before computing
                    mean/sd. No outlier list, no per-run tuning; q=0.025 by default.
  --mode flagged    flag whole perturbations whose net score exceeds k MADs from the
                    cohort median, and exclude those rows from every gene's reference.
                    Closer to "get rid of these specific perturbations", and it reports
                    which ones were flagged.

The flagged sets do NOT generalise across runs -- the 12 most extreme perturbations in
stim8hr_scgenept_5e-5, stim48hr_scgenept_5e-5 and stim8hr_5e-6 share ZERO members. The
outliers are a property of the individual model fit, not of the perturbations, so a global
blocklist would be wrong and the trim has to be recomputed per run.

    python trimmed_reference_z.py --run stim8hr_scgenept_5e-5
    python trimmed_reference_z.py --all --cellset exhausted
"""
import argparse
import ast
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = "/athena/cayuga_0014/scratch/nic4030"
HERE = os.path.dirname(os.path.abspath(__file__))
W = {"high": 2.0, "med": 1.0, "low": 0.5}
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
    return {g: W.get(v[2], 1.0) * (1.0 if v[0] == "FAV" else -1.0)
            for g, v in ed.items() if v[0] in ("FAV", "UNF")}


def load_matrix(run_dir, cellset):
    """(perturbations x genes) matrix of predicted panel-gene means."""
    d = f"{run_dir}/CD4_LUAD/signature_pert_results/gene_scores_{cellset}"
    files = sorted(glob.glob(f"{d}/*_gene_scores.csv"))
    if not files:
        return None, None
    rows, idx = {}, None
    for f in files:
        p = os.path.basename(f).replace("_gene_scores.csv", "")
        t = pd.read_csv(f).set_index("gene")
        if idx is None:
            idx = list(t.index)
        rows[p] = t["pred_mean"].reindex(idx).values
    return pd.DataFrame(rows, index=idx).T, idx


def panel_net(Z, genes, fav="mem_eff", unf="exhaust"):
    """Panel means with leave-one-out on the perturbed gene, then fav - unf."""
    gi = {g: i for i, g in enumerate(genes)}
    out = {}
    for p in Z.index:
        ko = p.replace("+ctrl", "")
        a = [gi[g] for g in PANELS[fav] if g in gi and g != ko]
        b = [gi[g] for g in PANELS[unf] if g in gi and g != ko]
        out[p] = Z.loc[p].values[a].mean() - Z.loc[p].values[b].mean()
    return pd.Series(out)


def zscore(M, keep=None, q=None):
    """z per gene. keep = boolean row mask used for the REFERENCE only; q = per-gene trim."""
    X = M.values.astype(float)
    if q:
        lo = np.nanquantile(X, q, axis=0)
        hi = np.nanquantile(X, 1 - q, axis=0)
        Xr = np.where((X >= lo) & (X <= hi), X, np.nan)
    else:
        Xr = X if keep is None else np.where(keep[:, None], X, np.nan)
    mu = np.nanmean(Xr, axis=0)
    sd = np.nanstd(Xr, axis=0, ddof=1)
    return pd.DataFrame((X - mu) / np.where(sd > 0, sd, 1e-9), index=M.index, columns=M.columns)


def flag_outliers(net, k):
    med = net.median()
    mad = (net - med).abs().median() * 1.4826
    if mad <= 0:
        return pd.Series(False, index=net.index), med, mad
    return ((net - med).abs() / mad > k), med, mad


def report(name, net, lab, w):
    g = pd.Series(net.index, index=net.index).str.replace(r"\+ctrl", "", regex=True)
    m = g.isin(w)
    rho = spearmanr(g[m].map(w), net[m]).correlation
    asym = abs(net.min()) / max(net.max(), 1e-9)
    return dict(variant=name, min=net.min(), max=net.max(), asym=asym,
                sd=net.std(), median=net.median(), rho=rho)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="stim8hr_scgenept_5e-5")
    ap.add_argument("--all", action="store_true", help="every run with gene_scores")
    ap.add_argument("--cellset", default="exhausted")
    ap.add_argument("--q", type=float, default=0.025, help="per-gene trim fraction per tail")
    ap.add_argument("--k", type=float, default=5.0, help="MAD multiple for flagging a perturbation")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    w = expected()

    if args.all:
        runs = sorted(os.path.basename(d).replace("marson2025_", "")
                      .replace("_perturbation_results", "").replace("perturbation_results_", "")
                      for d in glob.glob(f"{ROOT}/results/marson2025_*perturbation_results*"))
    else:
        runs = [args.run]

    allrows = []
    for run in runs:
        cands = glob.glob(f"{ROOT}/results/marson2025_{run}_perturbation_results") \
            + glob.glob(f"{ROOT}/results/marson2025_{run.split('_')[0]}*perturbation_results_{run.split('_')[-1]}") \
            + glob.glob(f"{ROOT}/results/marson2025_*{run}*")
        rd = next((c for c in cands if os.path.isdir(c)), None)
        if rd is None:
            continue
        M, genes = load_matrix(rd, args.cellset)
        if M is None:
            continue

        Z0 = zscore(M)
        net0 = panel_net(Z0, genes)
        rows = [report("as-is", net0, None, w)]

        Zq = zscore(M, q=args.q)
        rows.append(report(f"trim q={args.q}", panel_net(Zq, genes), None, w))

        flag, med, mad = flag_outliers(net0, args.k)
        Zf = zscore(M, keep=(~flag).values)
        rows.append(report(f"excl {int(flag.sum())} flagged", panel_net(Zf, genes), None, w))

        for r in rows:
            r.update(run=run, cellset=args.cellset, n_flagged=int(flag.sum()))
        allrows += rows
        print(f"\n=== {run} / {args.cellset}   ({len(M)} perturbations, {len(genes)} genes) ===")
        print(f"{'variant':20s} {'min':>8s} {'max':>8s} {'|min|/max':>9s} {'sd':>7s} {'median':>8s} {'rho':>7s}")
        for r in rows:
            print(f"{r['variant']:20s} {r['min']:>+8.2f} {r['max']:>+8.2f} {r['asym']:>9.1f} "
                  f"{r['sd']:>7.3f} {r['median']:>+8.3f} {r['rho']:>+7.3f}")
        if flag.sum():
            print(f"  flagged at >{args.k} MAD (median {med:+.3f}, MAD {mad:.3f}): "
                  + ", ".join(sorted(flag[flag].index.str.replace(r"\+ctrl", "", regex=True))))

    if args.out or args.all:
        out = args.out or f"{HERE}/trimmed_reference_{args.cellset}.csv"
        pd.DataFrame(allrows).to_csv(out, index=False, float_format="%.5f")
        print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
