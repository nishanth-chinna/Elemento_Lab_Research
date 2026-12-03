#!/usr/bin/env python
"""
Proof of concept: rank screened perturbations by their effect in LUAD space, using
OT-transported measured cells. No model in the loop.

    python score_transported.py --run results/ot_final_reg0005

Per perturbation: mean panel score over its transported cells, minus the same over the
transported controls, then z-scored across perturbations so the scale matches the existing
predict-script readout. net = z(dmem_eff) - z(dexhaust).

Validation is the open problem, not the scoring. Only 6 of the 59 labelled candidates
(BATF, HAVCR2, ICOS, LAG3, PDCD1, ZAP70) were actually perturbed in the screen, so a
correlation against EXPECTED_DIRECTION is not available -- n=6 needs |rho|>0.8. What this
script CAN check is whether transport changes the ranking at all: it recomputes the same
net score from the untransported screen cells and correlates the two. Reading:
  rho ~ 1   transport is a relabelling, OT adds nothing
  rho ~ 0   transport rewrites the ranking, and nothing here says which version is right
  in between  transport reorders some perturbations, which is the interesting case
Deciding which is correct needs the CD8 stim<->nostim test, where both sides are measured.
"""
import argparse
import ast
import os

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = "/athena/cayuga_0014/scratch/nic4030"
PANELS = {
    "cyto":     ["PRF1", "GNLY", "NKG7", "GZMB", "GZMA", "GZMH", "CST7", "CTSW", "IFNG"],
    "mem_eff":  ["IL7R", "CXCR3", "TBX21", "IFNG", "TNF", "CCL3", "CCL4", "GZMK", "CD40LG"],
    "exhaust":  ["PDCD1", "CXCL13", "TOX", "CTLA4", "TIGIT", "HAVCR2", "LAG3", "ENTPD1",
                 "TNFRSF9", "RGS1", "RGS2", "DUSP4", "BTLA", "CD200", "IL21"],
    "naive_cm": ["CCR7", "TCF7", "LEF1", "SELL", "IL7R", "LTB"],
    "treg":     ["FOXP3", "IL2RA", "CTLA4", "IKZF2", "TNFRSF18", "TIGIT"],
}


def panel_frame(X, genes, panels):
    gi = {g: i for i, g in enumerate(genes)}
    return pd.DataFrame({p: X[:, [gi[g] for g in gs if g in gi]].mean(1)
                         for p, gs in panels.items()})


def per_perturbation(adata, pert_col, panels):
    X = np.asarray(adata.X, dtype=np.float32)
    df = panel_frame(X, list(adata.var_names), panels)
    df["pert"] = adata.obs[pert_col].astype(str).values
    g = df.groupby("pert").mean()
    g["n_cells"] = df.groupby("pert").size()
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=f"{ROOT}/results/ot_final_reg0005")
    ap.add_argument("--condition", default="stim8hr")
    ap.add_argument("--min-cells", type=int, default=50,
                    help="drop perturbations with fewer transported cells than this")
    ap.add_argument("--compare-screen", action="store_true",
                    help="recompute the same score on the UNtransported screen cells")
    args = ap.parse_args()

    pert = ad.read_h5ad(f"{args.run}/transported_perturbed_{args.condition}.h5ad")
    ctrl = ad.read_h5ad(f"{args.run}/transported_{args.condition}_ctrl_to_luad.h5ad")
    col = next(c for c in ("perturbed_gene_name", "condition", "guide_id") if c in pert.obs)
    print(f"perturbed {pert.shape}, ctrl {ctrl.shape}, grouping on '{col}'")

    P = per_perturbation(pert, col, PANELS)
    P = P[P.n_cells >= args.min_cells]
    C = panel_frame(np.asarray(ctrl.X, dtype=np.float32), list(ctrl.var_names), PANELS).mean()

    D = P[list(PANELS)] - C                       # effect vs transported controls
    Z = (D - D.mean()) / D.std()                  # comparable to the predict-script z
    Z["net_mem_eff_minus_exhaust"] = Z["mem_eff"] - Z["exhaust"]
    Z["net_cyto_minus_exhaust"] = Z["cyto"] - Z["exhaust"]
    Z["n_cells"] = P.n_cells
    Z = Z.sort_values("net_mem_eff_minus_exhaust", ascending=False)
    out = f"{args.run}/perturbation_ranking_luad_space.csv"
    Z.to_csv(out)
    print(f"\nranked {len(Z)} perturbations -> {out}")
    print("\n=== top 15 (mem/eff-favouring in LUAD space) ===")
    print(Z.head(15)[["mem_eff", "exhaust", "net_mem_eff_minus_exhaust", "n_cells"]].round(2).to_string())
    print("\n=== bottom 15 ===")
    print(Z.tail(15)[["mem_eff", "exhaust", "net_mem_eff_minus_exhaust", "n_cells"]].round(2).to_string())

    # the 6 labelled genes that were actually screened: positive control, not a statistic
    src = open(f"{ROOT}/scripts/marson2025_scripts/analysis/evaluate_runs.py").read()
    ed = next(ast.literal_eval(n.value) for n in ast.parse(src).body
              if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "EXPECTED_DIRECTION")
    lab = {k: v for k, v in ed.items() if v[0] in ("FAV", "UNF") and k in Z.index}
    print(f"\n=== labelled candidates present in the screen (n={len(lab)}) ===")
    for g, v in sorted(lab.items(), key=lambda kv: -Z.loc[kv[0], "net_mem_eff_minus_exhaust"]):
        r = int(Z.index.get_loc(g)) + 1
        print(f"  {g:8s} expected {v[0]:3s} ({v[1]:12s})  net {Z.loc[g,'net_mem_eff_minus_exhaust']:+.2f}  rank {r}/{len(Z)}")

    if args.compare_screen:
        import scanpy as sc, scipy.sparse as sp
        p = f"{ROOT}/data/marson2025_data/marson2025_{args.condition}_preprocessed.h5ad"
        print(f"\nreading {p} for the untransported comparison")
        s = sc.read_h5ad(p)
        genes = [g for g in list(ctrl.var_names) if g in set(s.var_names)]
        sub = s[:, genes]
        a = ad.AnnData(X=sp.csr_matrix(sub.layers["counts"] if "counts" in sub.layers else sub.X),
                       obs=s.obs.copy(), var=sub.var.copy())
        sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
        a.X = np.asarray(a.X.todense(), dtype=np.float32)
        is_ctrl = a.obs["condition"].astype(str).values == "ctrl"
        Cs = panel_frame(a.X[is_ctrl], genes, PANELS).mean()
        Ps = per_perturbation(a[~is_ctrl], col, PANELS)
        Ps = Ps[Ps.n_cells >= args.min_cells]
        Ds = Ps[list(PANELS)] - Cs
        Zs = (Ds - Ds.mean()) / Ds.std()
        Zs["net"] = Zs["mem_eff"] - Zs["exhaust"]
        both = Z.index.intersection(Zs.index)
        r = spearmanr(Z.loc[both, "net_mem_eff_minus_exhaust"], Zs.loc[both, "net"])
        print(f"\n=== transported vs untransported net score, n={len(both)} perturbations ===")
        print(f"  Spearman rho = {r.correlation:+.3f}  (p = {r.pvalue:.2g})")
        for p_ in PANELS:
            rr = spearmanr(Z.loc[both, p_], Zs.loc[both, p_]).correlation
            print(f"    {p_:9s} {rr:+.3f}")


if __name__ == "__main__":
    main()
