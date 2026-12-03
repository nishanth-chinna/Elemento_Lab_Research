#!/usr/bin/env python
"""
Transport the model's SAVED predictions from Marson space into LUAD space, then rank.

The idea: the model is in-distribution on Marson control cells, so use it there, and let
OT carry the predicted expression across the domain gap -- instead of applying the model
directly to LUAD cells, which is the out-of-distribution step the current pipeline takes.

Nothing is predicted here. It reads what the predict run already wrote:

    <run>/marson2025_ctrl/signature_pert_results/gene_scores/<PERT>+ctrl_gene_scores.csv
        gene, gene_type, ctrl_mean, pred_mean, delta      (41 signature genes)
    <run>/marson2025_ctrl/signature_pert_results/Marson_ctrl_{REEP5,EMC7}_baseline_gene_scores.csv

Because those files carry only the 41 signature genes, the transport map is fitted in that
41-gene space rather than the 2000-HVG PCA space used by ot_ctrl_to_luad.py. That is the
whole point of this variant: it needs no re-run. Two consequences to keep in mind:

  1. A 41-gene space is a thin representation for an OT cost. It is defensible here only
     because those genes are also the readout.
  2. The saved predictions are MEANS over the cell pool, and the map is non-linear, so
     transporting the mean is not the same as transporting cells and averaging:
     T(mean) != mean(T(cells)). For a proof of concept that is acceptable; the per-cell
     version needs the Marson prediction step re-run with full-gene output saved.

All four predict-script modes work here, because the REEP5/EMC7 baselines are themselves
saved predictions and get transported through the same map:

    raw      pred - transported Marson ctrl mean
    reep5    pred - transported REEP5-knockout prediction
    emc7     pred - transported EMC7-knockout prediction
    zscore   per gene, z across the perturbation cohort, then panel means

Normalisation note: each dataset is normalised over ITS OWN full gene space, matching how
the predict script produced ctrl_mean/pred_mean, rather than over the shared intersection
as ot_ctrl_to_luad.py does. Mixing the two would put the predictions on a different scale
from the cells the map was fitted on.

    python transport_predictions.py --run results/marson2025_stim8hr_perturbation_results_5e-6
"""
import argparse
import glob
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ot_ctrl_to_luad import CD4_SIGNATURES, SIGNATURE_GENES, OTBarycentricMap  # noqa: E402

ROOT = "/athena/cayuga_0014/scratch/nic4030"
NETS = [("cyto", "exhaust"), ("mem_eff", "exhaust"), ("naive_cm", "exhaust"),
        ("mem_eff", "treg"), ("naive_cm", "treg")]
EPS = 1e-9


def log(msg):
    print(msg, flush=True)


def load_cells(path, genes, label):
    """log1p(CP10K) over the object's OWN gene space, then subset to `genes`."""
    a = sc.read_h5ad(path)
    if label == "marson":
        a = a[a.obs["condition"].astype(str) == "ctrl"].copy()
    X = a.layers["counts"] if "counts" in a.layers else a.X
    b = ad.AnnData(X=sp.csr_matrix(X), obs=a.obs.copy(), var=a.var.copy())
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)
    missing = [g for g in genes if g not in set(b.var_names)]
    if missing:
        raise SystemExit(f"{label}: signature genes absent: {missing}")
    M = b[:, genes].X
    M = np.asarray(M.todense() if sp.issparse(M) else M, dtype=np.float32)
    log(f"  {label}: {M.shape[0]} cells x {M.shape[1]} signature genes")
    return M


def read_predictions(run, genes):
    """Every saved per-perturbation prediction, as a (n_perts, n_genes) matrix."""
    d = f"{run}/marson2025_ctrl/signature_pert_results"
    files = sorted(glob.glob(f"{d}/gene_scores/*_gene_scores.csv"))
    if not files:
        raise SystemExit(f"no gene_scores under {d}")
    rows, names, ctrl_vec = [], [], None
    for f in files:
        t = pd.read_csv(f).set_index("gene")
        rows.append(t.reindex(genes)["pred_mean"].to_numpy(np.float32))
        names.append(os.path.basename(f).replace("_gene_scores.csv", "").replace("+ctrl", ""))
        if ctrl_vec is None:
            ctrl_vec = t.reindex(genes)["ctrl_mean"].to_numpy(np.float32)
    base = {}
    for tag in ("REEP5", "EMC7"):
        p = f"{d}/Marson_ctrl_{tag}_baseline_gene_scores.csv"
        if os.path.exists(p):
            t = pd.read_csv(p).set_index("gene")
            col = next(c for c in t.columns if c.endswith("pred_mean"))
            base[tag.lower()] = t.reindex(genes)[col].to_numpy(np.float32)
        else:
            log(f"  WARNING: no {tag} baseline at {p}; that mode will be skipped")
    log(f"  predictions: {len(names)} perturbations, baselines: {sorted(base)}")
    return np.vstack(rows), names, ctrl_vec, base


def panel_scores(vec, genes, drop=None):
    gi = {g: i for i, g in enumerate(genes)}
    out = {}
    for p, gs in CD4_SIGNATURES.items():
        idx = [gi[g] for g in gs if g in gi and g != drop]
        out[p] = float(np.mean(vec[idx])) if idx else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=f"{ROOT}/results/marson2025_stim8hr_perturbation_results_5e-6")
    ap.add_argument("--condition", default="stim8hr")
    ap.add_argument("--out-dir", default=f"{ROOT}/results/ot_predictions_stim8hr")
    ap.add_argument("--reg", type=float, default=0.005)
    ap.add_argument("--n-source", type=int, default=2000)
    ap.add_argument("--n-target", type=int, default=2000)
    ap.add_argument("--n-batches", type=int, default=24)
    ap.add_argument("--num-iter-max", type=int, default=2000)
    ap.add_argument("--knn-oos", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    genes = list(SIGNATURE_GENES)
    log("reading cells")
    S = load_cells(f"{ROOT}/data/marson2025_data/marson2025_{args.condition}_preprocessed.h5ad",
                   genes, "marson")
    T = load_cells(f"{ROOT}/data/CD4_LUAD_data/CD4_raw_data.h5ad", genes, "luad")

    # LUAD frame, as in --scale target: keeps the domain offset that OT must model
    mu, sd = T.mean(0), T.std(0) + 1e-8
    Zs, Zt = (S - mu) / sd, (T - mu) / sd

    log(f"fitting OT in the {len(genes)}-gene signature space")
    m = OTBarycentricMap(solver="sinkhorn", reg=args.reg, n_source=args.n_source,
                         n_target=args.n_target, n_batches=args.n_batches,
                         seed=args.seed, num_iter_max=args.num_iter_max).fit(Zs, Zt, log=log)

    log("reading saved predictions")
    P, names, ctrl_vec, base = read_predictions(args.run, genes)

    def transport(M2d):
        Z = (np.atleast_2d(M2d) - mu) / sd
        return m.transform(Z, k=args.knn_oos) * sd + mu

    Pt = transport(P)
    ctrl_t = transport(ctrl_vec)[0]
    base_t = {k: transport(v)[0] for k, v in base.items()}
    np.savez(f"{args.out_dir}/transported_predictions.npz", genes=genes, names=names,
             pred=P, pred_transported=Pt, ctrl=ctrl_vec, ctrl_transported=ctrl_t,
             **{f"base_{k}": v for k, v in base_t.items()})
    log(f"  mean |shift| from transport: {np.abs(Pt - P).mean():.4f}")

    modes = {"raw": Pt - ctrl_t,
             "zscore": (Pt - Pt.mean(0)) / (Pt.std(0) + EPS)}
    for k, v in base_t.items():
        modes[k] = Pt - v

    frames = {}
    for mode, Z in modes.items():
        rows = []
        for i, p in enumerate(names):
            s = panel_scores(Z[i], genes, drop=p)
            for a, b in NETS:
                s[f"{a}_minus_{b}"] = s[a] - s[b]
            s["perturbation"] = p
            rows.append(s)
        df = pd.DataFrame(rows).set_index("perturbation").sort_values(
            "mem_eff_minus_exhaust", ascending=False)
        frames[mode] = df
        f = f"{args.out_dir}/ranking_{args.condition}_{mode}.csv"
        df.to_csv(f)
        log(f"  wrote {f}")

    from scipy.stats import spearmanr
    log("\n=== rank agreement between modes (mem_eff - exhaust) ===")
    ks = list(frames)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            c = frames[a].index.intersection(frames[b].index)
            r = spearmanr(frames[a].loc[c, "mem_eff_minus_exhaust"],
                          frames[b].loc[c, "mem_eff_minus_exhaust"]).correlation
            log(f"  {a:7s} vs {b:7s}  rho {r:+.3f}")
    for mode in ks:
        d = frames[mode]
        log(f"\n=== {mode}: top 10 / bottom 5 ===")
        log(pd.concat([d.head(10), d.tail(5)])[
            ["mem_eff", "exhaust", "mem_eff_minus_exhaust"]].round(3).to_string())


if __name__ == "__main__":
    main()
