#!/usr/bin/env python3
"""Is PIE beating the baselines a model has to beat?

Scores the SAME 1,237 held-out rows with PIE's own metric code (imported, not
reimplemented) under four predictors:

  random          uniform scores            -> the chance floor
  gene-marginal   rank genes by how often they are DE across TRAIN rows; identical ranking
                  for every perturbation, so it knows nothing about the perturbation
  control-expr    rank genes by control mean expression in that context
  PIE             the trained model (from its eval output)

The gene-marginal row is the one that matters: it is perturbation-blind, so anything PIE
gains over it is the part that is actually about the perturbation.
"""
from __future__ import annotations
import os
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
TAB = ROOT / "results/cd4_perturb/analysis/pie/baselines"
FIG = ROOT / "results/cd4_perturb/analysis/pie/baselines/plots"


def rows_for(split_json: Path, key: dict) -> np.ndarray:
    d = json.loads(split_json.read_text())
    out = []
    for k, perts in d.items():
        ctx = k.split(".", 1)[1]
        out += [key[(ctx, p)] for p in perts if (ctx, p) in key]
    return np.array(sorted(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prep", default=str(ROOT / "data/pie_data/cd4_perturb_wide_sorted/preprocessed/cd4_perturb"))
    ap.add_argument("--splits", default=str(ROOT / "data/pie_data/cd4_perturb_wide_sorted/splits_shared"))
    ap.add_argument("--pie-metrics", default=str(ROOT / "results/cd4_perturb/pie/cd4_perturb_shared_lr1e4_30k/eval/val_heldout/metrics_best_auprc.csv"))
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="per-run path; the fixed default collides across runs")
    a = ap.parse_args()

    sys.path.insert(0, str(ROOT / "envs/pie_conda/lib/python3.1/site-packages"))
    from pie.metrics import _binary_average_precision as AP   # exact same op sequence
    import pandas as pd

    P = Path(a.prep)
    m = json.loads((P / "meta.json").read_text())
    ctxn = {v: k for k, v in m["context_to_id"].items()}
    pertn = {v: k for k, v in m["pert_to_id"].items()}
    ci = np.load(P / "ctx_ids.npy"); pi = np.load(P / "pert_ids.npy")
    key = {(ctxn[c], pertn[p]): i for i, (c, p) in enumerate(zip(ci.tolist(), pi.tolist()))}
    tr = rows_for(Path(a.splits) / "train.json", key)
    va = rows_for(Path(a.splits) / "val.json", key)
    print(f"  train rows {tr.size}   val rows {va.size}   genes {m['num_genes']}")

    fdr_m = np.load(P / "fdr.npy", mmap_mode="r")
    tst_m = np.load(P / "tested.npy", mmap_mode="r")
    lfc_m = np.load(P / "lfc_true.npy", mmap_mode="r")
    G = m["num_genes"]

    # ---- gene-marginal DE frequency from TRAIN rows, PER CONTEXT (chunked) ----
    # per-context keeps it consistent with the control-expression and mean-effect baselines,
    # which are both context-specific; the pooled version is kept for comparison
    ctxids = sorted({int(c) for c in ci[tr]})
    zer = lambda: {c: np.zeros(G, np.float64) for c in ctxids}
    de_n, ts_n, lfc_sum, lfc_n = zer(), zer(), zer(), zer()
    de_nP = np.zeros(G, np.float64); ts_nP = np.zeros(G, np.float64)
    for s in range(0, tr.size, 512):
        idx = tr[s:s+512]
        tt = tst_m[idx].astype(bool)
        l = np.asarray(lfc_m[idx], dtype=np.float32)
        d = (np.asarray(fdr_m[idx], dtype=np.float32) < a.fdr) & tt & ~np.isnan(l)
        de_nP += d.sum(0); ts_nP += tt.sum(0)
        for c in np.unique(ci[idx]):
            mk = ci[idx] == int(c)
            de_n[int(c)] += d[mk].sum(0); ts_n[int(c)] += tt[mk].sum(0)
            lfc_sum[int(c)] += np.where(d[mk], np.nan_to_num(l[mk]), 0).sum(0)
            lfc_n[int(c)] += d[mk].sum(0)
    freq = {c: de_n[c] / np.maximum(ts_n[c], 1) for c in ctxids}
    mean_lfc = {c: lfc_sum[c] / np.maximum(lfc_n[c], 1) for c in ctxids}
    freq_pooled = de_nP / np.maximum(ts_nP, 1)
    for c in ctxids:
        print(f"  gene-marginal DE freq [{ctxn[c]:9}] median {np.median(freq[c]):.4f}")
    print(f"  gene-marginal DE freq [pooled   ] median {np.median(freq_pooled):.4f}")

    ctrl = np.load(P / "ctrl_means.npy")
    rng = np.random.default_rng(a.seed)
    rec = []
    for s in range(0, va.size, 256):
        idx = va[s:s+256]
        t = tst_m[idx].astype(bool)
        l = np.asarray(lfc_m[idx], dtype=np.float32)
        d = (np.asarray(fdr_m[idx], dtype=np.float32) < a.fdr) & t & ~np.isnan(l)
        for r in range(idx.size):
            tt, dd = t[r], d[r]
            lab = dd[tt]
            if not lab.any() or lab.all():
                continue
            cid = int(ci[idx[r]]); cx = ctxn[cid]
            rec.append({
                "context": cx,
                "random":        AP(rng.random(tt.sum()).astype(np.float32), lab),
                "gene_marginal": AP(freq[cid][tt].astype(np.float32), lab),
                "gene_marginal_pooled": AP(freq_pooled[tt].astype(np.float32), lab),
                "control_expr":  AP(ctrl[m["context_to_id"][cx]][tt].astype(np.float32), lab),
                # direction: can a perturbation-blind sign beat 0.5?
                "dir_marginal":  float((np.sign(l[r][dd]) == np.sign(mean_lfc[cid][dd])).mean()) if dd.any() else np.nan,
            })
    B = pd.DataFrame(rec)
    print(f"  scored {len(B)} rows")

    pie = pd.read_csv(a.pie_metrics)
    pie_all = pie[pie.context == "all"].iloc[0]
    summary = []
    for cx in ["rest", "stim8hr", "stim48hr", "all"]:
        sub = B if cx == "all" else B[B.context == cx]
        pr = pie[pie.context == cx].iloc[0]
        summary.append({
            "context": cx, "n": len(sub),
            "random": sub.random.mean(), "control_expr": sub.control_expr.mean(),
            "gene_marginal": sub.gene_marginal.mean(),
            "gene_marginal_pooled": sub.gene_marginal_pooled.mean(), "PIE": pr.binary_auprc,
            "PIE_over_marginal": pr.binary_auprc / sub.gene_marginal.mean(),
            "dir_marginal": sub.dir_marginal.mean(), "PIE_direction": pr.direction_match,
        })
    S = pd.DataFrame(summary).round(4)
    (TAB / 'tables').mkdir(parents=True, exist_ok=True)
    dest = Path(a.out) if getattr(a, "out", None) else TAB / "tables" / "pie_vs_baselines.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    S.to_csv(dest, index=False)
    print("\n" + S.to_string(index=False))
    print(f"\nwrote {dest}")
    return S, B


if __name__ == "__main__":
    main()
