#!/usr/bin/env python3
"""All SIX of PIE's native metrics, for PIE and three baselines, via pie's own score().

Rather than reimplement the metrics, each baseline is packaged as a `ScoringInputs` with
its own (p_de, lfc_pred, delta_p_pred) and passed through `pie.metrics.score`, so every
number comes from exactly the code that produced PIE's reported values.

  mean       per-context average training response: DE frequency -> p_de,
             mean LFC -> lfc_pred, mean delta_p -> delta_p_pred
  no_change  zeros everywhere (predict the control: no perturbation effect)
  linear     three ridges (DE indicator, LFC, delta_p) from the perturbed gene's loadings
             on the top PCs of the training delta_p matrix

delta_p is pseudobulk(ctx,pert) - control_mean(ctx) in log1p-CP10k space
(pie/prep/labels.py), i.e. the SAME quantity as GEARS' delta -- not a probability.
"""
from __future__ import annotations
import os
import argparse, json
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
OUT = ROOT / "results/cd4_perturb/analysis/comparison"


class _Ridge:
    def __init__(self, alpha=1.0): self.alpha = alpha
    def fit(self, X, Y):
        X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64)
        self.xm, self.ym = X.mean(0), Y.mean(0)
        Xc = X - self.xm
        self.W = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(Xc.shape[1]), Xc.T @ (Y - self.ym))
        return self
    def predict(self, X): return (np.asarray(X, np.float64) - self.xm) @ self.W + self.ym


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prep", default=str(ROOT / "data/pie_data/cd4_perturb_wide_sorted/preprocessed/cd4_perturb"))
    ap.add_argument("--splits", default=str(ROOT / "data/pie_data/cd4_perturb_wide_sorted/splits_shared"))
    ap.add_argument("--pred", default=str(ROOT / "results/cd4_perturb/pie/cd4_perturb_shared_lr1e4_30k/eval/val_heldout/predictions_best_auprc.parquet"))
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--npc", type=int, default=30)
    ap.add_argument("--out", default=str(OUT / "tables" / "pie_all_metrics_vs_baselines.csv"))
    a = ap.parse_args()

    import pandas as pd, pyarrow.parquet as pq
    from pie.metrics import ScoringInputs, score

    P = Path(a.prep)
    m = json.loads((P / "meta.json").read_text())
    genes = m["genes"]
    ctxn = {v: k for k, v in m["context_to_id"].items()}
    pertn = {v: k for k, v in m["pert_to_id"].items()}
    ci = np.load(P / "ctx_ids.npy"); pi = np.load(P / "pert_ids.npy")
    key = {(ctxn[c], pertn[p]): i for i, (c, p) in enumerate(zip(ci.tolist(), pi.tolist()))}
    rows_for = lambda f: np.array(sorted(
        key[(k.split(".", 1)[1], p)] for k, v in json.loads(Path(f).read_text()).items()
        for p in v if (k.split(".", 1)[1], p) in key))
    tr = rows_for(Path(a.splits) / "train.json")

    fdr_m = np.load(P / "fdr.npy", mmap_mode="r")
    tst_m = np.load(P / "tested.npy", mmap_mode="r")
    lfc_m = np.load(P / "lfc_true.npy", mmap_mode="r")
    dp_m = np.load(P / "delta_p.npy", mmap_mode="r")
    ctrl = np.load(P / "ctrl_means.npy")
    G = len(genes)

    # ---- per-context training averages ----
    ids = sorted({int(c) for c in ci[tr]})
    acc = {c: dict(de=np.zeros(G), ts=np.zeros(G), lf=np.zeros(G), ln=np.zeros(G),
                   dp=np.zeros(G), n=0) for c in ids}
    for s in range(0, tr.size, 512):
        idx = tr[s:s + 512]
        t = tst_m[idx].astype(bool)
        l = np.asarray(lfc_m[idx], np.float32)
        d = (np.asarray(fdr_m[idx], np.float32) < a.fdr) & t & ~np.isnan(l)
        dp = np.asarray(dp_m[idx], np.float64)
        for c in np.unique(ci[idx]):
            k = ci[idx] == int(c); A = acc[int(c)]
            A["de"] += d[k].sum(0); A["ts"] += t[k].sum(0)
            A["lf"] += np.where(d[k], np.nan_to_num(l[k]), 0).sum(0); A["ln"] += d[k].sum(0)
            A["dp"] += dp[k].sum(0); A["n"] += int(k.sum())
    MEAN = {c: dict(p=acc[c]["de"] / np.maximum(acc[c]["ts"], 1),
                    lfc=acc[c]["lf"] / np.maximum(acc[c]["ln"], 1),
                    dp=acc[c]["dp"] / max(acc[c]["n"], 1)) for c in ids}
    print(f"  train rows {tr.size}; contexts {[ctxn[c] for c in ids]}")

    # ---- gene-space features + per-context ridges ----
    rng = np.random.default_rng(0)
    sub = np.sort(tr[rng.permutation(tr.size)[:1500]]) if tr.size > 1500 else np.sort(tr)
    Dtr = np.asarray(dp_m[sub], np.float32)
    Z = (Dtr - Dtr.mean(0)) / (Dtr.std(0) + 1e-8)
    Zc = Z.T.astype(np.float64) - Z.T.mean(0)
    U, S, _ = np.linalg.svd(Zc, full_matrices=False)
    GF = (U[:, :a.npc] * S[:a.npc])
    gi_name = {g: i for i, g in enumerate(genes)}
    LIN = {}
    for c in ids:
        rws = tr[ci[tr] == c]
        gl = [(int(i), gi_name[pertn[int(pi[i])]]) for i in rws if pertn[int(pi[i])] in gi_name]
        if len(gl) < 50: continue
        ri = np.array([x[0] for x in gl]); fi = np.array([x[1] for x in gl])
        X = GF[fi]; mu, sd = X.mean(0), X.std(0) + 1e-8; Xs = (X - mu) / sd
        srt = np.argsort(ri); ri_s = ri[srt]; Xs = Xs[srt]
        t = tst_m[ri_s].astype(bool); l = np.asarray(lfc_m[ri_s], np.float64)
        de = (np.asarray(fdr_m[ri_s], np.float32) < a.fdr) & t & ~np.isnan(l)
        LIN[c] = (_Ridge().fit(Xs, de.astype(np.float64)),
                  _Ridge().fit(Xs, np.where(de, np.nan_to_num(l), 0.0)),
                  _Ridge().fit(Xs, np.asarray(dp_m[ri_s], np.float64)), mu, sd)
        print(f"  linear [{ctxn[c]}] fitted on {len(gl)} train perturbations")

    # ---- held-out rows ----
    t_ = pq.read_table(a.pred).to_pandas()
    rows = np.array([key[(c, p)] for c, p in zip(t_.context, t_.perturbation)])
    tested = np.asarray(tst_m[rows], bool)
    fdr = np.asarray(fdr_m[rows], np.float32)
    base = dict(dataset=m["dataset"], genes=list(genes),
                contexts=[str(c) for c in t_.context], perts=[str(p) for p in t_.perturbation],
                de_true=(fdr < a.fdr) & tested, tested=tested,
                lfc_true=np.asarray(lfc_m[rows], np.float64),
                delta_p_true=np.asarray(dp_m[rows], np.float32),
                ctrl_means=np.asarray(ctrl, np.float32)[np.asarray(ci[rows], np.int64)])
    cid = np.asarray(ci[rows], np.int64)
    stack = lambda f: np.stack([f(int(c), i) for i, c in enumerate(cid)]).astype(np.float32)

    preds = {
        "PIE": (np.stack([np.asarray(x, np.float32) for x in t_.p_de]),
                np.stack([np.asarray(x, np.float32) for x in t_.lfc_pred]),
                np.stack([np.asarray(x, np.float32) for x in t_.delta_p_pred])),
        "mean": (stack(lambda c, i: MEAN[c]["p"]), stack(lambda c, i: MEAN[c]["lfc"]),
                 stack(lambda c, i: MEAN[c]["dp"])),
        "no_change": (np.zeros((rows.size, G), np.float32),) * 3,
    }
    if LIN:
        def _lin(j, c, i):
            g = pertn[int(pi[rows[i]])]
            if c not in LIN or g not in gi_name: return np.zeros(G)
            rg, mu, sd = LIN[c][j], LIN[c][3], LIN[c][4]
            return rg.predict(((GF[gi_name[g]] - mu) / sd)[None])[0]
        preds["linear"] = (stack(lambda c, i: _lin(0, c, i)),
                           stack(lambda c, i: _lin(1, c, i)),
                           stack(lambda c, i: _lin(2, c, i)))

    out = []
    for name, (p_de, lfc, dp) in preds.items():
        r = score([ScoringInputs(p_de=p_de, lfc_pred=lfc, delta_p_pred=dp, **base)])
        for k, v in r.context_mean.items():
            out.append({"predictor": name, "metric": k, "value": v})
        print(f"  scored {name}")
    D = pd.DataFrame(out).pivot(index="metric", columns="predictor", values="value")
    cols = [c for c in ["PIE", "mean", "no_change", "linear"] if c in D.columns]
    D = D[cols].round(4)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    D.to_csv(a.out)
    print("\n" + D.to_string())
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
