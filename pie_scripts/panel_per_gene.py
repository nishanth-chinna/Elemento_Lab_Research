#!/usr/bin/env python
"""Per-panel-gene predictability, scored against EXPRESSION-MATCHED peers.

A raw per-gene Spearman is not interpretable: predictability tracks expression
(rho = +0.366 genome-wide), so a gene at +0.20 may be unremarkable for its abundance.
For each panel gene this reports z against the distribution of per-gene rho among genes in
the SAME expression decile, plus a per-context breakdown to separate real signal from one
lucky context. Bonferroni over 35 genes needs |z| >~ 2.9.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PUB39 = [
    "CXCL13", "PDCD1", "ALOX5AP", "FKBP5", "RBPJ", "NR3C1", "ID2", "ITM2A", "CCL4",
    "IRAG2", "RNF19A", "MTHFD2", "IFNG", "YWHAQ", "SMCO4", "RGS2", "RGS1", "IL6ST",
    "TOX", "BTLA", "CD200", "ZBED2", "TNFSF8", "CTLA4", "SNX9", "COTL1", "ITPR1",
    "DUSP4", "NAP1L4", "IL21", "CREG1", "SRGN", "DTHD1", "PTPN13", "TMEM243",
]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--preprocessed", required=True)
    ap.add_argument("--per-decile", type=int, default=400, help="peers sampled per decile")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import pandas as pd
    import pyarrow.parquet as pq

    P = Path(a.preprocessed)
    m = json.loads((P / "meta.json").read_text())
    genes = m["genes"]; gi = {g: i for i, g in enumerate(genes)}
    ctxn = {v: k for k, v in m["context_to_id"].items()}
    pertn = {v: k for k, v in m["pert_to_id"].items()}
    ci = np.load(P / "ctx_ids.npy"); pi = np.load(P / "pert_ids.npy")
    key = {(ctxn[c], pertn[p]): i for i, (c, p) in enumerate(zip(ci.tolist(), pi.tolist()))}
    t = pq.read_table(a.predictions).to_pandas()
    rows = np.array([key[(c, p)] for c, p in zip(t["context"], t["perturbation"])])
    pred = np.vstack([np.asarray(x, dtype=np.float32) for x in t["delta_p_pred"]])
    true = np.asarray(np.load(P / "delta_p.npy", mmap_mode="r")[rows], dtype=np.float32)
    ctrl = np.load(P / "ctrl_means.npy").mean(axis=0)
    ctxs = t["context"].to_numpy()
    n = pred.shape[0]
    print(f"{n} held-out rows, {len(genes)} genes, contexts {sorted(set(ctxs))}")
    print(f"SE of a Spearman at n={n} is ~{1/np.sqrt(n-3):.4f}\n")

    # expression deciles and a peer sample per decile
    dq = np.quantile(ctrl, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(dq, ctrl, side="right") - 1, 0, 9)
    rng = np.random.default_rng(a.seed)
    panel_cols = {g: gi[g] for g in PUB39 if g in gi}
    peers: dict[int, np.ndarray] = {}
    for d in range(10):
        pool = np.setdiff1d(np.where(dec == d)[0], np.array(list(panel_cols.values())))
        pick = rng.choice(pool, size=min(a.per_decile, pool.size), replace=False)
        peers[d] = np.array([spearman(pred[:, c], true[:, c]) for c in pick])
        peers[d] = peers[d][np.isfinite(peers[d])]

    out = []
    for g, c in panel_cols.items():
        d = int(dec[c])
        pr = peers[d]
        rho = spearman(pred[:, c], true[:, c])
        z = (rho - pr.mean()) / pr.std(ddof=1) if pr.size > 2 else np.nan
        per_ctx = {}
        for cx in sorted(set(ctxs)):
            sel = ctxs == cx
            per_ctx[cx] = spearman(pred[sel, c], true[sel, c])
        out.append({"gene": g, "expr": ctrl[c], "decile": d + 1, "rho": rho,
                    "peer_mean": pr.mean(), "peer_sd": pr.std(ddof=1), "z_vs_peers": z,
                    **{f"rho_{k}": v for k, v in per_ctx.items()}})

    df = pd.DataFrame(out).sort_values("z_vs_peers", ascending=False)
    cols = ["gene", "expr", "decile", "rho", "peer_mean", "z_vs_peers"] + \
           [c for c in df.columns if c.startswith("rho_")]
    print("ranked by z against expression-matched peers (Bonferroni over 35 needs |z|>~2.9)")
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    sig = df[df.z_vs_peers.abs() > 2.9]
    print(f"\n  genes beating their expression peers at |z|>2.9: "
          f"{sig.gene.tolist() if len(sig) else 'NONE'}")
    print(f"  panel median z vs peers: {df.z_vs_peers.median():+.3f} "
          f"(0 = exactly as predictable as equally abundant genes)")
    pos = int((df.z_vs_peers > 0).sum())
    print(f"  genes above their peer mean: {pos}/{len(df)}  "
          f"(binomial p={2*min(pos,len(df)-pos)/len(df):.2f} two-sided, rough)")
    if a.out:
        df.to_csv(a.out, index=False); print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
