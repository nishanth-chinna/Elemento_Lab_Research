#!/usr/bin/env python
"""Rank-based panel scoring that can actually see the exhaustion genes.

AUCell at the standard maxRank (5% of genes) sees only 5-7 of the 35 panel genes on a DENSE
pseudobulk profile and contributes exactly 0 for the rest -- every checkpoint marker
(CTLA4 2386, PDCD1 6301, TOX 9604, CXCL13 11835) is outside it. So this sweeps maxRank and
adds a non-truncating alternative:

  delta-AUCell(maxRank)  AUCell(ctrl+delta) - AUCell(ctrl), at several maxRank values
  mean-normalised-rank   mean over panel genes of 1 - rank/G, truncating nothing

Each is scored predicted-vs-true across held-out perturbations against a
shuffled-perturbation null and an expression-decile-matched random-gene null.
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


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def ranks_desc(profile: np.ndarray) -> np.ndarray:
    """(n, G) -> 1-based rank of every gene, 1 = highest expressed, per row."""
    n, g = profile.shape
    out = np.empty((n, g), dtype=np.int32)
    for i in range(n):
        order = np.argsort(-profile[i], kind="stable")
        out[i, order] = np.arange(1, g + 1, dtype=np.int32)
    return out


def aucell_from_ranks(rank: np.ndarray, cols: np.ndarray, max_rank: int) -> np.ndarray:
    r = rank[:, cols].astype(np.int64)
    inside = r <= max_rank
    contrib = np.where(inside, max_rank - r + 1, 0)
    return contrib.sum(axis=1) / (max_rank * len(cols))


def mean_norm_rank(rank: np.ndarray, cols: np.ndarray, n_genes: int) -> np.ndarray:
    """Mean over the set of 1 - rank/G: higher = the set sits higher. Truncates nothing."""
    return (1.0 - rank[:, cols] / n_genes).mean(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--preprocessed", required=True)
    ap.add_argument("--n-null", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import pyarrow.parquet as pq

    P = Path(a.preprocessed)
    m = json.loads((P / "meta.json").read_text())
    genes = m["genes"]; G = len(genes); gi = {g: i for i, g in enumerate(genes)}
    ctxn = {v: k for k, v in m["context_to_id"].items()}
    pertn = {v: k for k, v in m["pert_to_id"].items()}
    cid = np.load(P / "ctx_ids.npy"); pid = np.load(P / "pert_ids.npy")
    key = {(ctxn[c], pertn[p]): i for i, (c, p) in enumerate(zip(cid.tolist(), pid.tolist()))}
    t = pq.read_table(a.predictions).to_pandas()
    rows = np.array([key[(c, p)] for c, p in zip(t["context"], t["perturbation"])])
    pred = np.vstack([np.asarray(x, dtype=np.float32) for x in t["delta_p_pred"]])
    true = np.asarray(np.load(P / "delta_p.npy", mmap_mode="r")[rows], dtype=np.float32)
    ctrl_all = np.load(P / "ctrl_means.npy")
    ctx_row = {k: v for k, v in m["context_to_id"].items()}
    ctxs = t["context"].to_numpy()

    panel = [g for g in PUB39 if g in gi]
    pcols = np.array([gi[g] for g in panel])
    mean_expr = ctrl_all.mean(axis=0)
    dq = np.quantile(mean_expr, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(dq, mean_expr, side="right") - 1, 0, 9)
    by_dec = {d: np.where(dec == d)[0] for d in range(10)}
    want = [int(dec[c]) for c in pcols]
    rng = np.random.default_rng(a.seed)

    MAXRANKS = [732, 2000, 5000, G]
    print(f"{len(t)} held-out rows, G={G}, panel={len(panel)} genes")
    print(f"maxRank sweep: {MAXRANKS}  (732 = the standard 5%)\n")

    for cx in sorted(set(ctxs)):
        sel = ctxs == cx
        n = int(sel.sum())
        base = ctrl_all[ctx_row[cx]]
        rk_ctrl = ranks_desc(base[None, :])
        rk_pred = ranks_desc(base[None, :] + pred[sel])
        rk_true = ranks_desc(base[None, :] + true[sel])
        print(f"[{cx}] n={n}")
        inside = int((rk_ctrl[0, pcols] <= 732).sum())
        print(f"   panel genes inside the standard maxRank=732: {inside}/{len(panel)}")

        for mr in MAXRANKS:
            c0 = aucell_from_ranks(rk_ctrl, pcols, mr)[0]
            dp = aucell_from_ranks(rk_pred, pcols, mr) - c0
            dt = aucell_from_ranks(rk_true, pcols, mr) - c0
            obs = spearman(dp, dt)
            shuf = np.array([spearman(dp[rng.permutation(n)], dt) for _ in range(a.n_null)])
            matched = []
            for _ in range(a.n_null // 4):
                pick = np.array([rng.choice(by_dec[d]) for d in want])
                b0 = aucell_from_ranks(rk_ctrl, pick, mr)[0]
                matched.append(spearman(aucell_from_ranks(rk_pred, pick, mr) - b0,
                                        aucell_from_ranks(rk_true, pick, mr) - b0))
            matched = np.array([x for x in matched if np.isfinite(x)])
            zs = (obs - shuf.mean()) / shuf.std(ddof=1)
            zm = ((obs - matched.mean()) / matched.std(ddof=1)) if matched.size > 2 else np.nan
            tag = "deltaAUCell mr=%s" % ("G(all)" if mr == G else mr)
            print(f"   {tag:22} obs={obs:+.4f}  shuffled z={zs:+.2f} "
                  f"p={(int((shuf>=obs).sum())+1)/(shuf.size+1):.3f}   matched z={zm:+.2f}")

        # non-truncating rank score
        dp = mean_norm_rank(rk_pred, pcols, G) - mean_norm_rank(rk_ctrl, pcols, G)[0]
        dt = mean_norm_rank(rk_true, pcols, G) - mean_norm_rank(rk_ctrl, pcols, G)[0]
        obs = spearman(dp, dt)
        shuf = np.array([spearman(dp[rng.permutation(n)], dt) for _ in range(a.n_null)])
        matched = []
        for _ in range(a.n_null // 4):
            pick = np.array([rng.choice(by_dec[d]) for d in want])
            b0 = mean_norm_rank(rk_ctrl, pick, G)[0]
            matched.append(spearman(mean_norm_rank(rk_pred, pick, G) - b0,
                                    mean_norm_rank(rk_true, pick, G) - b0))
        matched = np.array([x for x in matched if np.isfinite(x)])
        zs = (obs - shuf.mean()) / shuf.std(ddof=1)
        zm = ((obs - matched.mean()) / matched.std(ddof=1)) if matched.size > 2 else np.nan
        print(f"   {'mean-norm-rank (no trunc)':22} obs={obs:+.4f}  shuffled z={zs:+.2f} "
              f"p={(int((shuf>=obs).sum())+1)/(shuf.size+1):.3f}   matched z={zm:+.2f}")
        print()


if __name__ == "__main__":
    main()
