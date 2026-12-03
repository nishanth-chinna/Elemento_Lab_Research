#!/usr/bin/env python
"""Two follow-ups to the null panel result.

(1) CP10k hypothesis for the Q1 anti-correlation. If CP10k normalisation drives it, then for
    low-expressed genes the MODEL should track perturbation strength positively while the
    TRUTH tracks it negatively: a strong perturbation raises abundant genes, which
    mechanically lowers every near-zero gene's CP10k. Also checks the compositional
    signature directly (low-expressed vs high-expressed mean delta_p across perturbations).

(2) Panel restricted to its high-expression members, scored against an EXPRESSION-MATCHED
    random-gene null. The earlier random-gene null was unmatched, so a high-expression
    subset would beat it just by being abundant. Matching removes that confound.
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


def load(pred_path: str, pp: str):
    import pyarrow.parquet as pq

    P = Path(pp)
    m = json.loads((P / "meta.json").read_text())
    genes = m["genes"]
    ctxn = {v: k for k, v in m["context_to_id"].items()}
    pertn = {v: k for k, v in m["pert_to_id"].items()}
    ci = np.load(P / "ctx_ids.npy"); pi = np.load(P / "pert_ids.npy")
    key = {(ctxn[c], pertn[p]): i for i, (c, p) in enumerate(zip(ci.tolist(), pi.tolist()))}
    t = pq.read_table(pred_path).to_pandas()
    rows = np.array([key[(c, p)] for c, p in zip(t["context"], t["perturbation"])])
    pred = np.vstack([np.asarray(x, dtype=np.float32) for x in t["delta_p_pred"]])
    true = np.asarray(np.load(P / "delta_p.npy", mmap_mode="r")[rows], dtype=np.float32)
    ctrl = np.load(P / "ctrl_means.npy").mean(axis=0)
    return genes, pred, true, ctrl, t["context"].to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--preprocessed", required=True)
    ap.add_argument("--n-null", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    genes, pred, true, ctrl, ctxs = load(a.predictions, a.preprocessed)
    gi = {g: i for i, g in enumerate(genes)}
    rng = np.random.default_rng(a.seed)
    n_rows, n_genes = pred.shape
    print(f"{n_rows} held-out rows, {n_genes} genes\n")

    # expression quintiles over the whole axis
    q = np.quantile(ctrl, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    quint = np.clip(np.searchsorted(q, ctrl, side="right") - 1, 0, 4)

    # ================= (1) CP10k hypothesis ======================================
    print("=" * 74)
    print("(1) CP10k hypothesis for the Q1 anti-correlation")
    print("=" * 74)
    # perturbation strength: genome-wide mean |true delta_p| per row
    strength = np.abs(true).mean(axis=1)
    hi = np.where(quint == 4)[0]
    lo = np.where(quint == 0)[0]
    print(f"  strength = genome-wide mean |true delta_p| per row (Q1 n={lo.size}, Q5 n={hi.size})")
    print()
    print("  PREDICTION of the hypothesis: for Q1 genes, pred tracks strength POSITIVELY")
    print("  while true tracks it NEGATIVELY.\n")
    print(f"  {'quintile':10} {'rho(pred_mean, strength)':>26} {'rho(true_mean, strength)':>26}")
    for k in range(5):
        cols = np.where(quint == k)[0]
        rp = spearman(pred[:, cols].mean(axis=1), strength)
        rt = spearman(true[:, cols].mean(axis=1), strength)
        print(f"  Q{k+1:<9} {rp:>26.4f} {rt:>26.4f}")

    # compositional signature: do low- and high-expressed means move oppositely?
    print()
    lo_mean, hi_mean = true[:, lo].mean(axis=1), true[:, hi].mean(axis=1)
    print(f"  compositional check on TRUTH: rho(Q1 mean delta_p, Q5 mean delta_p) = "
          f"{spearman(lo_mean, hi_mean):+.4f}")
    print(f"    (a CP10k constraint predicts NEGATIVE: abundant genes up => near-zero down)")
    lp, hp = pred[:, lo].mean(axis=1), pred[:, hi].mean(axis=1)
    print(f"  same on PREDICTIONS:                                       "
          f"{spearman(lp, hp):+.4f}")

    # ================= (2) high-expression panel, matched null ====================
    print()
    print("=" * 74)
    print("(2) Panel subsets vs an EXPRESSION-MATCHED random-gene null")
    print("=" * 74)
    panel = [g for g in PUB39 if g in gi]
    pe = np.array([ctrl[gi[g]] for g in panel])
    med = np.median(ctrl)
    subsets = {
        "all 35": panel,
        "high-expr (> axis median)": [g for g in panel if ctrl[gi[g]] > med],
        "top-2-quintile": [g for g in panel if quint[gi[g]] >= 3],
        "low-expr (<= axis median)": [g for g in panel if ctrl[gi[g]] <= med],
    }
    # deciles for matching
    dq = np.quantile(ctrl, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(dq, ctrl, side="right") - 1, 0, 9)
    by_dec = {d: np.where(dec == d)[0] for d in range(10)}

    for name, sub in subsets.items():
        if len(sub) < 5:
            print(f"\n  [{name}] only {len(sub)} genes, skipped"); continue
        cols = np.array([gi[g] for g in sub])
        s_pred, s_true = pred[:, cols].mean(axis=1), true[:, cols].mean(axis=1)
        obs = spearman(s_pred, s_true)

        shuf = [spearman(s_pred[rng.permutation(n_rows)], s_true) for _ in range(a.n_null)]
        # expression-matched random sets: one draw per panel gene from its own decile
        want = [dec[c] for c in cols]
        matched = []
        for _ in range(a.n_null // 4):
            pick = np.array([rng.choice(by_dec[d]) for d in want])
            matched.append(spearman(pred[:, pick].mean(axis=1), true[:, pick].mean(axis=1)))
        matched = np.array([x for x in matched if np.isfinite(x)])
        shuf = np.array([x for x in shuf if np.isfinite(x)])

        print(f"\n  [{name}] {len(sub)} genes, median expr {np.median(ctrl[cols]):.3f}")
        print(f"    observed                        {obs:+.4f}")
        print(f"    shuffled-perturbation null      {shuf.mean():+.4f} +/- {shuf.std(ddof=1):.4f}"
              f"   p={(int((shuf>=obs).sum())+1)/(shuf.size+1):.4f}"
              f"   z={(obs-shuf.mean())/shuf.std(ddof=1):+.2f}")
        if matched.size:
            print(f"    EXPRESSION-MATCHED random null  {matched.mean():+.4f} +/- "
                  f"{matched.std(ddof=1):.4f}"
                  f"   p={(int((matched>=obs).sum())+1)/(matched.size+1):.4f}"
                  f"   z={(obs-matched.mean())/matched.std(ddof=1):+.2f}")


if __name__ == "__main__":
    main()
