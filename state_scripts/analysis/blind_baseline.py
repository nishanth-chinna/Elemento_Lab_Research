#!/usr/bin/env python
"""STATE's missing baseline rung: the average TRAINING perturbation response, per context.

STATE has `celltypemean` (no perturbation effect at all = a null) and `perturb_mean` (this
perturbation's own effect from other contexts = informed). It lacks PIE's middle rung: the
mean response over all TRAINING perturbations, which knows what a perturbation does on
average but not which one. That is the bar a model must clear to show it uses perturbation
identity.
"""
import os
import argparse
from pathlib import Path
import h5py
import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
CHUNK = 20000


def cat(f, col):
    g = f[f"obs/{col}"]
    cats = np.array([c.decode() if isinstance(c, bytes) else str(c) for c in g["categories"][:]])
    return g["codes"][:], cats


def mean_train_delta(path, pert_col="gene", control="non-targeting"):
    """mean over training perturbations of (pert mean - control mean), for this file."""
    with h5py.File(path, "r") as f:
        pc, pcat = cat(f, pert_col)
        X = f["X"]
        # training h5ads store X as a CSR group, not a dense dataset
        sparse = isinstance(X, h5py.Group)
        n, g = (tuple(X.attrs["shape"]) if sparse else X.shape)
        s = np.zeros((len(pcat), g), np.float64); cnt = np.zeros(len(pcat), np.int64)
        if sparse:
            indptr = X["indptr"][:]
            for i in range(0, n, CHUNK):
                j = min(i + CHUNK, n)
                a, b = int(indptr[i]), int(indptr[j])
                d = X["data"][a:b].astype(np.float64)
                col = X["indices"][a:b]
                rows = np.repeat(np.arange(i, j), np.diff(indptr[i:j + 1]))
                np.add.at(s, (pc[rows], col), d)
                np.add.at(cnt, pc[i:j], 1)
        else:
            for i in range(0, n, CHUNK):
                j = min(i + CHUNK, n)
                np.add.at(s, pc[i:j], X[i:j].astype(np.float64))
                np.add.at(cnt, pc[i:j], 1)
    keep = cnt > 0
    mu = np.full((len(pcat), g), np.nan); mu[keep] = s[keep] / cnt[keep, None]
    ci = np.where(pcat == control)[0]
    if ci.size == 0 or cnt[ci[0]] == 0:
        raise SystemExit(f"no control {control!r} in {path}")
    ctrl = mu[ci[0]]
    d = mu[keep] - ctrl
    idx = np.where(keep)[0]
    d = d[idx != ci[0]]
    return d.mean(0), int(d.shape[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", default=str(ROOT / "data/state_data/cd4_perturb_shared/train"))
    ap.add_argument("--stem", default="cd4_perturb_wide_cs_sorted_train")
    ap.add_argument("--npz", default=str(ROOT / "results/cd4_perturb/analysis/state/collapse"))
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import pandas as pd
    blind = {}
    for ctx in ("rest", "stim8hr", "stim48hr"):
        p = Path(a.train_dir) / f"{a.stem}_{ctx}.h5ad"
        v, n = mean_train_delta(p)
        blind[ctx] = v
        print(f"{ctx}: mean training delta over {n:,} perturbations, ||v||={np.linalg.norm(v):.4f}",
              flush=True)

    z = np.load(Path(a.npz) / "deltas_state.npz", allow_pickle=True)
    keys = [(str(c), str(p)) for c, p in z["keys"]]
    R = z["real"]; S = z["pred"]
    B = np.array([blind[c] for c, _ in keys])
    n = len(keys); ii = np.arange(n)[:, None]

    def rowr(A, Bm):
        A = A - A.mean(1, keepdims=True); Bm = Bm - Bm.mean(1, keepdims=True)
        num = (A * Bm).sum(1); den = np.sqrt((A ** 2).sum(1) * (Bm ** 2).sum(1))
        return num / np.where(den == 0, np.nan, den)

    t20 = np.argsort(-np.abs(R), axis=1)[:, :a.topk]
    sh = np.roll(np.arange(n), 1)
    out = []
    for nm, P in (("STATE", S), ("blind (mean training response)", B)):
        out.append(dict(predictor=nm, n=n,
                        pearson_delta=float(np.nanmean(rowr(P, R))),
                        pearson_delta_null=float(np.nanmean(rowr(P[sh], R))),
                        pearson_delta_de=float(np.nanmean(rowr(P[ii, t20], R[ii, t20]))),
                        pearson_delta_de_null=float(np.nanmean(rowr(P[sh][ii, t20], R[ii, t20]))),
                        dir_top20=float(np.nanmean((np.sign(P[ii, t20]) == np.sign(R[ii, t20]))[R[ii, t20] != 0]))))
    df = pd.DataFrame(out).round(4)
    print("\n" + df.to_string(index=False))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.out, index=False); print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
