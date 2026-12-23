#!/usr/bin/env python
"""PIE's missing baseline rung: this perturbation's effect measured in its OTHER contexts.

The existing `mean` baseline is perturbation-BLIND (average training response). STATE also
has an INFORMED baseline (`perturb_mean`) that uses the held-out perturbation's own measured
effect from the contexts where it was trained. Without the same rung, PIE and STATE tables
are not comparable: a blind baseline and an informed one are different objects.

Informed is NOT a null -- it has partly seen the answer. It is an upper reference.
"""
import os
import argparse, json
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))


def pear_rows(A, B):
    """Row-wise Pearson on genes finite in BOTH. Zero-filling NaNs instead would deflate a
    dense predictor and inflate a sparse one by matching its zeros against the truth's."""
    out = np.full(len(A), np.nan)
    for i in range(len(A)):
        ok = np.isfinite(A[i]) & np.isfinite(B[i])
        if ok.sum() < 3:
            continue
        a = A[i][ok] - A[i][ok].mean(); b = B[i][ok] - B[i][ok].mean()
        d = np.sqrt((a * a).sum() * (b * b).sum())
        if d > 0:
            out[i] = float((a * b).sum() / d)
    return out


def dir_match(A, B):
    """Sign agreement on genes finite in both and non-zero in truth."""
    out = np.full(len(A), np.nan)
    for i in range(len(A)):
        ok = np.isfinite(A[i]) & np.isfinite(B[i]) & (B[i] != 0)
        if ok.sum() == 0:
            continue
        out[i] = float((np.sign(A[i][ok]) == np.sign(B[i][ok])).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default=str(ROOT / "data/pie_data/cd4_perturb_wide_sorted/"
                                                 "preprocessed/cd4_perturb"))
    ap.add_argument("--splits", default=str(ROOT / "data/pie_data/cd4_perturb_wide_sorted/"
                                                   "splits_shared"))
    ap.add_argument("--pred", default=str(ROOT / "results/cd4_perturb/pie/"
                                                 "cd4_perturb_shared_lr1e4_30k/eval/test_heldout/"
                                                 "predictions_best_auprc.parquet"))
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import pandas as pd, pyarrow.parquet as pq
    P = Path(a.prep); m = json.loads((P / "meta.json").read_text())
    ctxn = {v: k for k, v in m["context_to_id"].items()}
    pertn = {v: k for k, v in m["pert_to_id"].items()}
    ci = np.load(P / "ctx_ids.npy"); pi = np.load(P / "pert_ids.npy")
    lfc = np.load(P / "lfc_true.npy", mmap_mode="r")
    tst = np.load(P / "tested.npy", mmap_mode="r")
    row = {(ctxn[c], pertn[p]): i for i, (c, p) in enumerate(zip(ci.tolist(), pi.tolist()))}

    tr = json.loads((Path(a.splits) / "train.json").read_text())
    train_keys = {(c.split(".", 1)[1], p) for c, ps in tr.items() for p in ps}
    by_pert = {}
    for (c, p) in train_keys:
        by_pert.setdefault(p, []).append((c, p))

    tab = pq.read_table(a.pred).to_pydict()
    keys = [(str(c), str(p)) for c, p in zip(tab["context"], tab["perturbation"])]

    truth, model, informed, blind_src = [], [], [], []
    n_ctx = []
    for k, lp in zip(keys, tab["lfc_pred"]):
        if k not in row:
            continue
        r = row[k]
        ok = np.asarray(tst[r]).astype(bool)
        t = np.asarray(lfc[r], np.float32); t[~ok] = np.nan
        others = [o for o in by_pert.get(k[1], []) if o[0] != k[0] and o in row]
        if not others:
            continue
        rows = np.array([row[o] for o in others])
        inf = np.nanmean(np.stack([np.where(np.asarray(tst[q]).astype(bool),
                                            np.asarray(lfc[q], np.float32), np.nan)
                                   for q in rows]), axis=0)
        truth.append(t); model.append(np.asarray(lp, np.float32)); informed.append(inf)
        n_ctx.append(len(others))
    T = np.array(truth); M = np.array(model); I = np.array(informed)
    print(f"{len(T):,} held-out rows whose perturbation was TRAINED in >=1 other context "
          f"(median {int(np.median(n_ctx))} other contexts)")

    ii = np.arange(len(T))[:, None]
    t20 = np.argsort(-np.abs(np.nan_to_num(T)), axis=1)[:, :a.topk]
    sh = np.roll(np.arange(len(T)), 1)
    out = []
    for nm, X in (("PIE", M), ("informed (pert seen elsewhere)", I)):
        out.append(dict(predictor=nm, n=len(T),
                        pearson_delta=float(np.nanmean(pear_rows(X, T))),
                        pearson_delta_null=float(np.nanmean(pear_rows(X[sh], T))),
                        pearson_delta_de=float(np.nanmean(pear_rows(X[ii, t20], T[ii, t20]))),
                        pearson_delta_de_null=float(np.nanmean(pear_rows(X[sh][ii, t20], T[ii, t20]))),
                        dir_top20=float(np.nanmean(dir_match(X[ii, t20], T[ii, t20])))))
    df = pd.DataFrame(out).round(4)
    print("\n" + df.to_string(index=False))
    print("\nNOTE: 'informed' has seen this perturbation's real effect in another context. "
          "It is an upper reference, NOT a null.")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.out, index=False); print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
