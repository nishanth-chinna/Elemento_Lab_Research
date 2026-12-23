#!/usr/bin/env python
"""Solve for the maxRank where control AUCell == target (default 0.5), by bisection.

Control AUCell depends only on the control profile and the panel -- no perturbations, no
null draws -- so the threshold is fixed BEFORE any result is seen. That is the point: it
cannot be selected on the outcome the way max-z can. The function is monotone in maxRank,
so bisection is exact to +-1.
"""
import os
import argparse, json
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))


def aucell(rank_ctrl: np.ndarray, cols: np.ndarray, mr: int) -> float:
    r = rank_ctrl[cols].astype(np.int64)
    return float(np.where(r <= mr, mr - r + 1, 0).sum() / (mr * len(cols)))


def solve(rank_ctrl, cols, target, G):
    lo, hi = 1, G
    if aucell(rank_ctrl, cols, hi) < target:
        return hi, aucell(rank_ctrl, cols, hi)
    while lo < hi:
        mid = (lo + hi) // 2
        if aucell(rank_ctrl, cols, mid) < target:
            lo = mid + 1
        else:
            hi = mid
    return lo, aucell(rank_ctrl, cols, lo)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preprocessed", default=str(ROOT / "data/pie_data/luad_context_split/"
                                                         "preprocessed/cd4_luad"))
    ap.add_argument("--panels", nargs="+", required=True, help="panel gene files")
    ap.add_argument("--contexts", nargs="*", default=None)
    ap.add_argument("--target", type=float, default=0.5)
    ap.add_argument("--out", default=None, help="write the solved thresholds as JSON")
    a = ap.parse_args()

    P = Path(a.preprocessed)
    meta = json.loads((P / "meta.json").read_text())
    genes = meta["genes"]; G = len(genes); gi = {g: i for i, g in enumerate(genes)}
    ctrl = np.load(P / "ctrl_means.npy")
    ctx_row = meta["context_to_id"]
    ctxs = a.contexts or sorted(ctx_row)

    out = {}
    print("%-14s %-17s %6s %9s  %s" % ("panel", "context", "mr", "ctrlAUC", "coverage"))
    for pf in a.panels:
        name = Path(pf).stem.replace("_genes", "")
        panel = [l.strip() for l in open(pf) if l.strip()]
        cols = np.array([gi[g] for g in panel if g in gi])
        if len(cols) < len(panel):
            print(f"  ! {name}: {len(cols)}/{len(panel)} panel genes on the axis")
        for c in ctxs:
            base = ctrl[ctx_row[c]]
            order = np.argsort(-base, kind="stable")
            rk = np.empty(G, dtype=np.int64); rk[order] = np.arange(1, G + 1)
            mr, val = solve(rk, cols, a.target, G)
            inside = int((rk[cols] <= mr).sum())
            out[f"{name}|{c}"] = mr
            print("%-14s %-17s %6d %9.4f  %d/%d" % (name, c, mr, val, inside, len(cols)))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True))
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
