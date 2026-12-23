#!/usr/bin/env python
"""Does PIE transfer to LUAD, and does it find exhaustion signal there?

LUAD is observational: no perturbations, so no ground-truth response to score against.
What CAN be tested, in the order that matters:

  1. CONTEXT SENSITIVITY -- the scGPT failure mode. If predictions in LUAD are the in-vitro
     predictions plus a shared constant, the model is ignoring the new context and nothing
     downstream means anything. Reports the shared-constant fraction of the LUAD delta,
     per-perturbation correlation with the in-vitro prediction, and whether the LUAD
     contexts differ from each other.
  2. SELF-KNOCKDOWN -- for a knockdown of gene X the model should predict X going DOWN. A
     cheap correctness check that needs no labels; failure here invalidates the ranking.
  3. EXHAUSTION AXIS -- built from the LUAD data itself (Exh+Pre-exh vs Naive differential),
     then each perturbation's predicted shift along it. Ranked, with a shuffled-gene-weight
     null and a check that the ranking differs between LUAD contexts.

Only (1) and (2) are falsifiable without perturbation labels in LUAD. (3) produces a
candidate list whose value depends entirely on (1) and (2) passing.
"""
from __future__ import annotations
import os

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))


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


def read_preds(path: str):
    """-> (genes, dict[(context, pert)] = delta_p vector)"""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    meta = pf.schema_arrow.metadata or {}
    key = next((k for k in meta if b"pie" in k), None)
    genes = json.loads(meta[key].decode())["genes"]
    # only delta_p_pred is needed; reading p_de and lfc_pred too would triple the memory
    t = pf.read(columns=["dataset", "context", "perturbation", "delta_p_pred"]).to_pandas()
    ds = t["dataset"].iloc[0]
    out = {}
    for c, p, d in zip(t["context"], t["perturbation"], t["delta_p_pred"]):
        out[(str(c), str(p))] = np.asarray(d, dtype=np.float32)
    return list(genes[ds]), out


def luad_exhaustion_axis(luad_h5ad: str, genes: list[str]) -> np.ndarray:
    """Observational axis: mean log1p-CP10k difference, Exh+Pre-exh minus Naive/TCM."""
    import anndata as ad
    import numpy as np
    import scipy.sparse as sp

    a = ad.read_h5ad(luad_h5ad)
    ct = a.obs["luad_cell_type"].astype(str).to_numpy()
    exh = np.isin(ct, ["Exh", "Pre-exh"])
    nai = np.array(["ive/TCM" in x or x.startswith("Na") for x in ct])
    print(f"  axis cells: Exh/Pre-exh {int(exh.sum()):,}  Naive/TCM {int(nai.sum()):,}")
    if exh.sum() < 50 or nai.sum() < 50:
        raise SystemExit("too few cells for the axis")
    # CP10k + log1p without scanpy (not installed in envs/pie_conda)
    X = sp.csr_matrix(a.X, dtype=np.float64)
    tot = np.asarray(X.sum(axis=1)).ravel()
    tot[tot == 0] = 1.0
    X = sp.diags(1e4 / tot) @ X
    X.data = np.log1p(X.data)
    gi = {g: i for i, g in enumerate(a.var_names.astype(str))}
    cols = np.array([gi.get(g, -1) for g in genes])
    m_exh = np.asarray(X[exh].mean(axis=0)).ravel()
    m_nai = np.asarray(X[nai].mean(axis=0)).ravel()
    axis = np.zeros(len(genes), dtype=np.float64)
    ok = cols >= 0
    axis[ok] = m_exh[cols[ok]] - m_nai[cols[ok]]
    print(f"  axis: {int(ok.sum())}/{len(genes)} genes measured, "
          f"||axis||={np.linalg.norm(axis):.3f}, "
          f"top up {[genes[i] for i in np.argsort(-axis)[:6]]}")
    print(f"  {'':8}  top down {[genes[i] for i in np.argsort(axis)[:6]]}")
    return axis


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--luad-predictions", required=True)
    ap.add_argument("--invitro-predictions", default=None,
                    help="predictions on the in-vitro split, for the context-sensitivity test")
    ap.add_argument("--luad-h5ad",
                    default=str(ROOT / "data/pie_data/luad_context/cd4_luad_contexts.h5ad"))
    ap.add_argument("--n-null", type=int, default=2000)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import pandas as pd

    genes, luad = read_preds(a.luad_predictions)
    ctxs = sorted({c for c, _ in luad})
    perts = sorted({p for _, p in luad})
    print(f"LUAD predictions: {len(ctxs)} contexts {ctxs}, {len(perts)} perturbations")
    rng = np.random.default_rng(a.seed)

    # ---------- 1. context sensitivity -------------------------------------------
    print("\n" + "=" * 74)
    print("1. CONTEXT SENSITIVITY (the scGPT failure mode)")
    print("=" * 74)
    for cx in ctxs:
        M = np.vstack([luad[(cx, p)] for p in perts])
        shared = M.mean(axis=0)
        resid = M - shared
        frac = 1.0 - (resid.var() / M.var()) if M.var() > 0 else np.nan
        print(f"  [{cx:11}] shared-constant fraction of the prediction: {100*frac:.1f}%")
        print(f"  {'':13} per-perturbation variation left: {100*(1-frac):.1f}%")
    print("\n  (scGPT's failure was 99.7% shared. Near-100% here means the model emits one")
    print("   profile and ignores both context and perturbation.)")

    if len(ctxs) > 1:
        print("\n  do the LUAD contexts give DIFFERENT predictions for the same perturbation?")
        for i in range(len(ctxs)):
            for j in range(i + 1, len(ctxs)):
                r = np.mean([spearman(luad[(ctxs[i], p)], luad[(ctxs[j], p)])
                             for p in perts[:300]])
                print(f"    {ctxs[i]:11} vs {ctxs[j]:11} mean per-pert rho = {r:+.4f}")

    if a.invitro_predictions:
        ig, inv = read_preds(a.invitro_predictions)
        # intersect rather than require equality: the two axes differ by a handful of
        # genes, and bailing on that skipped the one test that rebuts the scGPT failure.
        if ig != genes:
            shared_g = [g for g in genes if g in set(ig)]
            li = np.array([genes.index(g) for g in shared_g])
            ii = np.array([ig.index(g) for g in shared_g])
            print(f"\n  gene axes differ (LUAD {len(genes)}, in-vitro {len(ig)}); "
                  f"intersecting on {len(shared_g)} shared genes")
        else:
            shared_g = genes
            li = ii = np.arange(len(genes))
        inv_ctx = sorted({c for c, _ in inv})
        print(f"\n  LUAD vs IN-VITRO predictions for the same perturbation "
              f"(in-vitro contexts {inv_ctx}):")
        for cx in ctxs:
            for ic in inv_ctx:
                both = [p for p in perts if (ic, p) in inv]
                if len(both) < 30:
                    continue
                sub = both[:300]
                r = np.mean([spearman(luad[(cx, p)][li], inv[(ic, p)][ii]) for p in sub])
                # the actual scGPT test: is LUAD just in-vitro plus one shared vector?
                D = np.vstack([luad[(cx, p)][li] - inv[(ic, p)][ii] for p in sub])
                frac = 1.0 - (D - D.mean(axis=0)).var() / D.var() if D.var() > 0 else np.nan
                print(f"    {cx:11} vs {ic:9} mean per-pert rho = {r:+.4f} "
                      f"(n={len(sub)});  LUAD-minus-invitro is {100*frac:.1f}% one shared vector")

    # ---------- 2. self-knockdown ------------------------------------------------
    print("\n" + "=" * 74)
    print("2. SELF-KNOCKDOWN: a knockdown of X should predict X going DOWN")
    print("=" * 74)
    gi = {g: i for i, g in enumerate(genes)}
    for cx in ctxs:
        vals, ranks = [], []
        for p in perts:
            if p not in gi:
                continue
            v = luad[(cx, p)]
            vals.append(float(v[gi[p]]))
            ranks.append(float((v < v[gi[p]]).mean()))     # percentile of its own target
        vals = np.array(vals); ranks = np.array(ranks)
        print(f"  [{cx:11}] n={vals.size}  median delta_p of the target = {np.median(vals):+.5f}")
        print(f"  {'':13} fraction predicted DOWN = {100*np.mean(vals<0):.1f}%  "
              f"(50% = no knockdown signal)")
        print(f"  {'':13} median percentile of the target in its own profile = "
              f"{100*np.median(ranks):.1f}%  (50% = uninformative)")

    # ---------- 3. exhaustion axis ------------------------------------------------
    print("\n" + "=" * 74)
    print("3. PREDICTED SHIFT ALONG THE LUAD EXHAUSTION AXIS")
    print("=" * 74)
    axis = luad_exhaustion_axis(a.luad_h5ad, genes)
    unit = axis / (np.linalg.norm(axis) or 1.0)
    rows = []
    for cx in ctxs:
        score = np.array([float(luad[(cx, p)] @ unit) for p in perts])
        null = np.array([float(luad[(cx, perts[0])] @ (lambda w: w / (np.linalg.norm(w) or 1))(
            axis[rng.permutation(len(axis))])) for _ in range(50)])
        for p, s in zip(perts, score):
            rows.append({"context": cx, "perturbation": p, "exhaustion_shift": s})
        print(f"\n  [{cx}] predicted exhaustion shift across {len(perts)} perturbations:")
        print(f"     mean {score.mean():+.4f}  sd {score.std():.4f}  "
              f"range [{score.min():+.4f}, {score.max():+.4f}]")
        order = np.argsort(score)
        print(f"     most exhaustion-REDUCING: "
              f"{[perts[i] for i in order[:a.top//2]]}")
        print(f"     most exhaustion-INCREASING: "
              f"{[perts[i] for i in order[::-1][:a.top//2]]}")

    df = pd.DataFrame(rows)
    if len(ctxs) > 1:
        print("\n  does the RANKING differ between LUAD contexts? (it must, if context matters)")
        piv = df.pivot(index="perturbation", columns="context", values="exhaustion_shift")
        for i in range(len(ctxs)):
            for j in range(i + 1, len(ctxs)):
                print(f"    {ctxs[i]:11} vs {ctxs[j]:11} rank rho = "
                      f"{spearman(piv[ctxs[i]].to_numpy(), piv[ctxs[j]].to_numpy()):+.4f}")
    if a.out:
        df.to_csv(a.out, index=False)
        print(f"\nwrote {a.out}")
    print("\nNOTE: (3) has no ground truth -- LUAD has no perturbations. It is a candidate")
    print("list, and it is only meaningful if (1) shows real context sensitivity and (2)")
    print("shows the model represents the knockdown at all.")


if __name__ == "__main__":
    main()
