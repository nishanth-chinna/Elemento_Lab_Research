#!/usr/bin/env python
"""Does PIE predict exhaustion-panel responses for HELD-OUT perturbations?

Scores the predicted vs true panel delta_p against two nulls, because a bare panel
correlation is uninterpretable:

  shuffled-perturbation null -- permute which prediction belongs to which perturbation.
      Tests "does the model know WHICH perturbation does what", not just the average gene
      behaviour. A model emitting one constant profile scores ~0 here.
  random gene-set null -- the same size set drawn from the genome. Controls the magnitude
      confound: strong perturbations move everything, so ANY gene set tracks effect size.
      The panel must beat this to be exhaustion-SPECIFIC rather than magnitude-driven.

Reports the observed statistic, each null's mean/sd, an empirical p and a z.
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


def aucell(profile: np.ndarray, cols: np.ndarray, max_rank: int) -> np.ndarray:
    """AUCell over rows of `profile` for the gene set `cols`.

    AUC = sum over set genes inside max_rank of (max_rank - rank + 1) / (max_rank * n_set),
    the same form as the project's per-cell scorer. Ties broken by argsort order; on a dense
    pseudobulk vector that is deterministic.
    """
    n_set = len(cols)
    out = np.empty(profile.shape[0], dtype=np.float64)
    for i in range(profile.shape[0]):
        order = np.argsort(-profile[i], kind="stable")          # descending
        rank = np.empty(profile.shape[1], dtype=np.int64)
        rank[order] = np.arange(1, profile.shape[1] + 1)
        r = rank[cols]
        inside = r <= max_rank
        out[i] = ((max_rank - r[inside] + 1).sum()) / (max_rank * n_set)
    return out


def report(name: str, obs: float, null: np.ndarray) -> dict:
    null = np.asarray([x for x in null if np.isfinite(x)], dtype=float)
    if null.size == 0 or not np.isfinite(obs):
        return {"test": name, "observed": obs, "null_mean": float("nan"),
                "null_sd": float("nan"), "p_emp": float("nan"), "z": float("nan")}
    beats = int((null >= obs).sum())
    sd = float(null.std(ddof=1)) if null.size > 1 else float("nan")
    return {
        "test": name, "observed": float(obs),
        "null_mean": float(null.mean()), "null_sd": sd,
        "p_emp": (beats + 1) / (null.size + 1),
        "z": (obs - null.mean()) / sd if sd and np.isfinite(sd) and sd > 0 else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True, help="predictions_<ckpt>.parquet")
    ap.add_argument("--preprocessed", required=True)
    ap.add_argument("--n-null", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="optional CSV of the results table")
    a = ap.parse_args()

    import pandas as pd
    import pyarrow.parquet as pq

    # ---- predictions -------------------------------------------------------------
    pf = pq.ParquetFile(a.predictions)
    meta = pf.schema_arrow.metadata or {}
    key = b"pie" if b"pie" in meta else next((k for k in meta if b"pie" in k), None)
    pred_genes = json.loads(meta[key].decode())["genes"]
    tbl = pf.read().to_pandas()
    dataset = tbl["dataset"].iloc[0]
    pgenes = list(pred_genes[dataset])
    print(f"predictions: {len(tbl)} rows, {len(pgenes)} genes, dataset={dataset}")

    # ---- truth -------------------------------------------------------------------
    P = Path(a.preprocessed)
    m = json.loads((P / "meta.json").read_text())
    tgenes = m["genes"]
    ctx_names = {v: k for k, v in m["context_to_id"].items()}
    pert_names = {v: k for k, v in m["pert_to_id"].items()}
    ctx_ids = np.load(P / "ctx_ids.npy"); pert_ids = np.load(P / "pert_ids.npy")
    truth_key = {(ctx_names[c], pert_names[p]): i
                 for i, (c, p) in enumerate(zip(ctx_ids.tolist(), pert_ids.tolist()))}
    dp_true = np.load(P / "delta_p.npy", mmap_mode="r")
    ctrl = np.load(P / "ctrl_means.npy")
    ctx_of = {k: v for k, v in m["context_to_id"].items()}
    if tgenes != pgenes:
        raise SystemExit("prediction gene order differs from the preprocessed axis")

    rows = [truth_key.get((c, p)) for c, p in zip(tbl["context"], tbl["perturbation"])]
    keep = [i for i, r in enumerate(rows) if r is not None]
    if len(keep) != len(tbl):
        print(f"  WARNING: {len(tbl)-len(keep)} prediction rows have no truth row")
    tbl = tbl.iloc[keep].reset_index(drop=True)
    tr_idx = np.array([rows[i] for i in keep])

    pred = np.vstack([np.asarray(x, dtype=np.float32) for x in tbl["delta_p_pred"]])
    true = np.asarray(dp_true[tr_idx], dtype=np.float32)
    print(f"aligned: {pred.shape[0]} held-out (context, perturbation) rows")

    gidx = {g: i for i, g in enumerate(tgenes)}
    panel = [g for g in PUB39 if g in gidx]
    missing = [g for g in PUB39 if g not in gidx]
    pcols = np.array([gidx[g] for g in panel])
    print(f"panel: {len(panel)}/{len(PUB39)} on the axis"
          + (f"; missing {missing}" if missing else ""))

    rng = np.random.default_rng(a.seed)
    results: list[dict] = []
    contexts = ["ALL"] + sorted(tbl["context"].unique())

    for ctx in contexts:
        sel = np.ones(len(tbl), bool) if ctx == "ALL" else (tbl["context"] == ctx).to_numpy()
        n = int(sel.sum())
        if n < 10:
            print(f"\n[{ctx}] only {n} rows, skipped"); continue
        pt, tt = pred[sel], true[sel]

        # panel score per perturbation = mean delta_p over panel genes
        s_pred = pt[:, pcols].mean(axis=1)
        s_true = tt[:, pcols].mean(axis=1)
        obs = spearman(s_pred, s_true)

        # null 1: shuffle which prediction belongs to which perturbation
        shuffled = [spearman(s_pred[rng.permutation(n)], s_true) for _ in range(a.n_null)]
        # null 2: same-size random gene sets (also re-derives both scores)
        rand = []
        for _ in range(a.n_null // 4):
            cols = rng.choice(len(tgenes), size=len(pcols), replace=False)
            rand.append(spearman(pt[:, cols].mean(axis=1), tt[:, cols].mean(axis=1)))

        print(f"\n[{ctx}] n={n} held-out perturbations")
        for r in (report(f"{ctx}: panel vs shuffled-perturbation", obs, np.array(shuffled)),
                  report(f"{ctx}: panel vs random-gene-set", obs, np.array(rand))):
            results.append({"context": ctx, "n": n, **r})
            print(f"   {r['test']:46} obs={r['observed']:+.4f} "
                  f"null={r['null_mean']:+.4f}+/-{r['null_sd']:.4f} "
                  f"p={r['p_emp']:.4f} z={r['z']:+.2f}")

        # --- delta-AUCell, the analogue of the per-cell scorer on pseudobulk -----------
        # PIE emits no cells, so per-cell AUCell is impossible; this ranks the PREDICTED
        # pseudobulk profile (ctrl + delta) against the control profile and takes the shift.
        base = ctrl[ctx_of[ctx]] if ctx != "ALL" else None
        if base is not None:
            mr = max(1, int(round(0.05 * tt.shape[1])))        # AUCell default: top 5%
            a_ctrl = aucell(base[None, :], pcols, mr)[0]
            a_pred = aucell(base[None, :] + pt, pcols, mr)
            a_true = aucell(base[None, :] + tt, pcols, mr)
            d_pred, d_true = a_pred - a_ctrl, a_true - a_ctrl
            obs_au = spearman(d_pred, d_true)
            sh_au = [spearman(d_pred[rng.permutation(n)], d_true) for _ in range(a.n_null)]
            r = report(f"{ctx}: deltaAUCell vs shuffled-perturbation", obs_au, np.array(sh_au))
            results.append({"context": ctx, "n": n, **r})
            print(f"   {r['test']:46} obs={r['observed']:+.4f} "
                  f"null={r['null_mean']:+.4f}+/-{r['null_sd']:.4f} "
                  f"p={r['p_emp']:.4f} z={r['z']:+.2f}")
            print(f"   {'  deltaAUCell dynamic range (TRUE)':46} "
                  f"sd={d_true.std():.2e} p5={np.percentile(d_true,5):+.2e} "
                  f"p95={np.percentile(d_true,95):+.2e} zero={100*np.mean(d_true==0):.0f}%")

        # genome-wide reference: is the panel harder or easier than everything?
        gw = spearman(pt.mean(axis=1), tt.mean(axis=1))
        print(f"   {'(reference) genome-wide mean delta_p':46} obs={gw:+.4f}")
        results.append({"context": ctx, "n": n, "test": f"{ctx}: genome-wide reference",
                        "observed": gw, "null_mean": np.nan, "null_sd": np.nan,
                        "p_emp": np.nan, "z": np.nan})

    # per-gene predictability across held-out perturbations
    print("\nper-panel-gene Spearman(pred, true) across all held-out rows:")
    per = [(g, spearman(pred[:, gidx[g]], true[:, gidx[g]])) for g in panel]
    per.sort(key=lambda x: -(x[1] if np.isfinite(x[1]) else -9))
    for g, r in per:
        print(f"   {g:10} {r:+.4f}")
    allg = np.array([spearman(pred[:, i], true[:, i]) for i in
                     rng.choice(len(tgenes), size=min(1500, len(tgenes)), replace=False)])
    pv = np.array([r for _, r in per if np.isfinite(r)])
    allg = allg[np.isfinite(allg)]
    print(f"\n   panel genes      median {np.median(pv):+.4f}  (n={pv.size})")
    print(f"   random 1500 genes median {np.median(allg):+.4f}  (n={allg.size})")

    if a.out:
        pd.DataFrame(results).to_csv(a.out, index=False)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
