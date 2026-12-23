#!/usr/bin/env python3
"""Model vs perturbation-blind baselines on the delta, for PIE and scGPT.

One recipe, applied to each model on its own data:

  metric    Pearson(predicted delta, true delta), NaN -> 0, averaged over held-out rows
  gene sets ALL genes, and the top-20 DE genes (= GEARS `pearson_delta_de`,
            gears/inference.py:486, de_idx = rank_genes_groups_cov_all[:20])
  delta     PIE: log fold change (delta_p is a PROBABILITY and has no GEARS analogue)
            scGPT: mean expression - control mean, as GEARS computes it
  baselines random scores, and the MEAN training effect reused for every held-out
            perturbation (per context for PIE)

scGPT's own values come from GEARS' pert_res; only its baseline is computed here, so
scGPT does not have to be re-run.

    python delta_baselines.py --model pie
    python delta_baselines.py --model scgpt
"""
from __future__ import annotations
import os
import argparse, json
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
TAB = ROOT / "results/cd4_perturb/analysis/comparison"


def rows_for(sp, key):
    return np.array(sorted(key[(k.split(".", 1)[1], p)]
                           for k, v in json.loads(Path(sp).read_text()).items()
                           for p in v if (k.split(".", 1)[1], p) in key))


def pear0(a, b):
    """Pearson with GEARS' NaN -> 0 convention."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    if d == 0:
        return 0.0
    v = float((a * b).sum() / d)
    return 0.0 if np.isnan(v) else v



import argparse, json, pickle

def _pca_fit(Z: np.ndarray, k: int) -> np.ndarray:
    """Top-k principal component scores of Z (rows = items). numpy-only."""
    Zc = Z - Z.mean(0)
    # economy SVD on the smaller dimension
    U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    k = min(k, S.size)
    return U[:, :k] * S[:k]


class _Ridge:
    """Closed-form multi-output ridge: W = (X'X + aI)^-1 X'Y."""
    def __init__(self, alpha=1.0): self.alpha = alpha
    def fit(self, X, Y):
        X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64)
        self.xm, self.ym = X.mean(0), Y.mean(0)
        Xc, Yc = X - self.xm, Y - self.ym
        A = Xc.T @ Xc + self.alpha * np.eye(Xc.shape[1])
        self.W = np.linalg.solve(A, Xc.T @ Yc)
        return self
    def predict(self, X):
        return (np.asarray(X, np.float64) - self.xm) @ self.W + self.ym


def _lin_row(lin_model, cid, gi_name, pertn, pi, row, GF, dtrue, lt, okall, top, pear0,
             de_mask=None):
    """Fitted-linear predictions for one held-out row, in both delta_p and LFC space."""
    out = {"lin_dp": np.nan, "lin_dp_de": np.nan, "lin_dp_rmse": np.nan, "lin_dp_top20": np.nan,
           "lin_allgenes": np.nan, "lin_top20": np.nan}
    if cid not in lin_model:
        return out
    rg_dp, rg_lfc, mu, sd = lin_model[cid]
    g = pertn[int(pi[row])]
    if g not in gi_name:
        return out
    x = ((GF[gi_name[g]] - mu) / sd)[None]
    pdp = rg_dp.predict(x)[0]          # delta_p space
    plf = rg_lfc.predict(x)[0]         # LFC space -- used for the LFC metrics
    out["lin_dp"] = pear0(pdp, dtrue)
    if top is not None:
        out["lin_dp_top20"] = pear0(pdp[top], dtrue[top])
    if de_mask is not None:
        out["lin_dp_de"] = pear0(pdp[de_mask], dtrue[de_mask])
    out["lin_dp_rmse"] = float(np.sqrt(((pdp - dtrue) ** 2).mean()))
    out["lin_allgenes"] = pear0(plf[okall], lt[okall])
    if top is not None:
        out["lin_top20"] = pear0(plf[top], lt[top])
    return out


def run_pie(a) -> None:

    import pandas as pd, pyarrow.parquet as pq
    P = Path(a.prep)
    m = json.loads((P / "meta.json").read_text())
    ctxn = {v: k for k, v in m["context_to_id"].items()}
    pertn = {v: k for k, v in m["pert_to_id"].items()}
    ci = np.load(P / "ctx_ids.npy"); pi = np.load(P / "pert_ids.npy")
    key = {(ctxn[c], pertn[p]): i for i, (c, p) in enumerate(zip(ci.tolist(), pi.tolist()))}
    tr = rows_for(Path(a.splits) / "train.json", key)
    G = m["num_genes"]

    fdr_m = np.load(P / "fdr.npy", mmap_mode="r")
    tst_m = np.load(P / "tested.npy", mmap_mode="r")
    lfc_m = np.load(P / "lfc_true.npy", mmap_mode="r")
    dp_m = np.load(P / "delta_p.npy", mmap_mode="r")
    rng_feat = np.random.default_rng(0)

    # per-context mean training LFC over DE genes -- the mean-effect baseline, in LFC space
    ids = sorted({int(c) for c in ci[tr]})
    lsum = {c: np.zeros(G, np.float64) for c in ids}
    ln = {c: np.zeros(G, np.float64) for c in ids}
    asum = {c: np.zeros(G, np.float64) for c in ids}   # over all TESTED genes
    an = {c: np.zeros(G, np.float64) for c in ids}
    dsum = {c: np.zeros(G, np.float64) for c in ids}   # delta_p, PIE's native space
    dn = {c: 0 for c in ids}
    for s in range(0, tr.size, 512):
        idx = tr[s:s + 512]
        t = tst_m[idx].astype(bool)
        l = np.asarray(lfc_m[idx], np.float32)
        de = (np.asarray(fdr_m[idx], np.float32) < a.fdr) & t & ~np.isnan(l)
        dpb = np.asarray(dp_m[idx], np.float64)
        for c in np.unique(ci[idx]):
            mk = ci[idx] == int(c)
            dsum[int(c)] += dpb[mk].sum(0); dn[int(c)] += int(mk.sum())
            lsum[int(c)] += np.where(de[mk], np.nan_to_num(l[mk]), 0).sum(0)
            ln[int(c)] += de[mk].sum(0)
            okm = t[mk] & ~np.isnan(l[mk])
            asum[int(c)] += np.where(okm, np.nan_to_num(l[mk]), 0).sum(0)
            an[int(c)] += okm.sum(0)
    mean_lfc = {c: lsum[c] / np.maximum(ln[c], 1) for c in ids}
    # gene-space features for the fitted linear baseline: each gene's loading on the top PCs
    # of the TRAIN delta matrix -- the same construction used on the scGPT side
    sub = tr[rng_feat.permutation(tr.size)[:1500]] if tr.size > 1500 else tr
    Dtr = np.asarray(dp_m[np.sort(sub)], np.float32)
    Z = (Dtr - Dtr.mean(0)) / (Dtr.std(0) + 1e-8)
    GF = _pca_fit(Z.T.astype(np.float64), min(30, min(Z.shape) - 1))
    print(f"  gene-space features: {GF.shape[1]} PCs over {GF.shape[0]:,} genes "
          f"(from {sub.size} train rows)")
    mean_lfc_all = {c: asum[c] / np.maximum(an[c], 1) for c in ids}
    mean_dp = {c: dsum[c] / max(dn[c], 1) for c in ids}

    gi_name = {g: i for i, g in enumerate(m["genes"])}
    lin_model = {}
    for c in ids:
        rws = tr[ci[tr] == c]
        gl = [(i, gi_name[pertn[int(pi[i])]]) for i in rws if pertn[int(pi[i])] in gi_name]
        if len(gl) < 50:
            continue
        rows_i = np.array([x[0] for x in gl]); feat_i = np.array([x[1] for x in gl])
        Xtr = GF[feat_i]; mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        srt = np.sort(rows_i)
        Ydp = np.asarray(dp_m[srt], np.float64)
        # match the mean baseline's target exactly: LFC where the gene is DE, else 0.
        # fitting on all-gene nan_to_num LFC instead made the ridge a strawman on top-20.
        _l = np.asarray(lfc_m[srt], np.float64)
        _f = np.asarray(fdr_m[srt], np.float32); _t = tst_m[srt].astype(bool)
        Ylf = np.where((_f < a.fdr) & _t & ~np.isnan(_l), np.nan_to_num(_l), 0.0)
        Xs = (Xtr - mu) / sd
        lin_model[c] = (_Ridge(alpha=1.0).fit(Xs, Ydp),
                        _Ridge(alpha=1.0).fit(Xs, Ylf), mu, sd)
        print(f"  linear baseline [{ctxn[c]}]: fitted on {len(gl)} train perturbations")

    t_ = pq.read_table(a.pred).to_pandas()
    rows = np.array([key[(c, p)] for c, p in zip(t_.context, t_.perturbation)])
    lfcp = np.vstack([np.asarray(x, np.float32) for x in t_.lfc_pred])
    rng = np.random.default_rng(0)

    dpp = np.vstack([np.asarray(x, np.float32) for x in t_.delta_p_pred]) \
        if "delta_p_pred" in t_.columns else None
    rec = []
    for s in range(0, rows.size, 256):
        sl = slice(s, min(s + 256, rows.size)); idx = rows[sl]
        dtrue = np.asarray(dp_m[idx], np.float64)
        tt = tst_m[idx].astype(bool)
        lt = np.asarray(lfc_m[idx], np.float32)
        fd = np.asarray(fdr_m[idx], np.float32)
        de = (fd < a.fdr) & tt & ~np.isnan(lt)
        for j in range(idx.size):
            gi = s + j; cid = int(ci[idx[j]])
            d = de[j]
            # the top-20 metrics need >=topk DE genes; every OTHER metric is defined on all
            # rows, so gate per metric (NaN) instead of dropping the row
            have_top = int(d.sum()) >= a.topk
            have_de = int(d.sum()) >= a.min_de   # a Pearson over <min_de points is meaningless
            if have_top:
                # GEARS ranks by scanpy DE score; closest here is smallest fdr, |lfc| tie-break
                cand = np.where(d)[0]
                order = np.lexsort((-np.abs(lt[j][cand]), fd[j][cand]))
                top = cand[order[:a.topk]]
                truth = lt[j][top]
            okall = tt[j] & ~np.isnan(lt[j])
            ta = lt[j][okall]
            rec.append({
                "context": ctxn[cid],
                "PIE_top20":    pear0(np.nan_to_num(lfcp[gi][top]), truth) if have_top else np.nan,
                "mean_top20":   pear0(mean_lfc[cid][top], truth) if have_top else np.nan,
                "random_top20": pear0(rng.standard_normal(top.size), truth) if have_top else np.nan,
                "PIE_allgenes":        pear0(np.nan_to_num(lfcp[gi][okall]), ta),
                "mean_allgenes":       pear0(mean_lfc_all[cid][okall], ta),
                "random_allgenes":     pear0(rng.standard_normal(ta.size), ta),
                "n_tested":            int(okall.sum()),
                # PIE's native delta_p space -- no scGPT analogue, reported for PIE only
                "PIE_dp":      pear0(dpp[gi], dtrue[j]) if dpp is not None else np.nan,
                "mean_dp":     pear0(mean_dp[cid], dtrue[j]),
                "PIE_dp_de":   (pear0(dpp[gi][d], dtrue[j][d]) if dpp is not None else np.nan) if have_de else np.nan,
                "mean_dp_de":  pear0(mean_dp[cid][d], dtrue[j][d]) if have_de else np.nan,
                "PIE_dp_rmse": float(np.sqrt(((dpp[gi] - dtrue[j]) ** 2).mean())) if dpp is not None else np.nan,
                "mean_dp_rmse": float(np.sqrt(((mean_dp[cid] - dtrue[j]) ** 2).mean())),
                # no-change: predict zero delta
                "noch_dp": 0.0, "noch_dp_de": 0.0, "noch_allgenes": 0.0, "noch_top20": 0.0,
                "noch_dp_top20": 0.0,
                # delta_p over the SAME top-20 DE genes GEARS uses -> directly comparable
                "PIE_dp_top20": (pear0(dpp[gi][top], dtrue[j][top]) if (dpp is not None and have_top) else np.nan),
                "mean_dp_top20": (pear0(mean_dp[cid][top], dtrue[j][top]) if have_top else np.nan),
                "noch_dp_rmse": float(np.sqrt((dtrue[j] ** 2).mean())),
                # fitted linear
                **_lin_row(lin_model, cid, gi_name, pertn, pi, idx[j], GF,
                           dtrue[j], lt[j], okall, top if have_top else None, pear0,
                           d if have_de else None),
            })
    B = pd.DataFrame(rec)
    print(f"  scored {len(B)} held-out rows "
          f"({int(B.PIE_top20.notna().sum())} of them have >= {a.topk} DE genes)\n")
    cols = [c for c in B.columns if c != "context"]
    out = B.groupby("context")[cols].mean()
    out.loc["all"] = B[cols].mean()
    out["lift_allgenes"] = (out.PIE_allgenes / out.mean_allgenes).round(3)
    out["lift_top20"] = (out.PIE_top20 / out.mean_top20).round(3)
    out["lift_dp"] = (out.PIE_dp / out.mean_dp).round(3)
    out["lift_dp_rmse"] = (out.mean_dp_rmse / out.PIE_dp_rmse).round(3)   # lower is better
    # per-row win rates (what fraction of held-out rows the model actually beats the mean on)
    for nm, pc, mc, lower in (("win_dp", "PIE_dp", "mean_dp", False),
                              ("win_dp_de", "PIE_dp_de", "mean_dp_de", False),
                              ("win_dp_rmse", "PIE_dp_rmse", "mean_dp_rmse", True),
                              ("win_allgenes", "PIE_allgenes", "mean_allgenes", False),
                              ("win_top20", "PIE_top20", "mean_top20", False)):
        sub = B[[pc, mc, "context"]].dropna()
        w = (sub[pc] < sub[mc]) if lower else (sub[pc] > sub[mc])
        g = w.groupby(sub.context).mean()
        out[nm] = [g.get(i, np.nan) for i in out.index[:-1]] + [w.mean()]
    print(out.round(4).to_string())
    # --out was ignored here, so val and test both wrote one fixed file and test won.
    dest = Path(a.out) if a.out else TAB / "tables" / "pie_gears_style.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(dest)
    per_row = dest.with_name(dest.stem + "_per_row.csv")
    B.round(5).to_csv(per_row, index=False)
    print(f"\nwrote {dest}\nwrote {per_row}")




def run_scgpt(a) -> None:
    """Baselines for ALL EIGHT metrics GEARS saved for scGPT.

    scGPT stored no predicted expression, so its model values must come from pert_res; the
    baselines are computed here from the dataset. Reconstructed baseline expression is
    ctrl + mean_training_delta, which is exactly what GEARS compares its own pred against.
    """
    import h5py, pandas as pd
    f = h5py.File(a.h5ad, "r")
    og = f["obs/condition"]
    cats = np.array([c.decode() for c in og["categories"][:]])
    codes = og["codes"][:]
    genes = np.array([g.decode() if isinstance(g, bytes) else str(g)
                      for g in f["var/gene_name"][:]])
    gidx = {g: i for i, g in enumerate(genes)}

    import scipy.sparse as sp
    from anndata.io import read_elem
    Xg = f["X"]
    n, G = tuple(Xg.attrs["shape"])
    print(f"  {n:,} cells x {G:,} genes, {len(cats)} conditions (sparse {Xg.attrs.get('encoding-type')})")
    X = read_elem(Xg)
    s = np.zeros((len(cats), G), np.float64); cnt = np.zeros(len(cats), np.int64)
    for c in np.unique(codes):
        mk = codes == c
        s[c] = np.asarray(X[mk].sum(axis=0)).ravel(); cnt[c] = int(mk.sum())
    mean = s / np.maximum(cnt, 1)[:, None]
    ci = {c: i for i, c in enumerate(cats)}
    ctrl = mean[ci["ctrl"]]
    print(f"  control cells: {cnt[ci['ctrl']]:,}")

    test = list(json.load(open(a.pert_res)).keys())
    train = [c for c in cats if c != "ctrl" and c not in test]
    print(f"  test perts {len(test)}   train perts {len(train)}")
    mean_delta = np.mean([mean[ci[p]] - ctrl for p in train], axis=0)

    u_all = f["uns/rank_genes_groups_cov_all"]
    u_nd = f["uns/top_non_dropout_de_20"] if "top_non_dropout_de_20" in f["uns"] else None
    rng = np.random.default_rng(0)

    def names(grp, k, lim=None):
        return [g.decode() if isinstance(g, bytes) else str(g) for g in grp[k][:lim]]

    rec = []
    for p in test:
        k = f"{a.cov}_{p}_1+1"
        if k not in u_all:
            continue
        de = np.array([gidx[g] for g in names(u_all, k, a.topk) if g in gidx])
        if de.size < a.topk:
            continue
        truth_x = mean[ci[p]]                 # true mean expression
        truth_d = truth_x - ctrl              # true delta
        base_x = ctrl + mean_delta            # baseline "prediction" in expression space
        r = {"pert": p,
             # delta space
             "mean_delta_all":  pear0(mean_delta, truth_d),
             "mean_delta_de":   pear0(mean_delta[de], truth_d[de]),
             "rand_delta_all":  pear0(rng.standard_normal(G), truth_d),
             "rand_delta_de":   pear0(rng.standard_normal(de.size), truth_d[de]),
             # expression space -- the inflated metrics
             "mean_pearson":    pear0(base_x, truth_x),
             "mean_pearson_de": pear0(base_x[de], truth_x[de]),
             "mean_mse":        float(((base_x - truth_x) ** 2).mean()),
             "mean_mse_de":     float(((base_x[de] - truth_x[de]) ** 2).mean())}
        if u_nd is not None and k in u_nd:
            nd = np.array([gidx[g] for g in names(u_nd, k) if g in gidx])
            if nd.size:
                r["mean_delta_nd"] = pear0(mean_delta[nd], truth_d[nd])
                r["mean_pearson_nd"] = pear0(base_x[nd], truth_x[nd])
        rec.append(r)
    B = pd.DataFrame(rec)
    pr = json.load(open(a.pert_res)); keep = set(B.pert)
    mv = lambda key: float(np.mean([v[key] for k, v in pr.items() if k in keep and v.get(key) == v.get(key)]))

    rows = [
      ("pearson (expression, all genes)",      B.rand_delta_all.mean(), B.mean_pearson.mean(),    mv("pearson"),        False),
      ("pearson_de (expression, top-20)",      np.nan,                  B.mean_pearson_de.mean(), mv("pearson_de"),     False),
      ("pearson_top20_de_non_dropout (expr)",  np.nan,                  B.get("mean_pearson_nd", pd.Series([np.nan])).mean(), mv("pearson_top20_de_non_dropout"), False),
      ("pearson_delta (all genes)",            B.rand_delta_all.mean(), B.mean_delta_all.mean(),  mv("pearson_delta"),  False),
      ("pearson_delta_de (top-20)",            B.rand_delta_de.mean(),  B.mean_delta_de.mean(),   mv("pearson_delta_de"), False),
      ("pearson_delta_top20_de_non_dropout",   np.nan,                  B.get("mean_delta_nd", pd.Series([np.nan])).mean(), mv("pearson_delta_top20_de_non_dropout"), False),
      ("mse (expression, all genes)",          np.nan,                  B.mean_mse.mean(),        mv("mse"),            True),
      ("mse_de (expression, top-20)",          np.nan,                  B.mean_mse_de.mean(),     mv("mse_de"),         True),
    ]
    print(f"\n  scored {len(B)} held-out perturbations")
    print(f"  {'metric':<40}{'random':>9}{'mean base':>11}{'scGPT':>10}{'lift':>8}")
    out = []
    for lab, r, b, v, lower in rows:
        lift = (b / v) if lower else (v / b)
        print(f"  {lab:<40}{r:>9.4f}{b:>11.4f}{v:>10.4f}{lift:>7.2f}x")
        out.append({"model": "scGPT", "metric": lab, "n": len(B), "random": r,
                    "mean_baseline": b, "value": v, "over_mean": lift,
                    "lower_is_better": lower})
    pd.DataFrame(out).round(4).to_csv(a.out, index=False)
    print(f"\nwrote {a.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["pie", "scgpt"], required=True)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--min-de", type=int, default=8,
                    help="minimum true-DE genes before a DE-restricted Pearson is computed")
    ap.add_argument("--fdr", type=float, default=0.05)
    # pie
    ap.add_argument("--prep", default=str(ROOT / "data/pie_data/cd4_perturb_wide_sorted/preprocessed/cd4_perturb"))
    ap.add_argument("--splits", default=str(ROOT / "data/pie_data/cd4_perturb_wide_sorted/splits_shared"))
    ap.add_argument("--pred", default=str(ROOT / "results/cd4_perturb/pie/cd4_perturb_shared_lr1e4_30k/eval/val_heldout/predictions_best_auprc.parquet"))
    # scgpt
    ap.add_argument("--h5ad", default=str(ROOT / "data/cd4_perturb_data/cd4_perturb_stim8hr/perturb_processed.h5ad"))
    ap.add_argument("--pert-res", default=str(ROOT / "results/cd4_perturb/scgpt/v1/cd4_perturb_stim8hr_perturbation_results_5e-6/metrics/final_test_pert_res.json"))
    ap.add_argument("--cov", default="CD4_Tcell")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.model == "pie":
        run_pie(a)
    else:
        if a.out is None:
            a.out = str(TAB / "tables" / "scgpt_gears_style.csv")
        run_scgpt(a)


if __name__ == "__main__":
    main()
