#!/usr/bin/env python3
"""Every scGPT run against the mean-effect baseline of ITS OWN dataset.

A single run is not "scGPT": there are 85 runs over 3 conditions x 5 learning rates x
{plain, scGenePT} x {v1, v2, v3}. Each generation is a DIFFERENT dataset with its own
held-out split and gene axis, so each needs its own baseline -- a lift computed against
the wrong dataset's baseline is meaningless.

Three baselines, scored with GEARS' own metric definitions:
  mean       mean truth delta over that dataset's TRAIN perturbations (constant)
  no_change  predict zero delta, i.e. the control profile -- the Nature Methods 2025
             "no change" baseline
  linear     RIDGE fitted from the perturbed gene's position in CONTROL gene-space to the
             delta vector, trained on TRAIN perturbations only -- the "simple linear model"
             those papers report matching deep learning on unseen genes.
             Features = the gene's loadings on the top PCs of the control cell x gene
             matrix, i.e. its co-expression context. An earlier version used ESM2 protein
             embeddings and was useless (pearson_delta_de 0.024 vs the mean's 0.202):
             protein sequence does not carry the transcriptional response.

Replicate runs (seed/variant suffixes) are EXCLUDED by default: 17 of them are the same
stim8hr 5e-6 config and inflate whichever arch they belong to.
"""
from __future__ import annotations
import os
import argparse, json, re
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
RUNS = ROOT / "results/cd4_perturb/scgpt"
DATA = ROOT / "data/cd4_perturb_data"
OUT = ROOT / "results/cd4_perturb/analysis/comparison"


def pear0(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    if d == 0: return 0.0
    v = float((a * b).sum() / d)
    return 0.0 if np.isnan(v) else v


def parse(name: str) -> dict | None:
    m = re.match(r"cd4_perturb_(rest|stim8hr|stim48hr)_(v2_|v3_)?(scgenept_)?"
                 r"(?:(pretrained)_)?perturbation_results(?:_([0-9].*?))?(_[a-z0-9]+)?$", name)
    if not m: return None
    cond, gen, scg, pre, lr, suf = m.groups()
    return {"condition": cond, "generation": (gen or "v1_").rstrip("_"),
            "arch": "scGenePT" if scg else "scGPT",
            "lr": "pretrained" if pre else (lr or "?"), "suffix": suf or ""}


def dataset_for(cond: str, gen: str) -> Path:
    return DATA / (f"cd4_perturb_{cond}" + ("" if gen == "v1" else f"_{gen}"))


def load_means(h5: Path):
    import h5py
    from anndata.io import read_elem
    f = h5py.File(h5, "r")
    og = f["obs/condition"]
    cats = np.array([c.decode() for c in og["categories"][:]])
    codes = og["codes"][:]
    genes = np.array([g.decode() if isinstance(g, bytes) else str(g) for g in f["var/gene_name"][:]])
    X = read_elem(f["X"])
    G = X.shape[1]
    s = np.zeros((len(cats), G), np.float64); cnt = np.zeros(len(cats), np.int64)
    for c in np.unique(codes):
        mk = codes == c
        s[c] = np.asarray(X[mk].sum(axis=0)).ravel(); cnt[c] = int(mk.sum())
    return f, cats, s / np.maximum(cnt, 1)[:, None], {g: i for i, g in enumerate(genes)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--cov", default="CD4_Tcell")
    ap.add_argument("--out", default=str(OUT / "tables" / "scgpt_all_runs_vs_baseline.csv"))
    ap.add_argument("--keep-replicates", action="store_true")
    ap.add_argument("--generation", default="v3",
                    help="v1|v2|v3|all -- v1/v2/v3 are DIFFERENT datasets (re-filtered, "
                         "re-split), so pooling them is not valid for raw values")
    ap.add_argument("--npc", type=int, default=30, help="PCs of control gene-space")
    ap.add_argument("--alpha", type=float, default=1.0, help="ridge penalty")
    a = ap.parse_args()
    import pandas as pd

    runs = []
    for pr in sorted(RUNS.rglob("metrics/final_test_pert_res.json")):
        info = parse(pr.parent.parent.name)
        if info is None: continue
        info["run"] = pr.parent.parent.name; info["pert_res"] = pr
        if info["suffix"] and not a.keep_replicates:
            continue
        if a.generation != "all" and info["generation"] != a.generation:
            continue
        runs.append(info)
    print(f"  {len(runs)} runs with metrics  [generation={a.generation}]"
          f"{'' if a.keep_replicates else ', replicates excluded'}")


    by_ds: dict[tuple, list] = {}
    for r in runs:
        by_ds.setdefault((r["condition"], r["generation"]), []).append(r)

    rows = []
    for (cond, gen), rs in sorted(by_ds.items()):
        ds = dataset_for(cond, gen)
        h5 = ds / "perturb_processed.h5ad"
        if not h5.exists():
            print(f"  SKIP {cond}/{gen}: {h5} missing ({len(rs)} runs)"); continue
        print(f"  {cond}/{gen}: {len(rs)} runs  <- {h5.parent.name}")
        f, cats, mean, gidx = load_means(h5)
        # gene-space features: PCA of the CONTROL profile matrix, per gene
        from sklearn.decomposition import PCA
        ctrl_mat = mean  # conditions x genes
        Z = (ctrl_mat - ctrl_mat.mean(0)) / (ctrl_mat.std(0) + 1e-8)
        npc = min(a.npc, min(Z.shape) - 1)
        GF = PCA(n_components=npc, random_state=0).fit_transform(Z.T)   # genes x npc
        print(f"    gene-space features: {GF.shape[1]} PCs over {GF.shape[0]:,} genes")
        ci = {c: i for i, c in enumerate(cats)}
        if "ctrl" not in ci:
            print("    no ctrl condition; skipped"); f.close(); continue
        ctrl = mean[ci["ctrl"]]
        u = f["uns/rank_genes_groups_cov_all"]
        # split is shared by runs on this dataset -> compute the baseline once per split
        cache: dict[frozenset, dict] = {}
        for r in rs:
            pr = json.load(open(r["pert_res"]))
            test = [p for p in pr if p in ci]
            kseq = frozenset(test)
            if kseq not in cache:
                train = [c for c in cats if c != "ctrl" and c not in set(test)]
                md = np.mean([mean[ci[p]] - ctrl for p in train], axis=0)
                # fitted linear baseline: ridge(esm2 of perturbed gene -> delta)
                gname = lambda c: c.split("+")[0]
                tr_ok = [c for c in train if gname(c) in gidx]
                te_ok = {p: gname(p) for p in test if gname(p) in gidx}
                lin = {}
                if len(tr_ok) >= 20 and te_ok:
                    Xtr = np.asarray(GF[[gidx[gname(c)] for c in tr_ok]], np.float64)
                    Ytr = np.stack([mean[ci[c]] - ctrl for c in tr_ok])
                    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
                    Xs = (Xtr - mu) / sd
                    from sklearn.linear_model import Ridge
                    rg = Ridge(alpha=a.alpha).fit(Xs, Ytr)
                    for p_, g_ in te_ok.items():
                        lin[p_] = rg.predict(((np.asarray(GF[gidx[g_]], np.float64) - mu) / sd)[None])[0]
                b = {}
                for p in test:
                    k = f"{a.cov}_{p}_1+1"
                    if k not in u: continue
                    de = np.array([gidx[g.decode() if isinstance(g, bytes) else str(g)]
                                   for g in u[k][:a.topk]
                                   if (g.decode() if isinstance(g, bytes) else str(g)) in gidx])
                    if de.size < a.topk: continue
                    td = mean[ci[p]] - ctrl
                    zero = np.zeros_like(md)
                    ent = {}
                    for bn, pred in (("mean", md), ("no_change", zero),
                                     ("linear", lin.get(p))):
                        if pred is None:
                            continue
                        px = ctrl + pred
                        ent[bn] = {"pearson_delta": pear0(pred, td),
                                   "pearson_delta_de": pear0(pred[de], td[de]),
                                   "pearson": pear0(px, mean[ci[p]]),
                                   "pearson_de": pear0(px[de], mean[ci[p]][de]),
                                   "mse": float(((px - mean[ci[p]]) ** 2).mean()),
                                   "mse_de": float(((px[de] - mean[ci[p]][de]) ** 2).mean())}
                    b[p] = ent
                cache[kseq] = b
            base = cache[kseq]
            common = [p for p in base if p in pr]
            if not common: continue
            for met, lower in (("pearson_delta", False), ("pearson_delta_de", False),
                               ("pearson", False), ("pearson_de", False),
                               ("mse", True), ("mse_de", True)):
                mv = float(np.mean([pr[p][met] for p in common if pr[p].get(met) == pr[p].get(met)]))
                row = {**{k: r[k] for k in ("run", "condition", "generation", "arch", "lr")},
                       "n_test": len(common), "metric": met, "model": mv,
                       "lower_is_better": lower}
                for bn in ("mean", "no_change", "linear"):
                    vals = [base[p][bn][met] for p in common if bn in base[p]]
                    if not vals:
                        row[f"base_{bn}"] = np.nan; row[f"lift_{bn}"] = np.nan; continue
                    bv = float(np.mean(vals))
                    row[f"base_{bn}"] = bv
                    row[f"lift_{bn}"] = (bv / mv) if lower else (mv / bv if bv else np.nan)
                rows.append(row)
        f.close()
    D = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    D.round(5).to_csv(a.out, index=False)
    print(f"\n  {D.run.nunique()} runs x {D.metric.nunique()} metrics = {len(D)} rows")
    print(f"\n  median lift vs each baseline (all runs):")
    for bn in ("mean", "no_change", "linear"):
        c = f"lift_{bn}"
        if D[c].notna().any():
            print(f"\n  -- vs {bn} --")
            print(D.pivot_table(index="metric", columns="arch", values=c,
                                aggfunc="median").round(3).to_string())
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
