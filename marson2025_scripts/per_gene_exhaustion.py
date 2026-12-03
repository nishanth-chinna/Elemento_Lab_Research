#!/usr/bin/env python
"""Rank perturbations on each exhaustion gene SEPARATELY, then ask where the genes agree.

A composite score hides which gene moved. Here every gene gets its own ranking from its own
pseudobulk log2FC, and the agreement between genes is measured rather than assumed.

NO CYTOTOXICITY PANEL. PRF1/GNLY/NKG7/GZMB are a CD8 effector program; CD4's function is
help, not killing, so scoring CD4 perturbations against it imports the same CD8 assumption
that makes a CD8 marker panel wrong for CD4. Exhaustion genes only.

What replaces it as a guard against "this knockout just shut transcription down":
`n_DE`, reported beside every hit. It is a direct measure of how disruptive the knockout
was, with no borrowed biology. The SAGA and Mediator subunits carry the largest n_DE in
the screen (4,000-6,000), so they are visible as such rather than being judged against a
program CD4 cells are not meant to run.

The consensus column counts how many of the panel genes a knockout pushed DOWN. That is a
composite that does not weight by expression level, so a gene detected in few cells counts
the same as one detected in most -- which matters here, because exhausted cells are a
minority of the population and a low detection rate may be the signal rather than noise.
"""
import argparse, os, sys
import numpy as np, pandas as pd

ROOT = "/athena/cayuga_0014/scratch/nic4030"
PANEL = ["LAG3", "PDCD1", "CTLA4", "HAVCR2", "TIGIT", "TOX", "LAYN", "ENTPD1", "CXCL13"]


def load(de_h5ad, genes, min_de, conds):
    import h5py
    with h5py.File(de_h5ad, "r") as f:
        def ocol(n):
            g = f[f"obs/{n}"]
            if isinstance(g, h5py.Group):
                c = np.array([x.decode() if isinstance(x, bytes) else str(x)
                              for x in g["categories"][:]])
                return c[g["codes"][:]]
            return g[:]
        var = np.array([x.decode() if isinstance(x, bytes) else str(x)
                        for x in f["var/gene_name"][:]])
        pert, cond = ocol("target_contrast_gene_name"), ocol("culture_condition")
        nde = ocol("n_total_de_genes")
        keep = np.sort(np.where(np.isin(cond, conds) & (nde >= min_de))[0])
        cols = {g: int(np.where(var == g)[0][0]) for g in genes if (var == g).sum() == 1}
        order = sorted(cols, key=lambda g: cols[g])
        idx = [cols[g] for g in order]
        L = f["layers/log_fc"][keep, :][:, idx]
        Q = f["layers/adj_p_value"][keep, :][:, idx]
    lf = pd.DataFrame(L, columns=order); qv = pd.DataFrame(Q, columns=[f"q_{g}" for g in order])
    meta = pd.DataFrame(dict(pert=pert[keep], cond=cond[keep], n_de=nde[keep]))
    return pd.concat([meta, lf, qv], axis=1), order


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--de-stats", default=f"{ROOT}/data/marson2025_data/GWCD4i.DE_stats.h5ad")
    ap.add_argument("--min-de", type=int, default=100)
    ap.add_argument("--conds", nargs="+", default=["Stim8hr", "Stim48hr"])
    ap.add_argument("--genes", nargs="+", default=PANEL)
    ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", default=f"{ROOT}/results/aucell/per_gene_exhaustion.csv")
    a = ap.parse_args()

    df, genes = load(a.de_stats, a.genes, a.min_de, a.conds)
    print(f"{len(df):,} rows, {df.pert.nunique():,} active perturbations, genes: {genes}")

    g = df.groupby("pert")
    agg = g[genes].mean()
    agg["n_de"] = g.n_de.max()
    agg["n_cond"] = g.size()
    # consensus: how many panel genes went DOWN, and how many did so significantly
    # NB both of these must be handed to pd.DataFrame as a numpy ARRAY. Passing a
    # DataFrame together with index=df.pert reindexes it rather than relabelling it,
    # which silently produces all-NaN and a column of zeros.
    down = (df[genes] < 0).to_numpy()
    qs = df[[f"q_{x}" for x in genes]].to_numpy()
    sig = down & (qs < a.q)
    agg["n_down"] = pd.DataFrame(down, index=df.pert).groupby(level=0).mean().sum(axis=1)
    agg["n_sig_down"] = pd.DataFrame(sig, index=df.pert).groupby(level=0).mean().sum(axis=1)
    agg["n_sig_any"] = pd.DataFrame(qs < a.q, index=df.pert).groupby(level=0).mean().sum(axis=1)
    agg = agg[agg.n_cond >= 2]
    print(f"{len(agg):,} perturbations measured in both conditions\n")

    for gene in genes:
        s = agg.sort_values(gene).head(a.top)
        print(f"=== {gene}: largest reduction ===")
        print(s[[gene, "n_down", "n_sig_down", "n_de"]].round(2).to_string())
        print()

    print("=== agreement between genes: shared members of each gene's top 50 ===")
    tops = {x: set(agg.sort_values(x).head(50).index) for x in genes}
    M = pd.DataFrame(index=genes, columns=genes, dtype=float)
    for i in genes:
        for j in genes:
            M.loc[i, j] = len(tops[i] & tops[j])
    print(M.astype(int).to_string())
    print("\n  (50 = identical, ~2-3 = chance for 50 drawn from "
          f"{len(agg):,})")

    print(f"\n=== CONSENSUS: knockouts that push down the most panel genes ===")
    cons = agg.sort_values(["n_sig_down", "n_down"], ascending=False).head(20)
    print(cons[["n_sig_down", "n_down", "n_sig_any", "n_de"] + genes].round(2).to_string())
    agg.to_csv(a.out)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
