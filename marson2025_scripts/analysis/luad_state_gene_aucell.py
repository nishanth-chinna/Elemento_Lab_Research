#!/usr/bin/env python
"""Per-GENE AUCell across LUAD CD4 states: Exh, Pre-exh and Treg each against naive.

Detection fraction answers "in how many cells is this gene seen at all". It cannot see
expression LEVEL: a gene detected in 30% of cells but sitting near the top of each one's
profile is a far better marker than one detected in 60% at the bottom, and the two look
identical to a detection count.

This computes AUCell for a ONE-GENE signature, per cell, then averages within each state.
For a cell with `nd` detected genes and maxRank = 5% of nd:

    score = (maxRank - rank + 1) / maxRank   if the gene ranks inside maxRank
          = 0                                 otherwise

So a gene scores high only by ranking near the TOP of a cell's profile, and a gene that is
detected but lowly expressed scores 0 -- exactly the property that makes the panel version
robust. Ranks are taken among DETECTED genes only (the matrix is sparse and zeros are
never ranked), which is what makes this insensitive to sequencing depth: the clusters
differ by ~35% in genes detected (Exh 1,665 median vs naive 1,196), and that difference
drives raw detection differences but not within-cell rank.

Reported per gene: mean score in each state, and the difference against naive. Detection
fraction is reported alongside so the two measures can be compared directly -- where they
disagree is the interesting part.
"""
import argparse
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = "/athena/cayuga_0014/scratch/nic4030"
LINEAGE = {"CD4", "CD3E", "CD3D", "CD3G", "TRAC", "TRBC1", "TRBC2", "PTPRC", "CD2",
           "LCK", "CD28", "CD5", "CD6"}


def gene_aucell(X, max_rank_frac=0.05, chunk=4000, fixed_max_rank=None):
    """Mean per-gene AUCell contribution, accumulated over the rows of a CSR matrix.

    fixed_max_rank: use the SAME maxRank for every cell instead of a fraction of that
    cell's detected genes. This matters more than it looks. With a fraction, maxRank
    scales with depth -- naive cells detect a median 1,196 genes (maxRank 60) and
    exhausted cells 1,665 (maxRank 83) -- so a gene ranking ~70th scores 0 in a naive
    cell and 0.17 in an exhausted one purely because the threshold moved. Every abundant
    gene then appears "up" in the deeper state, and the first run of this script returned
    ACTB, GAPDH, HLA-A/B/C, TMSB4X and ribosomal proteins as the top markers of all three
    states. A fixed maxRank removes that: the within-cell rank was always depth-robust,
    the threshold was not.
    """
    n_cells, n_genes = X.shape
    acc = np.zeros(n_genes, dtype=np.float64)
    for s in range(0, n_cells, chunk):
        e = min(s + chunk, n_cells)
        blk = X[s:e]
        indptr, idx, dat = blk.indptr, blk.indices, blk.data
        for i in range(blk.shape[0]):
            a, b = indptr[i], indptr[i + 1]
            nd = b - a
            if nd == 0:
                continue
            v = dat[a:b]
            mr = fixed_max_rank if fixed_max_rank else max(1, int(round(max_rank_frac * nd)))
            if mr > nd:
                mr = nd
            # rank 1 = highest expression in this cell; ties get the midpoint
            order = np.argsort(-v, kind="stable")
            r = np.empty(nd, dtype=np.float64)
            r[order] = np.arange(1, nd + 1)
            uniq, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
            if len(uniq) < nd:
                sums = np.bincount(inv, weights=r, minlength=len(uniq))
                r = sums[inv] / cnt[inv]
            inside = r <= mr
            if inside.any():
                np.add.at(acc, idx[a:b][inside], (mr - r[inside] + 1.0) / mr)
    return acc / n_cells


def main():
    import anndata as ad
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", default=f"{ROOT}/data/CD4_LUAD_data/CD4_raw_data.h5ad")
    ap.add_argument("--ref", default='Na"ive/TCM')
    ap.add_argument("--max-rank-frac", type=float, default=0.05)
    ap.add_argument("--fixed-max-rank", type=int, default=100,
                    help="same maxRank for every cell; 0 reverts to the fraction, which "
                         "is depth-confounded (see gene_aucell docstring)")
    ap.add_argument("--min-det", type=float, default=0.05)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", default=f"{ROOT}/results/luad_cd4_state_gene_aucell.csv")
    a = ap.parse_args()

    A = ad.read_h5ad(a.h5ad)
    lab = A.obs["cell_type_fine"].astype(str).str.split("|").str[-1].str.strip().values
    groups = {"naive": lab == a.ref, "preexh": lab == "Pre-exh",
              "exh": lab == "Exh", "treg": lab == "Tregs"}
    for k, v in groups.items():
        print(f"  {k:7} {v.sum():,} cells", flush=True)

    X = A.X.tocsr() if sp.issparse(A.X) else sp.csr_matrix(A.X)
    d = pd.DataFrame({"gene": np.array(A.var_names)})
    for k, v in groups.items():
        print(f"  scoring {k} ...", flush=True)
        sub = X[v]
        d[f"auc_{k}"] = gene_aucell(sub, a.max_rank_frac,
                                    fixed_max_rank=a.fixed_max_rank or None)
        d[f"det_{k}"] = np.asarray((sub > 0).mean(axis=0)).ravel()
    for k in ("preexh", "exh", "treg"):
        d[f"{k}_auc_d"] = d[f"auc_{k}"] - d.auc_naive
        d[f"{k}_det_d"] = d[f"det_{k}"] - d.det_naive
    d.to_csv(a.out, index=False)

    keep = d[(d[[f"det_{k}" for k in groups]].max(axis=1) >= a.min_det)
             & (~d.gene.isin(LINEAGE))]
    for state, nm in (("preexh", "PRE-EXH"), ("exh", "EXH"), ("treg", "TREG")):
        t = keep.nlargest(a.top, f"{state}_auc_d")
        print(f"\n{'='*104}\nTOP {a.top}  {nm} vs NAIVE  by per-gene AUCell "
              f"(expression level; maxRank={a.fixed_max_rank or f'{a.max_rank_frac:.0%} of detected'})"
              f"\n{'='*104}")
        cols = ["gene", f"auc_naive", f"auc_{state}", f"{state}_auc_d",
                "det_naive", f"det_{state}", f"{state}_det_d"]
        print(t[cols].round(4).to_string(index=False))
        t[cols].to_csv(f"{ROOT}/results/luad_top{a.top}_{state}_vs_naive_aucell.csv",
                       index=False)
    print(f"\n-> {a.out} and three per-state CSVs")


if __name__ == "__main__":
    main()
