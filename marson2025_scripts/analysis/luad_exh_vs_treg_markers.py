#!/usr/bin/env python
"""Derive a LUAD CD4 exhaustion signature that is specific AGAINST Tregs, not just against
"the rest".

Three problems with ranking Exh+Pre-exh against the whole remaining CD4 compartment:

1. TREG CONTAMINATION. Tregs are 10,249 cells against 3,002 Exh+Pre-exh, and they score as
   high on the dataset's own exhaustion score as the exhausted clusters do (exhau_score1:
   Tregs 0.13, Exh 0.12 -- Tregs are the highest cluster). Anything Exh and Treg share
   therefore reads as "exhaustion". Measured directly, TIGIT is detected in 64.6% of Tregs
   against 57.1% of Exh and CTLA4 in 60.2% against 58.7% -- both are MORE Treg than
   exhausted here -- while TNFRSF18 and TNFRSF4 separate them by under 0.05.

2. SEQUENCING DEPTH. Exh cells have a median 1,665 genes detected against 1,196 for
   Naive/TCM, 1,251 for CCL5+ mem/eff and 1,285 for Tregs -- about 35% more. A raw
   detection difference therefore rewards every broadly expressed gene, which put
   housekeeping genes at a median 84th percentile and CD4 itself at the 100th in the
   original ranking.

3. PARTIAL CIRCULARITY, which this script cannot fix and which the caller should keep in
   mind. The Exh and Pre-exh labels were assigned by the dataset's authors using
   exhaustion marker scores (Exh ranks 1st on exhau_score2 and exhau_score3). The
   underlying clusters are unsupervised, so the group is transcriptionally real, but any
   signature derived from it partly recovers the markers used to name it.

The score here is the MINIMUM of the two specificities, each depth-corrected against a
detection-matched background:

    spec_rest = det(Exh) - det(rest, excluding Tregs)
    spec_treg = det(Exh) - det(Tregs)
    score     = min(spec_rest_corrected, spec_treg_corrected)

Taking the minimum means a gene has to beat BOTH comparisons -- it cannot qualify by being
a Treg gene that happens to be rare in naive cells. Corrections are subtractions of the
detection-bin median, not z-scores: no spread denominator.
"""
import argparse
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = "/athena/cayuga_0014/scratch/nic4030"
LINEAGE = {"CD4", "CD3E", "CD3D", "CD3G", "TRAC", "TRBC1", "TRBC2", "PTPRC", "CD2",
           "LCK", "CD28", "CD5", "CD6"}


def main():
    import anndata as ad
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", default=f"{ROOT}/data/CD4_LUAD_data/CD4_raw_data.h5ad")
    ap.add_argument("--target", nargs="+", default=["Exh", "Pre-exh"])
    ap.add_argument("--treg", default="Tregs")
    ap.add_argument("--bins", type=int, default=40)
    ap.add_argument("--min-det", type=float, default=0.10,
                    help="minimum detection in the target clusters")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--out", default=f"{ROOT}/results/luad_cd4_exh_vs_treg_markers.csv")
    a = ap.parse_args()

    ad_ = ad.read_h5ad(a.h5ad)
    lab = ad_.obs["cell_type_fine"].astype(str).str.split("|").str[-1].str.strip().values
    exh = np.isin(lab, a.target)
    treg = lab == a.treg
    rest = ~exh & ~treg
    print(f"Exh+Pre-exh {exh.sum():,}   Tregs {treg.sum():,}   rest {rest.sum():,}")

    X = ad_.X.tocsc() if sp.issparse(ad_.X) else sp.csc_matrix(ad_.X)
    det = (X > 0).astype(np.float32)
    d = pd.DataFrame({
        "gene": np.array(ad_.var_names),
        "det_exh": np.asarray(det[exh].mean(axis=0)).ravel(),
        "det_treg": np.asarray(det[treg].mean(axis=0)).ravel(),
        "det_rest": np.asarray(det[rest].mean(axis=0)).ravel(),
    })
    d["spec_rest"] = d.det_exh - d.det_rest
    d["spec_treg"] = d.det_exh - d.det_treg
    d["det_overall"] = d[["det_exh", "det_treg", "det_rest"]].mean(axis=1)
    d["bin"] = pd.qcut(d.det_overall, a.bins, labels=False, duplicates="drop")
    for c in ("spec_rest", "spec_treg"):
        d[c + "_c"] = d[c] - d.groupby("bin")[c].transform("median")
    d["score"] = d[["spec_rest_c", "spec_treg_c"]].min(axis=1)

    keep = d[(d.det_exh >= a.min_det) & (~d.gene.isin(LINEAGE))].sort_values(
        "score", ascending=False)
    print(f"\n{len(keep):,} genes with >={a.min_det:.0%} detection in the target clusters")
    print(f"\n=== top {a.top} by min(vs rest, vs Treg), depth-corrected ===")
    print(keep.head(a.top)[["gene", "det_exh", "det_treg", "det_rest",
                            "spec_rest_c", "spec_treg_c", "score"]]
              .round(3).to_string(index=False))
    old = ["CXCL13","TIGIT","TNFRSF18","TNFRSF4","ICA1","NR3C1","ITM2A","CTLA4","IL6ST",
           "TOX2","TOX","KLRB1","BTLA","LIMS1","NMB","RNF19A","PDCD1","CPM","PHACTR2",
           "SIRPG"]
    r = {g: int((keep.score > keep.loc[keep.gene == g, "score"].iloc[0]).sum()) + 1
         for g in old if (keep.gene == g).any()}
    print("\n=== where the old luad20 genes land once Tregs are excluded ===")
    for g in old:
        print(f"  {g:9} rank {r.get(g, '-- dropped (below detection floor)')}")
    d.to_csv(a.out, index=False)
    print(f"\n-> {a.out}")
    print("\nsuggested panel, top 20:")
    print("  " + ", ".join(f'"{g}"' for g in keep.gene.head(20)))


if __name__ == "__main__":
    main()
