#!/usr/bin/env python
"""
Derive a CD4-LUAD-specific exhaustion signature from the LUAD data itself, and rank any
gene you are considering against it.

Why: the panel in perturbation_predict_marson2025.py is largely CD8/TIL-derived and mixes
exhaustion-specific genes with acute-activation ones. Measured detection rates make the
problem concrete -- in 8h-stimulated screen control cells TNFRSF9 is detected in 86% of
cells, LAG3 71%, HAVCR2 69%, DUSP4 97%, because those are activation-inducible; in LUAD
they sit at 3.7%, 3.9%, 3.4%, 20%. A panel built on them scores "recently stimulated"
rather than "exhausted", which is the same activation/exhaustion confound that makes
TCR-signalling knockouts (IL2RG, MALT1, JAK1, BCL10, CARD11) look favourable.

Method: Wilcoxon rank-sum of Exh (+ Pre-exh) against the rest of the CD4 compartment,
then rank by SPECIFICITY (detection rate in the target clusters minus detection elsewhere)
rather than by fold change, which is dominated by near-zero genes.

    python derive_luad_exhaustion_markers.py
    python derive_luad_exhaustion_markers.py --query FOXP3 TOX2 MAF

Writes results/luad_cd4_exhaustion_markers_full.csv (every tested gene, ranked).

NOTE, two pandas-3 traps this script had to work around -- both fail silently:
  1. `Series.str.split("| ")` treats a MULTI-character pattern as a REGEX, so "| " means
     "empty or space", splits every character, and leaves "" as the last field. Every
     cluster label came back empty. Use a single-character literal split.
  2. scanpy's `select_groups` returns an empty match on arrow-backed string columns
     (IndexError in rank_genes_groups). Group columns must be object-dtype categoricals.
"""
import argparse

import numpy as np
import pandas as pd
import scanpy as sc

LUAD = "/athena/cayuga_0014/scratch/nic4030/data/CD4_LUAD_data/CD4_raw_data.h5ad"
OUT = "/athena/cayuga_0014/scratch/nic4030/results/luad_cd4_exhaustion_markers_full.csv"

# the panel currently in use, for the side-by-side report
CURRENT = ["PDCD1", "CXCL13", "TOX", "CTLA4", "TIGIT", "HAVCR2", "LAG3", "ENTPD1",
           "TNFRSF9", "RGS1", "RGS2", "DUSP4", "BTLA", "CD200", "IL21"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", default=LUAD)
    ap.add_argument("--target", nargs="+", default=["Exh", "Pre-exh"],
                    help="cluster labels treated as exhausted")
    ap.add_argument("--query", nargs="*", default=[],
                    help="extra genes to report ranks for")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    a = sc.read_h5ad(args.h5ad)
    key = next(k for k in ("cell_type_fine", "cell_type") if k in a.obs)
    lab = a.obs[key].astype(str).str.split("|").str[-1].str.strip()   # see trap 1
    print("clusters:", lab.value_counts().to_dict(), flush=True)

    grp = np.where(lab.isin(args.target), "target", "rest").astype(object)
    a.obs["g"] = pd.Categorical(grp)                                   # see trap 2
    print(f"target {int((grp == 'target').sum())} cells vs rest "
          f"{int((grp == 'rest').sum())}", flush=True)

    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.tl.rank_genes_groups(a, "g", groups=["target"], reference="rest", method="wilcoxon")
    d = sc.get.rank_genes_groups_df(a, "target")

    # specificity: how much more often the gene is DETECTED in exhausted cells. Fold change
    # alone rewards genes that are near zero everywhere, so a 4-fold change on 1% detection
    # outranks a real marker.
    tg = a.obs["g"].values == "target"
    X = a[:, d.names.tolist()].X
    det_t = np.asarray((X[tg] > 0).mean(0)).ravel()
    det_r = np.asarray((X[~tg] > 0).mean(0)).ravel()
    d = d.assign(det_target=det_t, det_rest=det_r, spec=det_t - det_r)
    d = d.sort_values("spec", ascending=False).reset_index(drop=True)
    d.insert(0, "rank", np.arange(1, len(d) + 1))
    d.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}  ({len(d)} genes)")

    print("\n=== top 25 by specificity ===")
    print(d.head(25)[["rank", "names", "logfoldchanges", "det_target", "det_rest",
                      "spec", "pvals_adj"]].round(3).to_string(index=False))

    idx = d.set_index("names")
    for title, genes in (("CURRENT PANEL", CURRENT), ("QUERIED", args.query)):
        if not genes:
            continue
        print(f"\n=== {title} ===")
        for g in genes:
            if g not in idx.index:
                print(f"  {g:10s} not tested (absent from the object)")
                continue
            r = idx.loc[g]
            flag = "" if (r.spec > 0.15 and r.pvals_adj < 1e-5) else "   <-- weak"
            print(f"  {g:10s} rank {int(r['rank']):5d}/{len(d)}  lfc {r.logfoldchanges:+6.2f}  "
                  f"det {r.det_target:.3f} vs {r.det_rest:.3f}  spec {r.spec:+.3f}  "
                  f"padj {r.pvals_adj:.1e}{flag}")


if __name__ == "__main__":
    main()
