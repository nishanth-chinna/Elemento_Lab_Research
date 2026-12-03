#!/usr/bin/env python
"""Which genes mark Exh, Pre-exh and Treg SEPARATELY, each against naive CD4 cells.

A single "exhaustion signature" hides the thing that matters for panel design: whether a
gene marks exhaustion, marks Tregs, or marks both. Scoring every state against ONE common
reference (Naive/TCM, the largest and least differentiated cluster) makes that visible,
and lets each gene be classified rather than ranked.

Depth correction is applied to every comparison. The clusters differ substantially in
sequencing depth -- median genes detected: Exh 1,665, Pre-exh 1,324, Treg 1,285, Naive
1,196 -- so a raw detection difference rewards broadly expressed genes, worst of all for
Exh. Each gene's specificity is reduced by the MEDIAN specificity of genes in its own
overall-detection bin, which is a subtraction, not a z-score.

Classes, using the depth-corrected detection difference against naive:
  EXH-SPECIFIC   up in Exh and/or Pre-exh, NOT up in Treg
  TREG-SPECIFIC  up in Treg, NOT up in Exh
  SHARED         up in both -- the genes that make an "exhaustion" panel score Tregs
  PROGRESSION    separates Exh from Pre-exh, i.e. tracks depth of exhaustion

CAVEAT on the labels: Exh and Pre-exh were named by the dataset's authors using exhaustion
marker scores (Exh ranks 1st on exhau_score2 and exhau_score3), so these classes partly
recover the markers used to define them. The clusters themselves are unsupervised.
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
    ap.add_argument("--ref", default='Na"ive/TCM')
    ap.add_argument("--bins", type=int, default=40)
    ap.add_argument("--min-det", type=float, default=0.10)
    ap.add_argument("--thr", type=float, default=0.05,
                    help="corrected detection difference counted as 'up'")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", default=f"{ROOT}/results/luad_cd4_state_markers.csv")
    a = ap.parse_args()

    A = ad.read_h5ad(a.h5ad)
    lab = A.obs["cell_type_fine"].astype(str).str.split("|").str[-1].str.strip().values
    groups = {"exh": lab == "Exh", "preexh": lab == "Pre-exh",
              "treg": lab == "Tregs", "naive": lab == a.ref}
    for k, v in groups.items():
        print(f"  {k:7} {v.sum():,} cells")
    if groups["naive"].sum() == 0:
        raise SystemExit(f"reference cluster {a.ref!r} not found: {sorted(set(lab))}")

    X = A.X.tocsc() if sp.issparse(A.X) else sp.csc_matrix(A.X)
    det = (X > 0).astype(np.float32)
    d = pd.DataFrame({"gene": np.array(A.var_names)})
    for k, v in groups.items():
        d[f"det_{k}"] = np.asarray(det[v].mean(axis=0)).ravel()
    d["det_overall"] = d[[f"det_{k}" for k in groups]].mean(axis=1)
    d["bin"] = pd.qcut(d.det_overall, a.bins, labels=False, duplicates="drop")
    for k in ("exh", "preexh", "treg"):
        raw = d[f"det_{k}"] - d.det_naive
        d[f"{k}_vs_naive"] = raw - raw.groupby(d.bin).transform("median")
    prog = d.det_exh - d.det_preexh
    d["exh_vs_preexh"] = prog - prog.groupby(d.bin).transform("median")

    k = d[(d[["det_exh", "det_preexh", "det_treg"]].max(axis=1) >= a.min_det)
          & (~d.gene.isin(LINEAGE))].copy()
    print(f"\n{len(k):,} genes with >={a.min_det:.0%} detection in at least one state")

    up = lambda c: k[c] >= a.thr
    k["klass"] = np.select(
        [up("exh_vs_naive") | up("preexh_vs_naive"), up("treg_vs_naive")],
        ["exh", "treg"], default="neither")
    both = (up("exh_vs_naive") | up("preexh_vs_naive")) & up("treg_vs_naive")
    k.loc[both, "klass"] = "shared"
    print("\nclass counts:", k.klass.value_counts().to_dict())

    cols = ["gene", "det_naive", "det_preexh", "det_exh", "det_treg",
            "exh_vs_naive", "preexh_vs_naive", "treg_vs_naive", "exh_vs_preexh"]
    for lab_, sel, sort in (
            ("EXH-SPECIFIC  (up in Exh/Pre-exh, NOT in Treg)", k.klass == "exh", "exh_vs_naive"),
            ("TREG-SPECIFIC (up in Treg, NOT in Exh)", k.klass == "treg", "treg_vs_naive"),
            ("SHARED        (up in BOTH -- these make an exhaustion panel score Tregs)",
             k.klass == "shared", "exh_vs_naive")):
        s = k[sel].sort_values(sort, ascending=False).head(a.top)
        print(f"\n=== {lab_} ===")
        print(s[cols].round(3).to_string(index=False))

    print(f"\n=== PROGRESSION: strongest Exh vs Pre-exh (deepening exhaustion) ===")
    print(k.nlargest(a.top, "exh_vs_preexh")[cols].round(3).to_string(index=False))
    k.to_csv(a.out, index=False)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
