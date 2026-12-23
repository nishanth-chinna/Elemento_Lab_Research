#!/usr/bin/env python
"""Panel grid: three LUAD contrasts x several sizes x {all genes, lineage genes dropped}.

Panel size is NOT a statistical-power knob here -- the matched null draws the same number
of genes -- so this measures dilution: do weaker-loading genes help or hurt?
"""
import os
import argparse
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
CONTRASTS = {"exh_preexh": ("Exh", "Pre-exh"), "exh": ("Exh",), "preexh": ("Pre-exh",)}
# Pre-exh vs Exh: what the PROGENITOR state has that terminal exhaustion has lost. Unlike
# the vs-Naive panels this is not a "not naive" axis, so it isolates progenitor biology.
VS_EXH = {"preexh_vs_exh": (("Pre-exh",), ("Exh",))}
# T-cell identity / proximal TCR. Higher in Exh vs Naive for reasons of lineage and
# activation, not exhaustion; they are what makes a TCR knockout look exhaustion-reducing.
LINEAGE = {"CD2", "CD3D", "CD3E", "CD3G", "CD4", "CD8A", "CD8B", "CKLF", "PTPRC", "CD5",
           "CD28", "LCK", "ZAP70", "LAT", "LCP2", "VAV1", "PLCG1", "CD247", "THEMIS",
           "ITK", "TRAC", "TRBC1", "TRBC2", "CD6", "CD7", "IL7R", "SELL", "CCR7"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5ad", default=str(ROOT / "data/pie_data/luad_context/cd4_luad_contexts.h5ad"))
    ap.add_argument("--preds", default=str(ROOT / "results/cd4_perturb/pie/"
                                                  "cd4_perturb_shared_lr1e4_30k/infer/luad_zeroshot.parquet"))
    ap.add_argument("--sizes", default="10,15,20,25,30,40,50")
    ap.add_argument("--out-dir", default=str(ROOT / "data/panels/grid"))
    a = ap.parse_args()

    import sys, anndata as ad, scipy.sparse as sp
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from luad_transfer_eval import read_preds

    genes, _ = read_preds(a.preds)
    genes = list(genes)
    adata = ad.read_h5ad(a.h5ad)
    ct = adata.obs["luad_cell_type"].astype(str).to_numpy()
    nai = np.array([("ive/TCM" in x) or x.startswith("Na") for x in ct])
    X = sp.csr_matrix(adata.X, dtype=np.float64)
    tot = np.asarray(X.sum(axis=1)).ravel(); tot[tot == 0] = 1.0
    X = sp.diags(1e4 / tot) @ X
    X.data = np.log1p(X.data)
    gi = {g: i for i, g in enumerate(adata.var_names.astype(str))}
    cols = np.array([gi.get(g, -1) for g in genes]); ok = cols >= 0
    m_nai = np.asarray(X[nai].mean(axis=0)).ravel()

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    sizes = [int(s) for s in a.sizes.split(",")]
    rows = []
    for name, labels in CONTRASTS.items():
        sel = np.isin(ct, list(labels))
        axis = np.zeros(len(genes))
        axis[ok] = np.asarray(X[sel].mean(axis=0)).ravel()[cols[ok]] - m_nai[cols[ok]]
        order = np.argsort(-axis)
        ranked = [genes[i] for i in order]
        ranked_nl = [g for g in ranked if g not in LINEAGE]
        for tag, lst in (("", ranked), ("_nolin", ranked_nl)):
            for n in sizes:
                top = lst[:n]
                f = out / f"{name}{n}{tag}_genes.txt"
                f.write_text("\n".join(top) + "\n")
                dropped = [g for g in ranked[:n] if g in LINEAGE] if tag else []
                rows.append((f"{name}{n}{tag}", len(top),
                             f"{axis[genes.index(top[0])]:+.2f}",
                             f"{axis[genes.index(top[-1])]:+.2f}",
                             ",".join(dropped) or "-"))
    # Pre-exh vs Exh: reference is Exh, not Naive, so this is not a "not naive" axis --
    # it isolates what the progenitor state has that terminal exhaustion has lost.
    for name, (num, den) in VS_EXH.items():
        sn, sd = np.isin(ct, list(num)), np.isin(ct, list(den))
        axis = np.zeros(len(genes))
        axis[ok] = (np.asarray(X[sn].mean(axis=0)).ravel()[cols[ok]]
                    - np.asarray(X[sd].mean(axis=0)).ravel()[cols[ok]])
        ranked = [genes[i] for i in np.argsort(-axis)]
        ranked_nl = [g for g in ranked if g not in LINEAGE]
        for tag, lst in (("", ranked), ("_nolin", ranked_nl)):
            for n in sizes:
                top = lst[:n]
                (out / f"{name}{n}{tag}_genes.txt").write_text("\n".join(top) + "\n")
                rows.append((f"{name}{n}{tag}", len(top),
                             f"{axis[genes.index(top[0])]:+.2f}",
                             f"{axis[genes.index(top[-1])]:+.2f}",
                             ",".join(g for g in ranked[:n] if g in LINEAGE) if tag else "-"))
        print(f"\n[{name}] {'+'.join(num)} ({int(sn.sum()):,}) vs {'+'.join(den)} "
              f"({int(sd.sum()):,})\n  top 25: {ranked[:25]}")

    w = max(len(r[0]) for r in rows)
    print(f"{'panel':<{w}}  {'n':>3}  {'max':>6}  {'min':>6}  lineage genes displaced")
    for r in rows:
        print(f"{r[0]:<{w}}  {r[1]:>3}  {r[2]:>6}  {r[3]:>6}  {r[4]}")
    print(f"\nwrote {len(rows)} panels to {out}")


if __name__ == "__main__":
    main()
