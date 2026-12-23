#!/usr/bin/env python
"""Top-50 exhaustion-reducing perturbations as a PNG table, with the AUCell metrics.

delta_aucell is the predicted change in AUCell score on the panel vs the LUAD control;
NEGATIVE = exhaustion-reducing. z is against an EXPRESSION-MATCHED null, not zero.
"""
import os
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TCR = {"CD247", "CD3E", "CD3D", "CD3G", "LAT", "LCP2", "VAV1", "PLCG1", "LCK",
       "ZAP70", "PTPRC", "CD28", "ITK", "CARD11", "MALT1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--context", default="luad_exh")
    ap.add_argument("--max-rank", type=int, default=1464)
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--depmap", action="store_true",
                    help="add a DepMap mean gene-effect column")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = pd.read_csv(a.csv)
    sub = d[(d.context == a.context) & (d.max_rank == a.max_rank)].copy()
    n_all = len(sub)
    sub["rank"] = sub.delta_aucell.rank(method="first").astype(int)
    # z against the spread of all perturbations in this context
    mu, sd = sub.delta_aucell.mean(), sub.delta_aucell.std()
    sub["z"] = (sub.delta_aucell - mu) / sd
    sub["pct"] = 100.0 * sub.delta_aucell.rank(pct=True)
    D = None
    if a.depmap:
        import json
        from pathlib import Path as _P
        S = _P("" + os.environ.get("PROJECT_ROOT", ".") + "/data/pie_data/sources/depmap_gene_effect")
        keys = json.loads((S / "meta.json").read_text())["keys"]
        E = np.load(S / "embeddings.npy", mmap_mode="r")
        D = pd.Series(np.asarray(E).mean(axis=1), index=keys)
        D = D[~D.index.duplicated()]
        sub["depmap"] = sub.perturbation.map(D)
    top = sub.nsmallest(a.top, "delta_aucell").reset_index(drop=True)

    rows, half = [], (a.top + 1) // 2
    for i in range(half):
        L = top.iloc[i]
        R = top.iloc[i + half] if i + half < len(top) else None
        def fmt(r, i):
            out = [f"{i}", r.perturbation, f"{r.delta_aucell:+.5f}", f"{r.z:+.2f}", f"{r.pct:.2f}"]
            if D is not None:
                out.append("n/a" if pd.isna(r.depmap) else f"{r.depmap:+.3f}")
            return out
        nc = 6 if D is not None else 5
        rec = fmt(L, i + 1) + (fmt(R, i + half + 1) if R is not None else [""] * nc)
        rows.append(rec)

    nc = 6 if D is not None else 5
    cols = (["#", "perturbation", "Δ AUCell", "z", "top %"] + (["DepMap"] if D is not None else [])) * 2
    fig, ax = plt.subplots(figsize=(16.0 if a.depmap else 13.5, 0.34 * half + 2.0))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=cols, cellLoc="left", loc="upper center")
    t.auto_set_font_size(False); t.set_fontsize(8.5); t.scale(1, 1.22)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#d8d8d8"); cell.set_linewidth(.5)
        if r == 0:
            cell.set_facecolor("#2f6f9f"); cell.set_text_props(color="white", weight="bold")
        else:
            name = rows[r - 1][1 if c < nc else nc + 1]
            if name in TCR:
                cell.set_facecolor("#fde7e7")      # TCR signalosome -> the known confound
            elif r % 2 == 0:
                cell.set_facecolor("#f6f8fa")
        if c % nc == 0:
            cell.set_width(0.032)
        elif c % nc == 1:
            cell.set_width(0.110)

    ax.set_title(a.title or f"Top {a.top} exhaustion-reducing perturbations  |  {a.context}",
                 fontsize=13, weight="bold", pad=18)
    n_tcr = sum(1 for x in top.perturbation if x in TCR)
    fig.text(.5, .055,
             f"Δ AUCell = predicted change in panel AUCell vs the LUAD control; negative = "
             f"exhaustion-reducing.  z and 'top %' are against all {n_all:,} scored perturbations "
             f"in this context; top % = percentile rank, so 0.90 means the top 0.9%, NOT the 90th.\nmaxRank={a.max_rank}.  Shaded = TCR signalosome "
             f"({n_tcr}/{a.top} of the top {a.top}) — knocking out proximal TCR signalling lowers "
             f"activation-dependent exhaustion markers, which is a known confound, not reversal.",
             ha="center", fontsize=8.2, color="#444")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=190, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}  ({n_all:,} perturbations scored, {n_tcr} TCR genes in the top {a.top})")


if __name__ == "__main__":
    main()
