#!/usr/bin/env python
"""Remove the TCR-signal-strength component from the exhaustion ranking.

This is the IFN-gamma baseline idea, redirected at the axis that turned out to matter.
IFNG knockout cannot serve as a baseline (n_DE = 1) and the IFN module turned out not to
confound the panel at all: rho(exhaustion, IFN module) = -0.134 at 8h and +0.037 at 48h,
the wrong sign for the confound hypothesis, and correcting for it left the ranking at
rho +0.986 -- a no-op.

What DOES drive the panel is TCR signal strength. Before and after the IFN correction the
favourable tail is almost entirely TCR signalosome: LCP2, ZAP70, CD3G, PLCG1, LAT, VAV1,
CD3E, CD247, LCK. PDCD1/LAG3/CTLA4 are directly TCR-induced, so knocking out the receptor
complex lowers them without reversing anything. The TCR-activation panel missed this
because it is built from early activation genes (IL2RA, CD69, MYC, IL2) that have largely
decayed by 48h, so it does not track sustained signal.

So the baseline is defined the way you wanted -- from knockouts -- but from the ones that
work: the TCR-loss axis is the mean whole-transcriptome log2FC of the signalosome
knockouts. Every perturbation is projected onto that axis, and the exhaustion effect is
taken net of the projection. A perturbation that reduces the panel only by muting TCR
signalling projects strongly and loses its score; one that reduces it by another route
keeps it.

The axis is built from the whole transcriptome, not from the panel, so it is not fitted to
the thing being corrected.

No cytotoxicity panel: that is a CD8 effector program and CD4's function is help.
"""
import argparse, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = "/athena/cayuga_0014/scratch/nic4030"
PANEL = ["LAG3", "PDCD1", "CTLA4", "HAVCR2", "TIGIT", "TOX", "LAYN", "ENTPD1"]
SIGNALOSOME = ["CD3D", "CD3E", "CD3G", "CD247", "LCP2", "ZAP70", "LAT", "PLCG1",
               "VAV1", "LCK", "ITK", "FYN"]


def main():
    import h5py
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--de-stats", default=f"{ROOT}/data/marson2025_data/GWCD4i.DE_stats.h5ad")
    ap.add_argument("--min-de", type=int, default=100)
    ap.add_argument("--conds", nargs="+", default=["Stim8hr", "Stim48hr"])
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", default=f"{ROOT}/results/aucell/tcr_corrected.csv")
    a = ap.parse_args()

    with h5py.File(a.de_stats, "r") as f:
        def ocol(n):
            g = f[f"obs/{n}"]
            if isinstance(g, h5py.Group):
                c = np.array([x.decode() if isinstance(x, bytes) else str(x)
                              for x in g["categories"][:]])
                return c[g["codes"][:]]
            return g[:]
        var = np.array([x.decode() if isinstance(x, bytes) else str(x)
                        for x in f["var/gene_name"][:]])
        pert, cond, nde = (ocol("target_contrast_gene_name"), ocol("culture_condition"),
                           ocol("n_total_de_genes"))
        keep = np.sort(np.where(np.isin(cond, a.conds) & (nde >= a.min_de))[0])
        L = f["layers/log_fc"][keep, :]
    L = np.nan_to_num(L)
    meta = pd.DataFrame(dict(pert=pert[keep], cond=cond[keep], n_de=nde[keep]))
    pidx = [int(np.where(var == g)[0][0]) for g in PANEL if (var == g).sum() == 1]
    pnames = [g for g in PANEL if (var == g).sum() == 1]
    meta["exh"] = L[:, pidx].mean(axis=1)

    used = sorted(set(SIGNALOSOME) & set(meta.pert))
    print(f"{len(meta):,} rows, {meta.pert.nunique():,} active perturbations")
    print(f"TCR-loss axis built from {len(used)} signalosome knockouts: {used}")
    if len(used) < 3:
        sys.exit("too few signalosome knockouts pass the activity gate")

    # axis per condition, from the whole transcriptome, excluding the panel genes so the
    # correction is not fitted to its own target
    mask = np.ones(L.shape[1], bool); mask[pidx] = False
    meta["proj"] = np.nan
    for c in a.conds:
        rows = np.where(meta.cond.to_numpy() == c)[0]
        ref = rows[np.isin(meta.pert.to_numpy()[rows], used)]
        if len(ref) < 3:
            print(f"  {c}: only {len(ref)} reference knockouts, skipped")
            continue
        axis = L[ref][:, mask].mean(axis=0)
        axis = axis / np.linalg.norm(axis)
        meta.loc[rows, "proj"] = L[rows][:, mask] @ axis
    meta = meta.dropna(subset=["proj"])

    print("\n=== how much of the panel effect is TCR signal loss? ===")
    for c in a.conds:
        s = meta[meta.cond == c]
        if len(s) > 20:
            print(f"  {c:9} rho(exhaustion effect, TCR-loss projection) = "
                  f"{spearmanr(s.exh, s.proj)[0]:+.3f}   (n={len(s):,})")

    meta["exh_resid"] = np.nan
    for c, g in meta.groupby("cond"):
        b = np.polyfit(g.proj, g.exh, 1)
        meta.loc[g.index, "exh_resid"] = g.exh - np.polyval(b, g.proj)

    agg = meta.groupby("pert").agg(n_cond=("cond", "size"), n_de=("n_de", "max"),
                                   exh=("exh", "mean"), proj=("proj", "mean"),
                                   exh_resid=("exh_resid", "mean"))
    agg = agg[agg.n_cond >= 2]
    agg["rank_before"] = agg.exh.rank().astype(int)
    agg["rank_after"] = agg.exh_resid.rank().astype(int)
    agg["moved"] = agg.rank_after - agg.rank_before
    print(f"\n{len(agg):,} perturbations in both conditions; "
          f"rho(before, after) = {spearmanr(agg.exh, agg.exh_resid)[0]:+.3f}")

    print(f"\n=== top {a.top} AFTER removing TCR signal loss ===")
    t = agg.sort_values("exh_resid").head(a.top)
    print(t[["exh_resid", "exh", "proj", "rank_before", "n_de"]].round(3).to_string())
    print(f"\n=== biggest DEMOTIONS (were top, were just TCR signal loss) ===")
    d = agg[agg.rank_before <= 40].sort_values("moved", ascending=False).head(12)
    print(d[["rank_before", "rank_after", "exh", "exh_resid", "proj"]].round(3).to_string())
    agg.to_csv(a.out)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
