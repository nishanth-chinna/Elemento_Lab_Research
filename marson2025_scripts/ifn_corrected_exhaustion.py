#!/usr/bin/env python
"""Separate exhaustion from the IFN-gamma-driven component of checkpoint expression.

PDCD1, LAG3 and CTLA4 are induced by chronic activation as well as by exhaustion, so an
uncorrected panel scores both. An earlier check appeared to clear this, but it used the
TCR-ACTIVATION panel (IL2RA, CD69, MYC, TNFRSF4, IL2, LTA, CD38), which is a different axis
from interferon response -- the IFN axis was never tested.

IFNG knockout cannot serve as the baseline: n_DE is 1 in both stim conditions, so it does
nothing measurable (the checkpoint genes have the same problem as perturbation targets).
The receptor-pathway knockouts ARE active, but only at 8h -- IFNGR1 110 -> 3, IFNGR2
70 -> 2, STAT1 46 -> 2 going from Stim8hr to Stim48hr. IFN-gamma receptor signalling has
largely stopped mattering by 48h in this system, so a KO-anchored baseline is restricted
to Stim8hr.

Instead the correction uses an IFN-gamma RESPONSE MODULE (23 canonical IFN-induced genes
present in this data) as a covariate, which works in both conditions, and uses the pathway
knockouts to VALIDATE it: IFNGR1/IFNGR2/STAT1/JAK2/IRF1 knockouts must push the module
DOWN, and PTPN2 -- a brake on IFN signalling -- must push it UP. If those signs come out
wrong the module is not measuring interferon response and the correction means nothing.

No cytotoxicity panel anywhere: that is a CD8 effector program and CD4's function is help.
"""
import argparse, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = "/athena/cayuga_0014/scratch/nic4030"
PANEL = ["LAG3", "PDCD1", "CTLA4", "HAVCR2", "TIGIT", "TOX", "LAYN", "ENTPD1"]
IFN_RESPONSE = ["GBP1", "GBP2", "GBP4", "GBP5", "STAT1", "IRF1", "CXCL9", "CXCL10",
                "CXCL11", "TAP1", "PSMB9", "PSMB8", "CD74", "SOCS1", "WARS1", "UBE2L6",
                "ISG15", "IFI35", "IFIT3", "STAT2", "IRF9", "NLRC5", "CIITA"]
TCR_ACT = ["IL2RA", "CD69", "MYC", "TNFRSF4", "IL2", "LTA", "CD38"]
IFN_DOWN = ["IFNGR1", "IFNGR2", "STAT1", "JAK2", "IRF1"]   # KO should LOWER the module
IFN_UP = ["PTPN2"]                                          # a brake: KO should RAISE it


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
        pert, cond, nde = (ocol("target_contrast_gene_name"), ocol("culture_condition"),
                           ocol("n_total_de_genes"))
        keep = np.sort(np.where(np.isin(cond, conds) & (nde >= min_de))[0])
        cols = {g: int(np.where(var == g)[0][0]) for g in genes if (var == g).sum() == 1}
        order = sorted(cols, key=lambda g: cols[g])
        M = f["layers/log_fc"][keep, :][:, [cols[g] for g in order]]
    out = pd.DataFrame(M, columns=order)
    out["pert"], out["cond"], out["n_de"] = pert[keep], cond[keep], nde[keep]
    return out, order


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--de-stats", default=f"{ROOT}/data/marson2025_data/GWCD4i.DE_stats.h5ad")
    ap.add_argument("--min-de", type=int, default=100)
    ap.add_argument("--conds", nargs="+", default=["Stim8hr", "Stim48hr"])
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", default=f"{ROOT}/results/aucell/ifn_corrected.csv")
    a = ap.parse_args()

    want = PANEL + IFN_RESPONSE + TCR_ACT
    df, got = load(a.de_stats, want, a.min_de, a.conds)
    panel = [g for g in PANEL if g in got]
    ifn = [g for g in IFN_RESPONSE if g in got]
    tcr = [g for g in TCR_ACT if g in got]
    df["exh"] = df[panel].mean(axis=1)
    df["ifn"] = df[ifn].mean(axis=1)
    df["tcr"] = df[tcr].mean(axis=1)
    print(f"{len(df):,} rows, {df.pert.nunique():,} active perturbations")
    print(f"panel {len(panel)} genes, IFN module {len(ifn)}, TCR activation {len(tcr)}")

    print("\n=== VALIDATION: does the IFN module respond to IFN-pathway knockouts? ===")
    for cond in a.conds:
        c = df[df.cond == cond]
        base = c.ifn.std()
        print(f"  {cond}  (module SD across perturbations = {base:.3f})")
        for g in IFN_DOWN + IFN_UP:
            r = c[c.pert == g]
            if len(r):
                want_sign = "DOWN" if g in IFN_DOWN else "UP"
                v = float(r.ifn.iloc[0])
                ok = "OK " if ((v < 0) == (g in IFN_DOWN)) else "XX "
                print(f"    {ok}{g:8} ifn {v:+.3f} ({v/base:+.2f} SD)  expected {want_sign}"
                      f"   exh {float(r.exh.iloc[0]):+.3f}  n_DE {int(r.n_de.iloc[0])}")

    print("\n=== is the IFN axis actually confounding the panel? ===")
    for cond in a.conds:
        c = df[df.cond == cond]
        ri, _ = spearmanr(c.exh, c.ifn)
        rt, _ = spearmanr(c.exh, c.tcr)
        print(f"  {cond:9} rho(exhaustion, IFN module) {ri:+.3f}    "
              f"rho(exhaustion, TCR activation) {rt:+.3f}")
    print("  per gene, rho(gene, IFN module), pooled:")
    for g in panel:
        print(f"    {g:8} {spearmanr(df[g], df.ifn)[0]:+.3f}")

    # residualise exhaustion on the IFN module, within each condition
    df["exh_resid"] = np.nan
    for cond, g in df.groupby("cond"):
        b = np.polyfit(g.ifn, g.exh, 1)
        df.loc[g.index, "exh_resid"] = g.exh - np.polyval(b, g.ifn)
    agg = df.groupby("pert").agg(n_cond=("cond", "size"), n_de=("n_de", "max"),
                                 exh=("exh", "mean"), ifn=("ifn", "mean"),
                                 exh_resid=("exh_resid", "mean"))
    agg = agg[agg.n_cond >= 2]
    print(f"\n{len(agg):,} perturbations in both conditions")
    print(f"rho(raw exhaustion, IFN-corrected) = {spearmanr(agg.exh, agg.exh_resid)[0]:+.3f}")

    print(f"\n=== top {a.top} BEFORE correction ===")
    print(agg.sort_values("exh").head(a.top)[["exh", "ifn", "exh_resid", "n_de"]]
             .round(3).to_string())
    print(f"\n=== top {a.top} AFTER removing the IFN component ===")
    print(agg.sort_values("exh_resid").head(a.top)[["exh_resid", "exh", "ifn", "n_de"]]
             .round(3).to_string())
    agg.to_csv(a.out)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
