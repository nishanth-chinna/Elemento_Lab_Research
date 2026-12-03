#!/usr/bin/env python
"""Per-gene behaviour of every candidate exhaustion marker, instead of one composite score.

A composite panel hides which gene is doing the work. In exh8e only three of eight genes
are detected in more than 60% of cells (LAG3 86%, HAVCR2 77%, CTLA4 72%), so the score is
largely those three -- and two of them are the CD8-biased ones (Crawford 2014, verified:
Cd244/Havcr2/Lilrb4 CD8-biased, Ctla4/Cd200/Btla CD4-biased, LAG-3 "mutual, though
slightly CD8+ biased"). Scoring genes individually makes that visible rather than implicit.

Correlation here is ACROSS PERTURBATIONS, not across cells: for each gene, its pseudobulk
log2FC under every active perturbation, then gene-vs-gene Spearman. Two genes correlate if
the same knockouts move them the same way, which is the property a panel actually needs --
a panel is only coherent if its members respond together.

This deliberately avoids per-cell co-detection, which is confounded two ways: dropout
attenuates everything toward zero, and conditioning on detection induces negative
correlation between members (Berkson). Pseudobulk log2FC per perturbation has neither
problem.

Control genes from the cyto / mem_eff / treg panels are included so the exhaustion genes
can be read against something: a marker that correlates with the Treg block as strongly as
with the other checkpoints is not measuring exhaustion in CD4.
"""
import argparse, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

ROOT = "/athena/cayuga_0014/scratch/nic4030"
GROUPS = {
    "panel":   ["LAG3", "PDCD1", "CTLA4", "HAVCR2", "TIGIT", "TOX", "LAYN", "ENTPD1",
                "CXCL13"],
    "CD4-lit": ["CD200", "BTLA", "CXCR6", "MAF", "TNFRSF4", "ICOS", "TOX2", "IL10",
                "IL21", "PRDM1", "EOMES", "ZEB2", "NFIL3", "XBP1", "IKZF2", "SOX4"],
    "cyto":    ["PRF1", "GNLY", "NKG7", "GZMB", "GZMA", "IFNG"],
    "mem_eff": ["IL7R", "CXCR3", "TBX21", "TNF", "GZMK", "CD40LG", "TCF7"],
    "treg":    ["FOXP3", "IL2RA", "IKZF2", "TNFRSF18"],
}
# dataviz reference palette: diverging blue <-> red with a NEUTRAL GRAY midpoint
DIVERGING = LinearSegmentedColormap.from_list(
    "bwr_neutral", ["#2a78d6", "#8fb6e8", "#f0efec", "#eb9b9b", "#d03b3b"])
INK, MUTED, GRAY = "#0b0b0b", "#52514e", "#c9c8c3"


def load_lfc(de_h5ad, genes, min_de, conds):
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
        keep = np.where(np.isin(cond, conds) & (nde >= min_de))[0]
        cols, missing = {}, []
        for g in genes:
            w = np.where(var == g)[0]
            (cols.__setitem__(g, int(w[0])) if len(w) == 1 else missing.append(g))
        order = sorted(cols, key=lambda g: cols[g])
        idx = [cols[g] for g in order]
        M = f["layers/log_fc"][np.sort(keep), :][:, idx]
    df = pd.DataFrame(M, columns=order)
    df["pert"] = pert[np.sort(keep)]
    df["cond"] = cond[np.sort(keep)]
    return df, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--de-stats", default=f"{ROOT}/data/marson2025_data/GWCD4i.DE_stats.h5ad")
    ap.add_argument("--min-de", type=int, default=100)
    ap.add_argument("--conds", nargs="+", default=["Stim8hr", "Stim48hr"])
    ap.add_argument("--outdir", default=f"{ROOT}/results/aucell/figures")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    genes, group_of = [], {}
    for k, gs in GROUPS.items():
        for g in gs:
            if g not in group_of:
                genes.append(g); group_of[g] = k
    df, missing = load_lfc(a.de_stats, genes, a.min_de, a.conds)
    if missing:
        print(f"not in var, dropped: {missing}")
    gl = [g for g in genes if g in df.columns]
    print(f"{len(df):,} perturbation x condition rows, {df.pert.nunique():,} perturbations, "
          f"{len(gl)} genes")

    X = df[gl]
    C = X.corr(method="spearman")
    d = squareform(np.clip(1 - C.values, 0, 2), checks=False)
    order = [gl[i] for i in leaves_list(linkage(d, "average"))]
    C = C.loc[order, order]

    print("\nper-gene: how variable is it, and what does it track?")
    exh = [g for g in gl if group_of[g] == "panel" and g != "CXCL13"]
    rows = []
    for g in order:
        o = [x for x in exh if x != g]
        rows.append(dict(gene=g, group=group_of[g], sd_lfc=X[g].std(),
                         mean_abs=X[g].abs().mean(),
                         r_panel=C.loc[g, o].mean(),
                         r_treg=C.loc[g, [x for x in gl if group_of[x] == "treg" and x != g]].mean(),
                         r_cyto=C.loc[g, [x for x in gl if group_of[x] == "cyto" and x != g]].mean()))
    t = pd.DataFrame(rows).sort_values("r_panel", ascending=False)
    print(t.round(3).to_string(index=False))
    t.to_csv(os.path.join(a.outdir, "gene_correlation_summary.csv"), index=False)

    n = len(order)
    fig, ax = plt.subplots(figsize=(0.42 * n + 3.2, 0.42 * n + 2.4))
    im = ax.imshow(C.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    cols = {"panel": "#2a78d6", "CD4-lit": "#eb6834", "cyto": "#1baf7a",
            "mem_eff": MUTED, "treg": "#d03b3b"}
    ax.set_xticklabels(order, rotation=90, fontsize=7.5)
    ax.set_yticklabels(order, fontsize=7.5)
    for lab in ax.get_xticklabels():
        lab.set_color(cols[group_of[lab.get_text()]])
    for lab in ax.get_yticklabels():
        lab.set_color(cols[group_of[lab.get_text()]])
    cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.02)
    cb.set_label("Spearman across perturbations", fontsize=8, color=MUTED)
    handles = [plt.Line2D([], [], marker="s", ls="", ms=8, color=c, label=k)
               for k, c in cols.items()]
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=5,
              loc="lower center", bbox_to_anchor=(.5, -0.22))
    ax.set_title("Do the panel genes respond to the same perturbations?\n"
                 f"pseudobulk log2FC, {df.pert.nunique():,} active perturbations, "
                 f"{'+'.join(a.conds)}", fontsize=10.5, color=INK)
    fig.tight_layout()
    p = os.path.join(a.outdir, "fig8_gene_correlation.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"\n-> {p}")


if __name__ == "__main__":
    main()
