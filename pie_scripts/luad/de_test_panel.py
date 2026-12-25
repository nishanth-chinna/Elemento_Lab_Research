#!/usr/bin/env python
"""Donor-level pseudobulk DE behind the panels, and a volcano.

The panels were built by ranking a MEAN log-expression difference across CELLS -- no
variance, no test, no FDR. A cell-level Wilcoxon would not fix that: with ~24k cells from
37 patients it is pseudoreplicated (Squair et al. 2021) and calls nearly everything
significant. This aggregates to one pseudobulk profile per (patient, cell state) and tests
PAIRED across patients, so n is the number of patients, not the number of cells.
"""
import os
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
GROUPS = {"exh": ("Exh",), "preexh": ("Pre-exh",), "exh_preexh": ("Exh", "Pre-exh"),
          "treg": ("Tregs",)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5ad", default=str(ROOT / "data/CD4_LUAD_data/CD4_raw_data.h5ad"))
    ap.add_argument("--panel-dir", default=str(ROOT / "data/panels/grid_split"))
    ap.add_argument("--contrast", default="exh", choices=list(GROUPS))
    ap.add_argument("--panel-size", type=int, default=25)
    ap.add_argument("--min-cells", type=int, default=10,
                    help="a patient needs this many cells in BOTH states to be included")
    ap.add_argument("--gene-axis", default=str(ROOT / "data/pie_data/luad_context_split/"
                                                      "luad_gene_axis_14643.txt"))
    ap.add_argument("--out-dir", default=str(ROOT / "results/cd4_perturb/analysis/pie/de_panels"))
    a = ap.parse_args()

    import h5py, anndata.io as aio, scipy.sparse as sp, pandas as pd
    from scipy.stats import wilcoxon, ttest_rel
    from statsmodels.stats.multitest import multipletests

    with h5py.File(a.h5ad, "r") as f:
        ct = np.asarray(aio.read_elem(f["obs/cell_type"])).astype(str)
        sid = np.asarray(aio.read_elem(f["obs/Subject_ID"])).astype(str)
        genes = np.asarray(aio.read_elem(f["var/_index"])).astype(str)
        Xg = f["X"]; ip = Xg["indptr"][:]; ncol = int(Xg.attrs["shape"][1])
        grp = np.isin(ct, list(GROUPS[a.contrast]))
        nai = np.array([("ive/TCM" in x) or x.startswith("Na") for x in ct])
        # patients with enough cells in BOTH states -> paired design
        ok = sorted({s for s in set(sid)
                     if (grp & (sid == s)).sum() >= a.min_cells
                     and (nai & (sid == s)).sum() >= a.min_cells})
        print(f"{a.contrast}: {int(grp.sum()):,} cells vs Naive {int(nai.sum()):,}; "
              f"{len(ok)} patients with >={a.min_cells} in both (of {len(set(sid))})", flush=True)

        # ONE ascending pass over the CSR: read contiguous row spans, not one slice per
        # cell. Accumulate every (patient, state) profile in the same pass.
        want = {}
        for k, s_ in enumerate(ok):
            want[("g", k)] = np.flatnonzero(grp & (sid == s_))
            want[("n", k)] = np.flatnonzero(nai & (sid == s_))
        owner = np.full(ct.size, -1, dtype=np.int32)          # row -> profile index
        keys = sorted(want)
        for pi, key in enumerate(keys):
            owner[want[key]] = pi
        rows = np.flatnonzero(owner >= 0)
        acc = np.zeros((len(keys), ncol))
        SPAN = 200_000
        print(f"  streaming {rows.size:,} rows into {len(keys)} pseudobulk profiles", flush=True)
        for b in range(0, rows.size, SPAN):
            r = rows[b:b + SPAN]
            lo, hi = int(ip[r[0]]), int(ip[r[-1] + 1])
            dat = Xg["data"][lo:hi]; idx = Xg["indices"][lo:hi]
            starts = ip[r] - lo; ends = ip[r + 1] - lo
            for row, st, en in zip(r, starts, ends):
                if en > st:
                    np.add.at(acc[owner[row]], idx[st:en], dat[st:en])
        tot = acc.sum(1); tot[tot == 0] = 1.0
        prof = np.log1p(acc * 1e4 / tot[:, None])      # what the PANEL ranked on
        cpm = acc * 1e6 / tot[:, None]                 # for a conventional log2FC
        gi_ = {key: i for i, key in enumerate(keys)}

        A = np.vstack([prof[gi_[("g", k)]] for k in range(len(ok))])
        B = np.vstack([prof[gi_[("n", k)]] for k in range(len(ok))])
        Ca = np.vstack([cpm[gi_[("g", k)]] for k in range(len(ok))])
        Cb = np.vstack([cpm[gi_[("n", k)]] for k in range(len(ok))])

    diff = A - B
    lfc = diff.mean(0)                                  # panel-selection quantity
    # conventional log2 fold change: paired, per patient, on CPM with a +1 pseudocount
    log2fc = np.log2((Ca + 1.0) / (Cb + 1.0)).mean(0)
    p = np.ones(ncol)
    nz = np.flatnonzero(np.abs(diff).sum(0) > 0)
    if nz.size:                                   # one vectorised call over the gene axis
        p[nz] = wilcoxon(diff[:, nz], alternative="two-sided",
                         zero_method="zsplit", axis=0).pvalue
    fdr = multipletests(np.nan_to_num(p, nan=1.0), method="fdr_bh")[1]
    # Paired t-test on the pseudobulk log values. Wilcoxon is non-parametric and DISCRETE:
    # with n patients it has a hard p floor and only a few hundred distinct values, which is
    # why its volcano is banded. The t-test gives continuous p, as DESeq2/edgeR/limma would.
    tp = ttest_rel(A, B, axis=0).pvalue
    tp = np.nan_to_num(tp, nan=1.0)
    tfdr = multipletests(tp, method="fdr_bh")[1]

    axis = {l.strip() for l in open(a.gene_axis)} if Path(a.gene_axis).exists() else set(genes)
    d = pd.DataFrame({"gene": genes, "log2fc": log2fc, "mean_diff_pseudobulk": lfc,
                      "n_patients": len(ok), "p_wilcoxon": p, "fdr_wilcoxon": fdr,
                      "p_ttest": tp, "fdr": tfdr,
                      "frac_patients_up": (diff > 0).mean(0)})
    d = d[d.gene.isin(axis)].copy()
    # A new contrast has no panel yet: the DE has to run before build_panels_pseudobulk.py
    # can select one, so a missing file is not an error on the first pass.
    _pf = Path(a.panel_dir) / f"{a.contrast}{a.panel_size}_genes.txt"
    panel = [l.strip() for l in open(_pf) if l.strip()] if _pf.exists() else []
    d["in_panel"] = d.gene.isin(panel)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    d.sort_values("mean_diff_pseudobulk", ascending=False).to_csv(
        out / f"de_pseudobulk_{a.contrast}_vs_naive.csv", index=False)

    pn = d[d.in_panel]
    print(f"\npanel {a.contrast}{a.panel_size}: {len(pn)}/{len(panel)} on the gene axis")
    print(f"  FDR < 0.05 : {int((pn.fdr < 0.05).sum())}/{len(pn)}")
    print(f"  FDR < 0.10 : {int((pn.fdr < 0.10).sum())}/{len(pn)}")
    print(f"  median frac of patients with the gene UP: {pn.frac_patients_up.median():.2f}")
    print(f"  not significant: {sorted(pn[pn.fdr >= 0.05].gene)}")
    print(f"\ngenome-wide: {int((d.fdr < 0.05).sum()):,}/{len(d):,} genes at FDR<0.05  (n={len(ok)} patients)")
    # tie-break on EFFECT, not on fdr twice: nsmallest on both would pick the most
    # DOWN-regulated genes among the p-floor ties (the naive markers).
    lowest = d[d.fdr <= d.fdr.min() + 1e-12]
    topf = set(lowest.nlargest(a.panel_size, "mean_diff_pseudobulk").gene)
    from scipy.stats import spearmanr as _sr
    print(f"log2fc vs the panel's mean-diff ranking: rho = {_sr(d.log2fc, d.mean_diff_pseudobulk)[0]:+.3f}")
    print(f"mean-diff top {a.panel_size} vs (lowest-FDR, largest-effect) top {a.panel_size}: "
          f"{len(set(panel) & topf)}/{a.panel_size} shared")
    nfloor = int((d.p_wilcoxon <= d.p_wilcoxon.min() + 1e-15).sum())
    print(f"Wilcoxon FLOOR (why that test's volcano is banded): n={len(ok)} cannot go below "
          f"p={d.p_wilcoxon.min():.3g}; {nfloor:,} genes sit exactly there.")
    print(f"t-test p range: {d.p_ttest.min():.3g} .. 1.0 (continuous)  |  "
          f"FDR<0.05: wilcoxon {int((d.fdr_wilcoxon<0.05).sum()):,}  t-test {int((d.fdr<0.05).sum()):,}")
    print("  -> the test certifies significance but cannot RANK the top; ranking needs effect size.")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def volcano(xcol, xlabel, fname):
        # highlight the top 25 BY THIS PLOT'S OWN metric (FDR<0.05 first), not the shipped
        # panel -- otherwise the figure shows where panel genes land on a different axis and
        # reads as if that axis had selected them.
        top = set(d[d.fdr < 0.05].nlargest(a.panel_size, xcol).gene)
        y = -np.log10(np.maximum(d.fdr.values, 1e-300))
        fig, ax = plt.subplots(figsize=(9.8, 7.4))
        ax.scatter(d[xcol], y, s=5, c="#c9ced6", lw=0, label=f"all {len(d):,} genes")
        sg = d[d.fdr < 0.05]
        ax.scatter(sg[xcol], -np.log10(np.maximum(sg.fdr, 1e-300)), s=5, c="#7aa6c2", lw=0,
                   label=f"FDR < 0.05 ({len(sg):,})")
        pn_ = d[d.gene.isin(top)]
        ax.scatter(pn_[xcol], -np.log10(np.maximum(pn_.fdr, 1e-300)), s=48, c="#d1495b",
                   edgecolor="white", lw=.7, zorder=5,
                   label=f"top {a.panel_size} by this axis (FDR<0.05)")
        # stagger labels so they do not pile up
        for i, (_, r) in enumerate(pn_.sort_values(xcol, ascending=False).iterrows()):
            dy = 10 + 11 * (i % 4)
            ax.annotate(r.gene, (r[xcol], -np.log10(max(r.fdr, 1e-300))), fontsize=7,
                        xytext=(5, dy), textcoords="offset points", color="#8c1f30",
                        arrowprops=dict(arrowstyle="-", lw=.4, color="#d1495b", alpha=.6))
        ax.axhline(-np.log10(0.05), ls="--", lw=.8, c="#888")
        ax.axvline(0, ls="--", lw=.8, c="#888")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("-log10 FDR  (paired t-test across patients, BH)")
        n_ref = len(top & set(panel))
        ax.set_title(f"LUAD {'+'.join(GROUPS[a.contrast])} vs Naive/TCM  |  donor-level pseudobulk, "
                     f"n = {len(ok)} patients", fontsize=12, weight="bold")
        fig.text(.5, -0.005, f"Highlighted = top {a.panel_size} ranked by the x-axis metric "
                 f"(FDR<0.05); {n_ref}/{a.panel_size} of them are in the shipped "
                 f"{a.contrast}{a.panel_size} panel.", ha="center", va="top",
                 fontsize=8.6, color="#555")
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        fig.tight_layout(rect=[0, 0.035, 1, 1])
        f = out / fname
        fig.savefig(f, dpi=175, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"wrote {f}")

    volcano("log2fc", "log2 fold change  (%s vs Naive/TCM), paired per patient on pseudobulk CPM"
            % "+".join(GROUPS[a.contrast]), f"volcano_log2fc_{a.contrast}_vs_naive.png")
    volcano("mean_diff_pseudobulk",
            "mean log1p-CP10K difference  (%s - Naive/TCM)  <- the panel's ranking metric"
            % "+".join(GROUPS[a.contrast]), f"volcano_log1pdiff_{a.contrast}_vs_naive.png")


if __name__ == "__main__":
    main()
