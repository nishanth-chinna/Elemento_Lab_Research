#!/usr/bin/env python
"""Plots and the across-donor reproducibility test for the AUCell exhaustion scores.

Reads what aucell_exhaustion.py wrote under results/aucell/ -- never the h5ad files.

Three figures:
  1. per-cell AUCell distributions for the non-targeting cells, by condition. Says whether
     the signature separates at all, and whether Rest is as unusable here as it was for raw
     detection (TOX 5.9%, Rest barely detectable).
  2. per-gene detection proportion next to the core4/core6/full8 AUCell means, so a
     collection can be compared against its own members.
  3. donor-vs-donor scatter of the per-perturbation effect.

Figure 3 is the one that decides whether AUCell was worth it. The binary k>=4 fraction did
not reproduce across donors (Spearman +0.019 Stim48hr, +0.023 Stim8hr), which is what a
measurement of noise looks like. If AUCell is recovering real signal its across-donor
correlation has to beat that; if it comes back at ~0.02 as well, the limit is the 145-cell
median per perturbation, not the scoring, and no amount of better scoring will fix it.

Effect is per donor x condition: (pert mean) - (NTC mean of that same file), so donor and
depth differences cannot leak into the comparison.
"""
import argparse, glob, itertools, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = "/athena/cayuga_0014/scratch/nic4030"
SIGS = ["core4", "core6", "full8", "activation"]
COND = ["Rest", "Stim8hr", "Stim48hr"]


def load_summary(d):
    fs = sorted(glob.glob(os.path.join(d, "aucell_D*_*.csv")))
    fs = [f for f in fs if "_cells_" not in f]
    if not fs:
        raise SystemExit(f"no per-perturbation CSVs in {d}")
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    for s in SIGS:
        if f"{s}_mean" in df and f"ntc_{s}_mean" in df:
            df[f"{s}_eff"] = df[f"{s}_mean"] - df[f"ntc_{s}_mean"]
    return df


def add_activity(df, de_h5ad, drop=("ZZEF1",)):
    """Attach n_total_de_genes per perturbation, and drop the guide-assignment fill values.

    The across-donor correlation over ALL perturbations is ~+0.02 for every signature,
    including the activation positive control, which is real beyond doubt (a 25x condition
    effect). That near-zero is dilution, not noise: most perturbations are transcriptionally
    inert -- 60% change <=5 genes -- so thousands of null rows swamp the correlation. Gating
    on activity measured independently of AUCell recovers the signal monotonically
    (core6 Stim48hr +0.023 ungated -> +0.161 at n_DE>=100 -> +0.200 at n_DE>=250).

    ZZEF1 is dropped because it carries up to 1,318,928 cells in a single file and appears
    in all 12: it is an unassigned-guide fill value, not a perturbation. Several other
    high-count entries (WDFY1, B4GALT5, SMR3B, VIM) appear in exactly one donor, which a
    real library perturbation never does.
    """
    import h5py
    with h5py.File(de_h5ad, "r") as f:
        def col(n):
            g = f[f"obs/{n}"]
            if isinstance(g, h5py.Group):
                c = np.array([x.decode() if isinstance(x, bytes) else str(x)
                              for x in g["categories"][:]])
                return c[g["codes"][:]]
            return g[:]
        act = (pd.DataFrame(dict(pert=col("target_contrast_gene_name"),
                                 n_de=col("n_total_de_genes")))
                 .groupby("pert").n_de.max())
    df = df[~df.pert.isin(drop)].copy()
    df["n_de"] = df.pert.map(act)
    return df

def fig_distributions(d, out, conds=("Stim8hr", "Stim48hr"), nmax=120_000):
    """What an AUCell score actually looks like in control cells.

    The previous version of this figure was a log-density histogram, which was unreadable:
    the distribution is zero-inflated, so the single bar at 0 held almost all the mass and
    crushed everything else into a thin tail. The thing worth seeing is exactly that
    zero-inflation, so it gets its own panel and is plotted as a percentage.

    Left: the share of control cells scoring EXACTLY zero -- cells where not one signature
    gene ranked inside the top 5% of that cell's detected genes. Right: among the cells
    that do score, where the score sits. Read them together; the left panel sets how much
    of the data the right panel is describing.

    Rest is excluded by default: >90% of its control cells are zero on core6, so it has
    nothing to show in either panel.
    """
    fs = sorted(glob.glob(os.path.join(d, "aucell_cells_D*_*.csv.gz")))
    fs = [f for f in fs if any(f.endswith(f"_{c}.csv.gz") for c in conds)]
    if not fs:
        print("  (no per-cell files; skipping figure 1)")
        return
    parts = []
    for f in fs:
        cond = next(c for c in conds if f.endswith(f"_{c}.csv.gz"))
        df = pd.read_csv(f, usecols=lambda c: c in list(SIGS) + ["gtype"])
        df = df[df.gtype == "non-targeting"]
        if len(df) > nmax:
            df = df.sample(nmax, random_state=0)
        df["condition"] = cond
        parts.append(df)
    allc = pd.concat(parts, ignore_index=True)

    BLUE, ORANGE = "#2a78d6", "#eb6834"
    GRAY, INK, MUTED = "#c9c8c3", "#0b0b0b", "#52514e"
    colr = {conds[0]: BLUE, conds[1]: ORANGE}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(len(SIGS)); w = 0.38

    for i, cond in enumerate(conds):
        sub = allc[allc.condition == cond]
        pct = [(sub[s] == 0).mean() * 100 for s in SIGS]
        b = axes[0].bar(x + (i - .5) * w, pct, w * .92, color=colr[cond], label=cond,
                        zorder=3)
        axes[0].bar_label(b, fmt="%.0f%%", fontsize=8, color=MUTED, padding=2)
    axes[0].set_xticks(x); axes[0].set_xticklabels(list(SIGS), fontsize=9)
    axes[0].set_ylabel("% of control cells scoring exactly 0", color=MUTED)
    axes[0].set_title("how many cells score nothing at all", fontsize=10, color=INK)
    axes[0].set_ylim(0, 105)
    axes[0].legend(frameon=False, fontsize=8)

    data, pos, cols = [], [], []
    for j, s in enumerate(SIGS):
        for i, cond in enumerate(conds):
            v = allc.loc[(allc.condition == cond) & (allc[s] > 0), s].to_numpy()
            data.append(v if len(v) else np.array([0.0]))
            pos.append(j + (i - .5) * w); cols.append(colr[cond])
    bp = axes[1].boxplot(data, positions=pos, widths=w * .82, patch_artist=True,
                         showfliers=False, medianprops=dict(color="white", lw=1.4),
                         whiskerprops=dict(color=MUTED, lw=1),
                         capprops=dict(color=MUTED, lw=1))
    for patch, cc in zip(bp["boxes"], cols):
        patch.set_facecolor(cc); patch.set_edgecolor("white"); patch.set_linewidth(1.2)
    axes[1].set_xticks(x); axes[1].set_xticklabels(list(SIGS), fontsize=9)
    axes[1].set_ylabel("AUCell score, cells scoring > 0", color=MUTED)
    axes[1].set_title("where the scoring cells land", fontsize=10, color=INK)

    for ax in axes:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", lw=.4, c=GRAY, alpha=.6); ax.set_axisbelow(True)
    fig.suptitle(f"AUCell in non-targeting cells  ({len(allc):,} cells, "
                 f"{', '.join(conds)})", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  figure 1 -> {out}")

def fig_genes_vs_collections(df, filt_csv, out):
    """Per-gene detection rate beside the collection AUCell means, same panel.

    A collection score can only be read against its own members: core6 looks low in
    absolute terms, but six genes whose detection rates run from 75% (HAVCR2) down to 2%
    (TOX) cannot produce a high mean rank, so a small number is the expected value, not a
    failure. The detection rates come from the k-filter scan, which already measured them
    over all 33.6M cells.
    """
    if not os.path.exists(filt_csv):
        print(f"  (no {filt_csv}; skipping figure 2)")
        return
    fd = pd.read_csv(filt_csv)
    gcols = [c for c in fd.columns if c.startswith("pct_") and c not in
             ("pct_keep", "pct_all6")]
    genes = [c[4:] for c in gcols]
    ntc = (df.groupby("condition")[[f"ntc_{s}_mean" for s in SIGS if f"ntc_{s}_mean" in df]]
             .mean())
    conds = [c for c in COND if c in set(fd.condition)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[1.5, 1])
    w = 0.8 / max(1, len(conds))
    x = np.arange(len(genes))
    for i, cond in enumerate(conds):
        v = fd[fd.condition == cond][gcols].mean().to_numpy()
        axes[0].bar(x + i * w, v, w, label=cond)
    axes[0].set_xticks(x + w * (len(conds) - 1) / 2)
    axes[0].set_xticklabels(genes, rotation=45, ha="right", fontsize=8)
    axes[0].set_ylabel("% of cells detecting the gene")
    axes[0].set_title("per-gene detection (all cells)", fontsize=9)
    axes[0].legend(fontsize=7)

    names = [c for c in ntc.columns]
    x2 = np.arange(len(names))
    for i, cond in enumerate(conds):
        if cond not in ntc.index:
            continue
        axes[1].bar(x2 + i * w, ntc.loc[cond].to_numpy(), w, label=cond)
    axes[1].set_xticks(x2 + w * (len(conds) - 1) / 2)
    axes[1].set_xticklabels([n.replace("ntc_", "").replace("_mean", "") for n in names],
                            rotation=45, ha="right", fontsize=8)
    axes[1].set_ylabel("AUCell mean, control cells")
    axes[1].set_title("collection AUCell (non-targeting)", fontsize=9)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  figure 2 -> {out}")

def fig_reproducibility(df, out, min_cells, sig="core6", gate=None):
    col = f"{sig}_eff"
    if col not in df:
        raise SystemExit(f"{col} missing")
    sub = df[df.n_cells >= min_cells]
    rows = []
    fig, axes = plt.subplots(1, len(COND), figsize=(4.2 * len(COND), 4.2))
    for ax, cond in zip(np.atleast_1d(axes), COND):
        c = sub[sub.condition == cond]
        w = c.pivot_table(index="pert", columns="donor", values=col)
        pairs = [p for p in itertools.combinations(sorted(w.columns), 2)]
        rhos = []
        for a, b in pairs:
            m = w[[a, b]].dropna()
            if len(m) < 20:
                continue
            r, p = spearmanr(m[a], m[b])
            rhos.append(r)
            rows.append(dict(condition=cond, donor_a=a, donor_b=b, n_pert=len(m),
                             spearman=r, p=p))
            ax.scatter(m[a], m[b], s=4, alpha=.35, lw=0)
        ax.axhline(0, lw=.5, c="k"); ax.axvline(0, lw=.5, c="k")
        lab = f"median rho {np.median(rhos):+.3f}" if rhos else "too few overlaps"
        ax.set_title(f"{cond}\n{lab}  ({len(pairs)} donor pairs)", fontsize=9)
        ax.set_xlabel("donor A effect"); ax.set_ylabel("donor B effect")
    g = f", n_DE>={gate}" if gate else ", NO activity gate (diluted)"
    fig.suptitle(f"{sig} AUCell effect vs NTC: does it reproduce across donors? "
                 f"(min {min_cells} cells/pert{g})", fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  figure 3 -> {out}")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=f"{ROOT}/results/aucell")
    ap.add_argument("--outdir", default=f"{ROOT}/results/aucell/figures")
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--sig", default="core6")
    ap.add_argument("--min-de", type=int, default=100,
                    help="n_total_de_genes gate; 0 for the diluted all-perturbation view")
    ap.add_argument("--de-stats",
                    default=f"{ROOT}/data/marson2025_data/GWCD4i.DE_stats.h5ad")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    df = load_summary(a.dir)
    print(f"{len(df):,} perturbation x donor x condition rows, "
          f"{df.pert.nunique():,} perturbations")
    print("\nNTC means by condition:")
    ntc = df.groupby("condition")[[f"ntc_{s}_mean" for s in SIGS if f"ntc_{s}_mean" in df]]
    print(ntc.mean().round(4).to_string())

    df = add_activity(df, a.de_stats)
    if a.min_de:
        n0 = len(df)
        df = df[df.n_de >= a.min_de]
        print(f"\nactivity gate n_DE>={a.min_de}: {n0:,} -> {len(df):,} rows, "
              f"{df.pert.nunique():,} perturbations")

    fig_distributions(a.dir, os.path.join(a.outdir, "fig1_distributions.png"))
    fig_genes_vs_collections(df, f"{ROOT}/results/exh_filter_summary_k4.csv",
                             os.path.join(a.outdir, "fig2_genes_vs_collections.png"))
    rep = fig_reproducibility(df, os.path.join(a.outdir, "fig3_reproducibility.png"),
                              a.min_cells, a.sig, a.min_de)
    if len(rep):
        p = os.path.join(a.outdir, "donor_reproducibility.csv")
        rep.to_csv(p, index=False)
        print(f"\nacross-donor Spearman by condition ({a.sig}):")
        print(rep.groupby("condition").spearman.agg(["median", "min", "max", "size"])
                 .round(3).to_string())
        print(f"\n  ungated, every signature sits at ~+0.02 (the binary k>=4 fraction gave")
        print(f"  +0.019 Stim48hr, +0.023 Stim8hr); that is dilution by inert perturbations,")
        print(f"  so --min-de 0 reproduces the old null and the default gate does not.")
        print(f"  -> {p}")


if __name__ == "__main__":
    main()
