#!/usr/bin/env python
"""Figures and tables for the condition-split analysis (Stim8hr vs Stim48hr).

Everything here uses a PER-CONDITION activity gate. Taking n_DE as the max across
conditions leaks: IFNGR1 is n_DE 110 at 8h and 3 at 48h, so a max-gate carried it into the
48h ranking while inert, where it placed 2nd on noise and a pooled average then reported
it as the top hit of the screen. 800 perturbations disagree between the two conditions on
this gate, so it is not a corner case.

The two conditions are also not pooled, because they do not measure the same thing: the
same panel correlates only +0.37 (clean3) to +0.59 (exh8e) between them.

No cytotoxicity panel: that is a CD8 effector program, and CD4's function is help.
"""
import os
import argparse, glob, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr, mannwhitneyu

ROOT = os.environ.get("PROJECT_ROOT", ".")
# The usable panels, as established by the floor diagnostic. clean3/clean5/balanca3 are
# excluded from every FIGURE -- 8-20% of their perturbations sit pinned at the floor, so
# their rankings are sampling artefacts -- but kept in the floor TABLE (T5) as the
# reference for what a broken panel looks like.
SIGS = ["cd4_exh_pub39", "core6", "c6_noCTLA4", "c6_noHAVCR2", "cd4_lit6", "mid6",
        "checkpoint5", "exh8e"]
BROKEN_REF = ["clean3", "clean5", "balanca3"]
CONDS = ["Stim8hr", "Stim48hr"]
GROUPS = {"SAGA": ["TADA2B", "SGF29", "SUPT20H", "SUPT7L", "TADA1", "TAF6L"],
          "UFMylation": ["UFM1", "UFC1", "UFL1", "UBA5", "DDRGK1", "CDK5RAP3"],
          # Added after the raw per-condition figures showed SIX Mediator subunits in the
          # 48hr top 30 (CCNC 9, MED13 14, MED15 17, MED12 22, MED24 23, MED19 28),
          # including BOTH top hits of the Freitas et al. Science 2022 CAR-T exhaustion
          # screen (MED12 and CCNC). Pooling the two conditions had hidden this.
          "Mediator": ["MED1", "MED4", "MED6", "MED7", "MED11", "MED12", "MED13",
                       "MED14", "MED15", "MED16", "MED17", "MED19", "MED20", "MED21",
                       "MED22", "MED23", "MED24", "MED26", "MED27", "MED28", "MED29",
                       "MED30", "MED31", "CCNC", "CDK8", "CDK19"]}
IFN = ["IFNGR1", "IFNGR2", "STAT1", "JAK2", "IRF1", "PTPN2"]
# dataviz reference palette
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRAY = "#0b0b0b", "#52514e", "#c9c8c3"
DIV = LinearSegmentedColormap.from_list(
    "bwr_neutral", ["#2a78d6", "#8fb6e8", "#f0efec", "#eb9b9b", "#d03b3b"])


def build(d, de_h5ad, min_de, min_cells, min_meas):
    import h5py, aucell_rank_perturbations as R
    with h5py.File(de_h5ad, "r") as f:
        def ocol(n):
            g = f[f"obs/{n}"]
            if isinstance(g, h5py.Group):
                c = np.array([x.decode() if isinstance(x, bytes) else str(x)
                              for x in g["categories"][:]])
                return c[g["codes"][:]]
            return g[:]
        pc = pd.DataFrame(dict(pert=ocol("target_contrast_gene_name"),
                               cond=ocol("culture_condition"),
                               n_de=ocol("n_total_de_genes"))
                          ).pivot_table(index="pert", columns="cond", values="n_de",
                                        aggfunc="max")
    # `d` may be one directory or several. Scoring runs are split by panel -- each run
    # scores only what is new (--only) because every extra signature costs a full pass
    # over the block's gene indices -- so the panels for one analysis can live in
    # different directories. They are JOINED on (pert, donor, condition), which is valid
    # because every run uses the same files, the same cell pool, the same --min-cells and
    # the same per-file NTC definition.
    dirs = [d] if isinstance(d, str) else list(d)
    frames = []
    for dd in dirs:
        fs = [x for x in sorted(glob.glob(os.path.join(dd, "aucell_D*_*.csv")))
              if "_cells_" not in x]
        if not fs:
            print(f"  WARNING: no CSVs in {dd}")
            continue
        frames.append(pd.concat([pd.read_csv(x) for x in fs], ignore_index=True))
    if not frames:
        raise SystemExit(f"no scored CSVs found in {dirs}")
    KEY = ["pert", "donor", "condition"]
    raw = frames[0]
    for extra in frames[1:]:
        new = [c for c in extra.columns if c not in raw.columns or c in KEY]
        raw = raw.merge(extra[new], on=KEY, how="outer", suffixes=("", "_dup"))
    print(f"  merged {len(dirs)} director{'y' if len(dirs)==1 else 'ies'}: "
          f"{len(raw):,} rows, "
          f"{len([c for c in raw.columns if c.endswith('_mean') and not c.startswith('ntc_')])} panels")
    out = {}
    for cond in CONDS:
        ok = set(pc.index[pc[cond] >= min_de])
        base = raw[(raw.condition == cond) & raw.pert.isin(ok)
                   & (raw.n_cells >= min_cells) & ~raw.pert.isin(["ZZEF1", "NTC"])]
        for s in SIGS:
            x = base.copy()
            x["eff"] = x[f"{s}_mean"] - x[f"ntc_{s}_mean"]
            x["n_de"] = 0
            t = R.rank(x, raw=True)
            out[(cond, s)] = t[t.n_meas >= min_meas].set_index("pert").score
    return out


def scale_diagnostic(d, de_h5ad, min_de, min_cells):
    """Is the robust z denominator degenerate for this panel?

    rank() divides by the MAD of the effect across perturbations within each
    donor x condition. For a panel that almost nothing scores on, nearly every
    perturbation has the same near-zero effect, the MAD collapses toward 0, and the few
    that differ get divided into four-figure z-scores. clean3 and clean5 do exactly this:
    NTC mean 0.0020 and 0.0013, MAD EXACTLY 0 in D1/Stim8hr, max |z| 1590 and 1040 against
    22.7 for core6. Their top hits (XRN1, VPS35, KRT72, TBX22, HOXB2) are
    divide-by-near-zero artefacts, not biology -- keratin and HOX genes in T cells is the
    tell. Any panel flagged here must not be ranked with this scoring.
    """
    dirs = [d] if isinstance(d, str) else list(d)
    frames = []
    for dd in dirs:
        fs = [x for x in sorted(glob.glob(os.path.join(dd, "aucell_D*_*.csv")))
              if "_cells_" not in x]
        if fs:
            frames.append(pd.concat([pd.read_csv(x) for x in fs], ignore_index=True))
    KEY = ["pert", "donor", "condition"]
    raw = frames[0]
    for extra in frames[1:]:
        new = [c for c in extra.columns if c not in raw.columns or c in KEY]
        raw = raw.merge(extra[new], on=KEY, how="outer", suffixes=("", "_dup"))
    raw = raw[(raw.condition != "Rest") & ~raw.pert.isin(["ZZEF1", "NTC"])
              & (raw.n_cells >= min_cells)]
    rows = []
    for s_ in SIGS + BROKEN_REF:
        mads, zmax = [], []
        for (dn, cn), g in raw.groupby(["donor", "condition"]):
            v = (g[f"{s_}_mean"] - g[f"ntc_{s_}_mean"]).to_numpy()
            med = np.median(v)
            mad = np.median(np.abs(v - med)) * 1.4826
            mads.append(mad)
            if mad > 0:
                zmax.append(np.abs((v - med) / mad).max())
        rows.append(dict(panel=s_, ntc_mean=raw[f"ntc_{s_}_mean"].mean(),
                         min_mad=min(mads), n_zero_mad=sum(1 for m in mads if m == 0),
                         max_abs_z=max(zmax) if zmax else np.inf,
                         usable=(min(mads) > 0 and max(zmax) < 50)))
    return pd.DataFrame(rows)


def fig_condition_agreement(S, out, diag=None):
    fig, axes = plt.subplots(1, len(SIGS), figsize=(3.2 * len(SIGS), 3.9))
    for ax, s in zip(axes, SIGS):
        j = pd.concat([S[(CONDS[0], s)], S[(CONDS[1], s)]], axis=1, join="inner")
        j.columns = CONDS
        r = spearmanr(j[CONDS[0]], j[CONDS[1]])[0]
        ax.scatter(j[CONDS[0]], j[CONDS[1]], s=7, c=GRAY, lw=0, rasterized=True)
        for k, (gs, colr) in enumerate(zip(GROUPS.values(), (BLUE, ORANGE))):
            m = j[j.index.isin(gs)]
            if len(m):
                ax.scatter(m[CONDS[0]], m[CONDS[1]], s=40, c=colr, lw=1,
                           edgecolors="white", zorder=3,
                           label=list(GROUPS)[k] if s == SIGS[0] else None)
        ax.axhline(0, lw=.6, c=MUTED); ax.axvline(0, lw=.6, c=MUTED)
        bad = (diag is not None and
               not bool(diag.loc[diag.panel == s, "usable"].iloc[0]))
        ax.set_title(f"{s}{'  [sparse: do not z-score]' if bad else ''}\n"
                     f"rho = {r:+.3f}   (n={len(j):,})", fontsize=9.5,
                     color="#d03b3b" if bad else INK)
        ax.set_xlabel("Stim8hr mean effect (AUCell units)", fontsize=8, color=MUTED)
        if s == SIGS[0]:
            ax.set_ylabel("Stim48hr mean effect", fontsize=8, color=MUTED)
            ax.legend(frameon=False, fontsize=8, loc="lower right")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(lw=.4, c=GRAY, alpha=.5); ax.set_axisbelow(True)
    fig.suptitle("Raw mean effect (no z-scoring): same panel, 8hr vs 48hr",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  -> {out}")


def fig_panel_corr(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2 + 0.7 * len(SIGS), 5.4))
    for ax, cond in zip(axes, CONDS):
        M = pd.DataFrame(index=SIGS, columns=SIGS, dtype=float)
        for i in SIGS:
            for j2 in SIGS:
                j = pd.concat([S[(cond, i)], S[(cond, j2)]], axis=1, join="inner")
                M.loc[i, j2] = spearmanr(j.iloc[:, 0], j.iloc[:, 1])[0]
        im = ax.imshow(M.values.astype(float), cmap=DIV, vmin=-1, vmax=1)
        ax.set_xticks(range(len(SIGS))); ax.set_yticks(range(len(SIGS)))
        lbl = [t.replace("c6_", "").replace("cd4_exh_", "") for t in SIGS]
        ax.set_xticklabels(lbl, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(lbl, fontsize=8)
        for i in range(len(SIGS)):
            for j2 in range(len(SIGS)):
                v = float(M.values[i, j2])
                ax.text(j2, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > .6 else INK)
        ax.set_title(cond, fontsize=10, color=INK)
    fig.colorbar(im, ax=axes, fraction=.025, pad=.02).set_label(
        "Spearman between panels", fontsize=8, color=MUTED)
    fig.suptitle("Panels disagree within each condition too", fontsize=11, color=INK)
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  -> {out}")


def fig_enrichment(S, out):
    rows = []
    for k, gs in GROUPS.items():
        for cond in CONDS:
            for s in SIGS:
                x = S[(cond, s)]
                ins, o = x[x.index.isin(gs)], x[~x.index.isin(gs)]
                if len(ins) >= 3:
                    u, p = mannwhitneyu(ins, o, alternative="less")
                    rows.append(dict(group=k, cond=cond, sig=s, n=len(ins),
                                     median=ins.median(), p=p, nlp=-np.log10(p)))
    t = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(0.95 * len(SIGS) * len(GROUPS) + 3,
                                                      4.6), sharey=False)
    for ax, k in zip(np.atleast_1d(axes), GROUPS):
        s = t[t.group == k]
        x = np.arange(len(SIGS)); w = .38
        for i, (cond, colr) in enumerate(zip(CONDS, (BLUE, ORANGE))):
            v = [float(s[(s.cond == cond) & (s.sig == sg)].nlp.iloc[0])
                 if len(s[(s.cond == cond) & (s.sig == sg)]) else 0 for sg in SIGS]
            b = ax.bar(x + (i - .5) * w, v, w * .9, color=colr, label=cond, zorder=3)
            ax.bar_label(b, fmt="%.1f", fontsize=7.5, color=MUTED, padding=2)
        ax.axhline(-np.log10(.05), lw=1, ls="--", c=MUTED)
        ax.annotate("p = 0.05", (len(SIGS) - .5, -np.log10(.05)), fontsize=7.5,
                    color=MUTED, va="bottom", ha="right")
        ax.set_xticks(x)
        ax.set_xticklabels([t.replace("c6_", "").replace("cd4_exh_", "") for t in SIGS],
                           fontsize=8, rotation=30, ha="right")
        ax.set_ylabel("-log10 p  (Mann-Whitney vs rest)", fontsize=8.5, color=MUTED)
        ax.set_title(k, fontsize=10, color=INK)
        ax.legend(frameon=False, fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", lw=.4, c=GRAY, alpha=.5); ax.set_axisbelow(True)
    fig.suptitle("Does the group survive every panel and both timepoints?",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  -> {out}")
    return t


TCR_SET = ["CD3D", "CD3E", "CD3G", "CD247", "LCP2", "ZAP70", "LAT", "PLCG1",
           "VAV1", "LCK", "ITK", "FYN"]
MARK = {"SAGA": (GROUPS["SAGA"], BLUE),
        "UFMylation": (GROUPS["UFMylation"], ORANGE),
        "Mediator": (GROUPS["Mediator"], "#eda100"),
        "TCR signalosome": (TCR_SET, AQUA)}


def _fam(p):
    for k, (gs, _) in MARK.items():
        if p in gs:
            return k
    return None


def fig_waterfall(S, out):
    """Every perturbation ordered by RAW mean effect: all panels x both conditions.

    Raw AUCell units, no z-scoring. The earlier robust-z divided by a MAD that collapses
    on sparse panels (clean3 MAD exactly 0 in one file, max |z| 1590) and manufactured its
    own top hits. Donor scale heterogeneity is real (SD of effect varies 3.1x at 8hr) but
    correcting it moves the ranking only to rho +0.91-0.97 and changes no conclusion.
    """
    fig, axes = plt.subplots(len(CONDS), len(SIGS),
                             figsize=(3.4 * len(SIGS), 3.8 * len(CONDS)))
    for i, cond in enumerate(CONDS):
        for j, sig in enumerate(SIGS):
            ax = axes[i, j]
            r = S[(cond, sig)].sort_values().reset_index()
            r.columns = ["pert", "eff"]
            r["rank"] = np.arange(1, len(r) + 1)
            r["fam"] = r.pert.map(_fam)
            bg = r[r.fam.isna()]
            ax.scatter(bg["rank"], bg.eff, s=6, c=GRAY, lw=0, rasterized=True,
                       label="other" if (i == 0 and j == 0) else None)
            for k, (_, colr) in MARK.items():
                m = r[r.fam == k]
                if len(m):
                    ax.scatter(m["rank"], m.eff, s=30, c=colr, lw=.8,
                               edgecolors="white", zorder=3,
                               label=k if (i == 0 and j == 0) else None)
            ax.axhline(0, lw=.7, c=MUTED)
            ax.set_title(f"{cond}  |  {sig}   (n={len(r):,})", fontsize=9, color=INK)
            if i == len(CONDS) - 1:
                ax.set_xlabel("rank (most reducing first)", fontsize=8, color=MUTED)
            if j == 0:
                ax.set_ylabel("mean effect vs NTC\n(AUCell units)", fontsize=8, color=MUTED)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.grid(axis="y", lw=.4, c=GRAY, alpha=.5); ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle("Raw effect by panel and condition", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  -> {out}")


def fig_top_table(S, out, sig, top=100, per_col=25):
    """Top `top` perturbations for one panel, both conditions side by side.

    One block of columns per condition so the two timepoints can be compared directly --
    they are different experiments (same panel, rho +0.35 to +0.57 between them), so a
    single pooled list would hide which hits are acute and which take 48h to appear.
    """
    nblk = int(np.ceil(top / per_col))
    ncol = nblk * len(CONDS)
    fig, axes = plt.subplots(1, ncol, figsize=(4.4 * ncol, 0.29 * per_col + 2.2))
    axes = np.atleast_1d(axes)
    for ci, cond in enumerate(CONDS):
        r = S[(cond, sig)].sort_values().head(top).reset_index()
        r.columns = ["pert", "eff"]
        r["fam"] = r.pert.map(_fam)
        vmax = r.eff.abs().max() * 1.1
        for b in range(nblk):
            ax = axes[ci * nblk + b]
            blk = r.iloc[b * per_col:(b + 1) * per_col]
            y = np.arange(len(blk))
            cols = [MARK[f][1] if isinstance(f, str) else GRAY for f in blk.fam]
            ax.barh(y, blk.eff, color=cols, height=.64, zorder=3)
            for yy, (_, row) in zip(y, blk.iterrows()):
                rank = b * per_col + yy + 1
                ax.text(vmax * .03, yy, f"{rank}. {row.pert}", fontsize=7.8, color=INK,
                        va="center", ha="left", family="monospace")
                ax.text(row.eff, yy, f"{row.eff:+.4f} ", fontsize=6.8, color=MUTED,
                        va="center", ha="right")
            ax.set_ylim(len(blk) - .5, -1.0); ax.set_xlim(-vmax, vmax * .78)
            ax.axvline(0, lw=.8, c=MUTED, zorder=2)
            ax.set_yticks([]); ax.tick_params(axis="x", labelsize=7, colors=MUTED)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.grid(axis="x", lw=.4, c=GRAY, alpha=.5); ax.set_axisbelow(True)
            ax.set_xlabel(f"{sig} mean effect", fontsize=8, color=MUTED)
            ax.set_title(f"{cond}  ranks {b*per_col+1}-{min((b+1)*per_col, top)}",
                         fontsize=9, color=INK)
    handles = [plt.Line2D([], [], marker="s", ls="", ms=8, color=c, label=k)
               for k, (_, c) in MARK.items()]
    handles.append(plt.Line2D([], [], marker="s", ls="", ms=8, color=GRAY, label="other"))
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=5,
               loc="lower center", bbox_to_anchor=(.5, -0.002))
    fig.suptitle(f"Top {top} exhaustion-reducing perturbations - {sig} - raw effect",
                 fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, .03, 1, .95)); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", nargs="+",
                    default=[f"{ROOT}/results/aucell/scored_loo"],
                    help="one or more scored directories; panels are joined on "
                         "(pert, donor, condition)")
    ap.add_argument("--de-stats", default=f"{ROOT}/data/cd4_perturb_data/GWCD4i.DE_stats.h5ad")
    ap.add_argument("--outdir", default=f"{ROOT}/results/aucell/figures")
    ap.add_argument("--min-de", type=int, default=100)
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--min-meas", type=int, default=3)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--top2", type=int, default=100)
    ap.add_argument("--per-col", type=int, default=25)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(a.outdir, exist_ok=True)

    S = build(a.dir, a.de_stats, a.min_de, a.min_cells, a.min_meas)
    for cond in CONDS:
        print(f"{cond}: {len(S[(cond, 'core6')]):,} perturbations (per-condition gate)")

    pd.DataFrame(S).to_csv(os.path.join(a.outdir, "scores_by_condition.csv"))

    # T1 condition agreement
    t1 = pd.DataFrame([dict(panel=s, n=len(pd.concat([S[(CONDS[0], s)], S[(CONDS[1], s)]],
                                                     axis=1, join="inner")),
                            spearman_8_vs_48=spearmanr(
                                *[pd.concat([S[(CONDS[0], s)], S[(CONDS[1], s)]], axis=1,
                                            join="inner").iloc[:, i] for i in (0, 1)])[0])
                      for s in SIGS])
    t1.to_csv(os.path.join(a.outdir, "T1_condition_agreement.csv"), index=False)
    print("\nT1 condition agreement:"); print(t1.round(3).to_string(index=False))

    # T2 IFN ranks
    rows = []
    for cond in CONDS:
        for g in IFN:
            r = {"gene": g, "condition": cond}
            for s in SIGS:
                rk = S[(cond, s)].rank()
                r[s] = int(rk[g]) if g in rk.index else np.nan
            r["n_ranked"] = len(S[(cond, SIGS[0])])
            rows.append(r)
    t2 = pd.DataFrame(rows)
    t2.to_csv(os.path.join(a.outdir, "T2_ifn_ranks.csv"), index=False)
    print("\nT2 IFN pathway ranks (NaN = gated out as inert in that condition):")
    print(t2.to_string(index=False))

    # T3 top hits
    rows = []
    for cond in CONDS:
        for s in SIGS:
            for i, (g, v) in enumerate(S[(cond, s)].sort_values().head(a.top).items(), 1):
                rows.append(dict(condition=cond, panel=s, rank=i, pert=g, score=v))
    t3 = pd.DataFrame(rows)
    t3.to_csv(os.path.join(a.outdir, "T3_top_hits.csv"), index=False)
    print(f"\nT3 top {a.top} per condition per panel -> T3_top_hits.csv")
    for cond in CONDS:
        for s in SIGS:
            g = t3[(t3.condition == cond) & (t3.panel == s)].pert.tolist()[:10]
            print(f"  {cond:9} {s:8}: " + ", ".join(g))

    diag = scale_diagnostic(a.dir, a.de_stats, a.min_de, a.min_cells)
    diag.to_csv(os.path.join(a.outdir, "T5_scale_diagnostic.csv"), index=False)
    print("\nT5 scale diagnostic -- WHY these are ranked on raw effects, not z-scores.")
    print("usable=False: the MAD denominator collapses, so z-scoring this panel would")
    print("manufacture hits. Ranking here is on raw effect, so all four panels are fine.")
    print(diag.round(5).to_string(index=False))

    fig_condition_agreement(S, os.path.join(a.outdir, "F1_condition_agreement.png"), diag)
    fig_panel_corr(S, os.path.join(a.outdir, "F2_panel_correlation.png"))
    t4 = fig_enrichment(S, os.path.join(a.outdir, "F3_group_enrichment.png"))
    fig_waterfall(S, os.path.join(a.outdir, "F4_waterfall_all_panels.png"))
    for sig in SIGS:
        fig_top_table(S, os.path.join(a.outdir, f"F5_top{a.top2}_{sig}.png"),
                      sig, a.top2, a.per_col)
    t4.to_csv(os.path.join(a.outdir, "T4_group_enrichment.csv"), index=False)
    print("\nT4 group enrichment:")
    print(t4[["group", "cond", "sig", "n", "median", "p"]].round(4).to_string(index=False))
    print(f"\nall outputs -> {a.outdir}")


if __name__ == "__main__":
    main()
