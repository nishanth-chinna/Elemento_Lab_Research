#!/usr/bin/env python
"""Where do the signature genes sit in the genome-wide stimulation response?

The question a threshold has to answer is not "is this gene induced" -- stimulation
induces a fifth of the transcriptome (median log2FC +0.36, 21% of expressed genes above
+1.0) -- but "is it induced like an activation gene". That only means something against
the genome-wide distribution, so all 9,877 expressed genes are the backdrop and the
signature is drawn on top of it.

Induction is log2 of the control baseMean ratio, Stim over Rest, from the screen's own DE
statistics. The activation panel (IL2, IL2RA, TNFRSF4, LTA, MYC, CD69, CD38) is marked separately as
a SANITY CHECK, not as independent validation. Those seven genes were chosen by this
project (screen_exhaustion_response.py) as canonical early T-cell activation markers --
they are not a published set -- so the rule recovering them is reassuring rather than
evidence. The percentile criterion stands without them: "in the top 10% of the genome-wide
stimulation response" needs no reference panel.

The third panel plots the two timepoints against each other. A gene that is activation
driven at one timepoint and not the other cannot be handled by a single threshold, and
RGS1 is exactly that case (+1.49 at 8hr, +2.20 at 48hr).

THRESHOLD: the 90th percentile of the genome-wide distribution, computed per condition
(+1.54 at both). This is a percentile of the empirical distribution of all expressed genes,
not a confidence interval -- there is no sampling uncertainty being estimated, those 9,877
genes are the population.

The 90th is chosen over the 95th on three measurements, not by preference:
  * it recovers ALL SEVEN activation-panel genes; the 95th misses CD38 (+1.98 vs a +2.07
    cut) and the 99th misses four of seven, which rules the strict end out entirely
  * it costs one gene. Going 95th -> 90th flags only RBPJ, which sat on the line at
    +2.07/+2.00. The signature has a hole between +1.5 and +2.0, so the two cuts are
    nearly equivalent in effect
  * it almost removes the per-condition inconsistency. At the 95th, four genes were
    flagged in one condition only (ITPR1 and RNF19A via 8hr, DTHD1 and RGS1 via 48hr);
    at the 90th only RGS1 is, and both cuts land on the same value

The cut is applied ONE-SIDED. The confound being controlled is directional: a gene
suppressed by stimulation cannot inflate a score through activation. The 5th percentile is
drawn for reference and ALOX5AP and TNFSF8 fall below it, but that is not grounds for
removing them from an exhaustion panel.
"""
import argparse
import numpy as np, pandas as pd, h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/athena/cayuga_0014/scratch/nic4030"
PUB39 = ["CXCL13","PDCD1","ALOX5AP","FKBP5","RBPJ","NR3C1","ID2","ITM2A","CCL4","LRMP",
         "RNF19A","MTHFD2","IFNG","YWHAQ","BHLHE40-AS1","SMCO4","RGS2","RGS1","IL6ST","TOX",
         "BTLA","CD200","ZBED2","TNFSF8","CTLA4","LINC00892","SNX9","COTL1","ITPR1","DUSP4",
         "MYO7A","NAP1L4","IL21","LIMS1","CREG1","SRGN","DTHD1","PTPN13","TMEM243"]
# The six genes that appear in the CURATED panels (core4/core6/full8, exh7/exh8/exh8e,
# clean3/clean5, balanca3, cd4_lit6/cd4_wide9/mid6, checkpoint5 and the core6 drop-one
# series) but not in the published 39. The filter is a property of a gene in this assay,
# so it applies to any candidate we might actually score.
#
# Deliberately EXCLUDES luad20/luad40/luad20_det. Those were auto-derived by ranking
# LUAD Exh+Pre-exh against the rest of the CD4 compartment, which is dominated by 10,249
# Tregs -- the ranking put TIGIT 2nd and CTLA4 8th even though both are MORE Treg than
# exhausted in that data -- so they were superseded and should not seed a gene list. They
# contributed 21 genes (AHI1, CCDC6, CPM, ICA1, ISCU, METTL8, SLA, TSHZ2, SIRPG, PHACTR2,
# TBC1D4, POU3F1, LINC01281 and others) that have no place here.
OTHER = ["CXCR6", "ENTPD1", "HAVCR2", "LAG3", "LAYN", "TIGIT"]
SIG = PUB39 + OTHER
# data-derived activation control (see aucell_exhaustion.py activation_v2). Shown for
# orientation only -- it is drawn from the top of this same induction distribution, so it
# CANNOT validate the cut. The old hand-picked set is kept for comparison.
ACT = ["IL13","G0S2","DUSP6","CSF2","BCL2A1","TNFRSF9","NAMPT","ZBTB32","POU2AF1",
       "PHLDA1","MYOF","VDR","IL3","SLC7A5","SPRY1"]
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRAY = "#0b0b0b", "#52514e", "#c9c8c3"


def load(de_h5ad):
    with h5py.File(de_h5ad, "r") as f:
        def oc(n):
            g = f[f"obs/{n}"]
            if isinstance(g, h5py.Group):
                c = np.array([x.decode() if isinstance(x, bytes) else str(x)
                              for x in g["categories"][:]])
                return c[g["codes"][:]]
            return g[:]
        var = np.array([x.decode() if isinstance(x, bytes) else str(x)
                        for x in f["var/gene_name"][:]])
        cond = oc("culture_condition")
        B = {}
        for c in ("Rest", "Stim8hr", "Stim48hr"):
            B[c] = np.median(f["layers/baseMean"][np.where(cond == c)[0], :], axis=0)
    g = pd.DataFrame(B, index=var)
    g = g[(g.Rest > 1) | (g.Stim8hr > 1) | (g.Stim48hr > 1)]
    g["l8"] = np.log2((g.Stim8hr + .1) / (g.Rest + .1))
    g["l48"] = np.log2((g.Stim48hr + .1) / (g.Rest + .1))
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--de-stats", default=f"{ROOT}/data/marson2025_data/GWCD4i.DE_stats.h5ad")
    ap.add_argument("--out", default=f"{ROOT}/results/aucell/figures/F6_activation_induction.png")
    ap.add_argument("--pct", type=float, default=90.0,
                    help="upper percentile of the genome-wide distribution used as the "
                         "cut, computed separately for each condition")
    a = ap.parse_args()

    g = load(a.de_stats)
    sig = g[g.index.isin(SIG)]
    act = g[g.index.isin(ACT)]
    inpub = set(PUB39)
    # per-condition cuts from the genome-wide null
    CUT = {"l8": np.percentile(g.l8, a.pct), "l48": np.percentile(g.l48, a.pct)}
    LOW = {"l8": np.percentile(g.l8, 100 - a.pct), "l48": np.percentile(g.l48, 100 - a.pct)}
    flagged = set(sig.index[(sig.l8 >= CUT["l8"]) | (sig.l48 >= CUT["l48"])])
    n_act_caught = int(((act.l8 >= CUT["l8"]) | (act.l48 >= CUT["l48"])).sum())
    print(f"cuts: 8hr {CUT['l8']:+.2f}, 48hr {CUT['l48']:+.2f}; "
          f"{len(flagged)}/{len(sig)} signature genes flagged; "
          f"{n_act_caught}/{len(act)} activation-panel genes caught")
    print(f"{len(g):,} expressed genes; {len(sig)}/{len(SIG)} signature genes measurable")

    # the two condition-specific panels: a gene is kept for a condition if it is below
    # that condition's own cut. They differ by RGS1 alone (+1.49 at 8hr, +2.20 at 48hr).
    keep8 = sorted(sig.index[sig.l8 < CUT["l8"]])
    keep48 = sorted(sig.index[sig.l48 < CUT["l48"]])
    print(f"  Stim8hr panel  ({len(keep8)}): {', '.join(keep8)}")
    print(f"  Stim48hr panel ({len(keep48)}): {', '.join(keep48)}")

    fig = plt.figure(figsize=(17.5, 22.0))
    gs = fig.add_gridspec(4, 2, height_ratios=[.72, 2.3, .95, .5], hspace=.20, wspace=.26)

    for j, (col, nm) in enumerate((("l8", "Stim8hr vs Rest"), ("l48", "Stim48hr vs Rest"))):
        ax = fig.add_subplot(gs[0, j])
        ax.hist(g[col], bins=120, color=GRAY, log=True, label=f"all expressed genes (n={len(g):,})")
        ax.axvspan(LOW[col], CUT[col], color=BLUE, alpha=.05, zorder=0)
        ax.axvline(CUT[col], lw=1.4, ls="--", c="#d03b3b")
        ax.axvline(LOW[col], lw=1.0, ls=":", c=MUTED)
        ax.annotate(f"{a.pct:.0f}th pct = {CUT[col]:+.2f}\nFLAG ABOVE",
                    (CUT[col], ax.get_ylim()[1]), fontsize=8, color="#d03b3b",
                    ha="left", va="top", xytext=(4, -2), textcoords="offset points")
        ax.annotate(f"{100-a.pct:.0f}th pct\n{LOW[col]:+.2f}", (LOW[col], ax.get_ylim()[1]),
                    fontsize=7.5, color=MUTED, ha="right", va="top",
                    xytext=(-3, -2), textcoords="offset points")
        y0 = 0.45
        # A gene is flagged if it exceeds the cut in EITHER condition, so a gene flagged
        # only by the other timepoint sits inside this panel's interval. Drawn hollow so
        # an orange mark inside the band is legible rather than looking like an error.
        here = sig[col] >= CUT[col]
        hot = sig[sig.index.isin(flagged) & here]
        elsewhere = sig[sig.index.isin(flagged) & ~here]
        cool = sig[~sig.index.isin(flagged)]
        warm = sig.iloc[:0]
        if len(elsewhere):
            ax.plot(elsewhere[col], np.full(len(elsewhere), y0), "|", ms=13, mew=1.8,
                    color=YELLOW,
                    label=f"flagged by the OTHER timepoint ({', '.join(elsewhere.index)})"
                    if j == 0 or True else None)
        for d, c, lab in ((cool, BLUE, f"signature KEPT (n={len(cool)})"),
                          (warm, YELLOW, None),
                          (hot, ORANGE, f"flagged HERE (n={len(hot)})")):
            if len(d):
                ax.plot(d[col], np.full(len(d), y0), "|", ms=13, mew=1.8, color=c,
                        label=lab if (j == 0 and lab) else None)
        n_here = int((act[col] >= CUT[col]).sum())
        ax.plot(act[col], np.full(len(act), y0 * 2.2), "|", ms=13, mew=1.8, color=AQUA,
                label=(f"activation_v2 control (data-derived): {n_here}/{len(act)} above "
                       f"the cut BY CONSTRUCTION") if j == 0 else None)
        ax.set_title(nm, fontsize=11, color=INK)
        ax.set_xlabel("log2 fold-change, control baseMean", fontsize=9, color=MUTED)
        ax.set_ylabel("genes (log scale)", fontsize=9, color=MUTED)
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # ranked bars, ONE PER CONDITION. Colour is per panel: a gene kept at this timepoint
    # but flagged at the other is YELLOW, matching the histogram above, rather than orange
    # -- orange would say "flagged here", which for RGS1 at 8hr (+1.49, under the cut) is
    # wrong.
    for jj, (col, nm) in enumerate((("l8", "Stim8hr"), ("l48", "Stim48hr"))):
        ax = fig.add_subplot(gs[1, jj])
        srt = sig.sort_values(col)
        here = srt[col] >= CUT[col]
        other = srt.index.isin(flagged) & ~here
        cols, edges = [], []
        for nme, h, o in zip(srt.index, here, other):
            cols.append(ORANGE if h else (YELLOW if o else BLUE))
            edges.append("#444444" if nme not in inpub else "none")
        ax.barh(np.arange(len(srt)), srt[col], color=cols, height=.72, zorder=3,
                edgecolor=edges, linewidth=.9)
        ax.set_yticks(np.arange(len(srt)))
        ax.set_yticklabels([f"{n}*" if n not in inpub else n for n in srt.index],
                           fontsize=7.2)
        ax.axvline(CUT[col], lw=1.4, ls="--", c="#d03b3b")
        ax.axvline(LOW[col], lw=1.0, ls=":", c=MUTED)
        ax.axvline(0, lw=.8, c=MUTED)
        ax.annotate(f"{a.pct:.0f}th pct\n{CUT[col]:+.2f}", (CUT[col], 1.0),
                    fontsize=8, color="#d03b3b", ha="left", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d03b3b", lw=.9))
        ax.set_xlabel(f"log2 fold-change, {nm} vs Rest", fontsize=9, color=MUTED)
        n_fl = int(here.sum())
        ax.set_title(f"{nm}: {n_fl} flagged, {len(srt)-n_fl} kept"
                     f"   (* = not in the published 39)", fontsize=10, color=INK)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="x", lw=.4, c=GRAY, alpha=.6); ax.set_axisbelow(True)

    # 8hr vs 48hr
    ax = fig.add_subplot(gs[2, 0])
    ax.scatter(g.l8, g.l48, s=4, c=GRAY, lw=0, rasterized=True, label="all genes")
    cols = [ORANGE if n in flagged else BLUE for n in sig.index]
    ax.scatter(sig.l8, sig.l48, s=46, c=cols, lw=1, edgecolors="white", zorder=3)
    ax.scatter(act.l8, act.l48, s=46, c=AQUA, lw=1, edgecolors="white", zorder=3,
               marker="s", label="activation_v2 control")
    for nme in act.index:
        ax.annotate(nme, (act.l8[nme], act.l48[nme]), fontsize=6.5, color=AQUA,
                    xytext=(4, -6), textcoords="offset points")
    ax.axvline(CUT["l8"], lw=1.3, ls="--", c="#d03b3b")
    ax.axhline(CUT["l48"], lw=1.3, ls="--", c="#d03b3b")
    lim = [min(g.l8.min(), g.l48.min()), max(g.l8.max(), g.l48.max())]
    ax.plot(lim, lim, lw=.8, ls=":", c=MUTED)
    for gname in list(sig.sort_values("l8", ascending=False).head(10).index) + ["RGS1", "TNFSF8"]:
        if gname in sig.index:
            ax.annotate(gname, (sig.l8[gname], sig.l48[gname]), fontsize=7.5, color=INK,
                        xytext=(5, 3), textcoords="offset points")
    ax.set_xlabel("log2FC  Stim8hr vs Rest", fontsize=9, color=MUTED)
    ax.set_ylabel("log2FC  Stim48hr vs Rest", fontsize=9, color=MUTED)
    ax.set_title("consistency between timepoints (RGS1 crosses the threshold)",
                 fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(lw=.4, c=GRAY, alpha=.5); ax.set_axisbelow(True)

    # explicit panel listings
    def wrap(names, per=6):
        return "\n".join("  " + ", ".join(names[i:i + per]) for i in range(0, len(names), per))
    axl = fig.add_subplot(gs[3, :]); axl.axis("off")
    only8 = sorted(set(keep8) - set(keep48)); only48 = sorted(set(keep48) - set(keep8))
    axl.text(0.005, 1.00, f"STIM8hr PANEL  ({len(keep8)} genes, kept below {CUT['l8']:+.2f})",
             fontsize=11, color=BLUE, weight="bold", va="top", family="monospace")
    axl.text(0.005, 0.80, wrap(keep8, 11), fontsize=9, color=INK, va="top",
             family="monospace")
    axl.text(0.50, 1.00, f"STIM48hr PANEL  ({len(keep48)} genes, kept below {CUT['l48']:+.2f})",
             fontsize=11, color=ORANGE, weight="bold", va="top", family="monospace")
    axl.text(0.50, 0.80, wrap(keep48, 11), fontsize=9, color=INK, va="top",
             family="monospace")
    axl.text(0.005, 0.26, f"8hr-only : {', '.join(only8) or 'none'}",
             fontsize=9, color=BLUE, va="top", family="monospace")
    axl.text(0.005, 0.17, f"48hr-only: {', '.join(only48) or 'none'}",
             fontsize=9, color=ORANGE, va="top", family="monospace")
    axl.text(0.005, 0.08, f"shared by both: {len(set(keep8) & set(keep48))}",
             fontsize=9, color=MUTED, va="top", family="monospace")
    axl.text(0.50, 0.26,
             "activation_v2 is DERIVED FROM THIS DATA: induced >=2.0 log2 at BOTH\n"
             "timepoints, stim baseMean >=50, rest baseMean >=5, in no other panel.\n"
             "It therefore sits right of the +1.54 cut BY CONSTRUCTION -- that confirms\n"
             "the code, it does NOT validate the threshold. See\n"
             "derive_activation_control.py for the full pipeline and its limitations.\n"
             "* marks genes from the other exhaustion panels, not the published 39.",
             fontsize=8.5, color=MUTED, va="top", style="italic")

    fig.suptitle(f"How stimulation-driven is each signature gene?   cut = {a.pct:.0f}th "
                 f"percentile of all expressed genes, per condition   "
                 f"(activation_v2 control is above the cut by construction -- not a validation)",
                 fontsize=12, color=INK)
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
