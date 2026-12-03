#!/usr/bin/env python
"""
PCA map of the domain gap: Marson control cells before and after transport, against LUAD.

Both panels share one PCA basis, fitted on the LUAD target so the axes mean the same thing
left and right and the before/after positions are directly comparable. Fitting separately
per panel, or on the pooled data, would let the axes rotate between panels and make the
movement unreadable.

    python plot_transport_pca.py --run results/ot_nopca_exh_reg001
    python plot_transport_pca.py --run ... --highlight exh --n-plot 6000

The transported object stores the shared-gene coordinates in obsm:
  X_pca_source      Marson control cells BEFORE transport
  X_pca_transported the same cells AFTER
With --n-pcs 0 those are the standardised gene matrices, not PCs, so the PCA for the figure
is computed here rather than reused.
"""
import argparse
import json
import os

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import scipy.sparse as sp
from sklearn.decomposition import PCA

ROOT = "/athena/cayuga_0014/scratch/nic4030"
# validated: validate_palette.js "#2a78d6,#eb6834" --pairs all  -> ALL CHECKS PASS
SRC_C, TGT_C, BG_C = "#2a78d6", "#eb6834", "#c9c8c3"
INK, INK2, MUT, SURF, GRID = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#e6e5e1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=f"{ROOT}/results/ot_nopca_exh_reg001")
    ap.add_argument("--condition", default="stim8hr")
    ap.add_argument("--highlight", default=None,
                    help="LUAD cell types to draw as the reference. Default: read the run's "
                         "own --target-cell-type from its log, so a map fitted on Exh+Pre-exh "
                         "is judged against Exh+Pre-exh and one fitted on all of LUAD against "
                         "all of LUAD. Pass a substring to override, or '' to force all LUAD. "
                         "When the target is a subset the remaining LUAD cells are still drawn, "
                         "in grey, for context.")
    ap.add_argument("--n-plot", type=int, default=6000, help="cells per group in the figure")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    tr = ad.read_h5ad(f"{args.run}/transported_{args.condition}_ctrl_to_luad.h5ad")
    before, after = tr.obsm["X_pca_source"], tr.obsm["X_pca_transported"]
    genes = list(tr.var_names)
    print(f"transported object: {tr.shape}, before {before.shape}, after {after.shape}")

    # LUAD in the same gene space and the same normalisation the OT run used
    luad = sc.read_h5ad(f"{ROOT}/data/CD4_LUAD_data/CD4_raw_data.h5ad")
    luad = luad[:, [g for g in genes if g in set(luad.var_names)]].copy()
    luad.X = luad.layers["counts"].copy() if "counts" in luad.layers else luad.X.copy()
    sc.pp.normalize_total(luad, target_sum=1e4)
    sc.pp.log1p(luad)
    Xt = luad.X
    Xt = np.asarray(Xt.todense() if sp.issparse(Xt) else Xt, dtype=np.float32)
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-8
    Zt = (Xt - mu) / sd
    print(f"luad: {Zt.shape}")

    # one basis for both panels, fitted on the target
    pca = PCA(n_components=2, svd_solver="randomized", random_state=0).fit(Zt)
    Pt, Pb, Pa = pca.transform(Zt), pca.transform(before), pca.transform(after)
    ev = pca.explained_variance_ratio_
    print(f"PCA on LUAD: PC1 {ev[0]:.1%}, PC2 {ev[1]:.1%}")

    # What did this run actually transport TO? Judging a restricted-target map against all
    # of LUAD compares it to cells it was never asked to reach.
    if args.highlight is None:
        import re as _re
        log = open(f"{args.run}/ot_{args.condition}_ctrl_to_luad.log", encoding="utf-8").read()
        m = _re.search(r"'target_cell_type': (\[[^\]]*\]|None)", log)
        tgt = m.group(1) if m else "None"
        args.highlight = "" if tgt == "None" else _re.findall(r"'([^']+)'", tgt)[0]
        print(f"target read from the run log: {tgt} -> highlight={args.highlight!r}")

    col = next((c for c in ("cell_type_fine", "cell_type") if c in luad.obs), None)
    if col and args.highlight:
        lab = luad.obs[col].astype(str).str.lower()
        hl = lab.str.contains(args.highlight.lower()).values
        print(f"highlighted LUAD cells ('{args.highlight}'): {int(hl.sum())} of {len(Pt)}")
    else:
        hl = np.ones(len(Pt), bool)      # all of LUAD is the reference
        print(f"reference: all {len(Pt)} LUAD cells")

    def sub(X, n, mask=None):
        idx = np.where(mask)[0] if mask is not None else np.arange(len(X))
        if len(idx) > n:
            idx = rng.choice(idx, n, replace=False)
        return X[idx]

    bgp, hlp = sub(Pt, args.n_plot, ~hl), sub(Pt, args.n_plot, hl)
    sel = rng.choice(len(Pb), min(args.n_plot, len(Pb)), replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.4), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURF)
    for ax, P, ttl in ((axes[0], Pb[sel], "BEFORE transport"),
                       (axes[1], Pa[sel], "AFTER transport")):
        ax.set_facecolor(SURF)
        ax.scatter(bgp[:, 0], bgp[:, 1], s=3, c=BG_C, lw=0, alpha=.45, rasterized=True)
        if len(hlp):
            ax.scatter(hlp[:, 0], hlp[:, 1], s=5, c=TGT_C, lw=0, alpha=.65, rasterized=True)
        ax.scatter(P[:, 0], P[:, 1], s=3, c=SRC_C, lw=0, alpha=.45, rasterized=True)
        ax.set_title(ttl, fontsize=12, color=INK, loc="left", pad=8)
        ax.set_xlabel(f"PC1 ({ev[0]:.1%})", fontsize=9.5, color=INK2)
        ax.grid(True, color=GRID, lw=.6)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        for s_ in ("left", "bottom"):
            ax.spines[s_].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
    axes[0].set_ylabel(f"PC2 ({ev[1]:.1%})", fontsize=9.5, color=INK2)

    import matplotlib.lines as mlines
    h = [mlines.Line2D([], [], marker="o", ls="", ms=7, mfc=SRC_C, mec="none",
                       label=f"Marson {args.condition} control (n={len(sel)})"),
         mlines.Line2D([], [], marker="o", ls="", ms=7, mfc=TGT_C, mec="none",
                       label=(f"LUAD {args.highlight} — OT target ({int(hl.sum())} cells)"
                              if args.highlight
                              else f"LUAD, all states — OT target (n={len(hlp)} of {len(Pt)})"))]
    if args.highlight:
        h.append(mlines.Line2D([], [], marker="o", ls="", ms=7, mfc=BG_C, mec="none",
                               label=f"LUAD, other states ({int((~hl).sum())}, not a target)"))
    fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False, fontsize=9.5,
               labelcolor=INK2, bbox_to_anchor=(.5, 0))
    m = json.load(open(f"{args.run}/metrics_{args.condition}_ctrl_to_luad.json"))
    d = m.get("diagnostics", [])
    px = np.mean([x["mean_row_perplexity"] for x in d]) if d else float("nan")
    fig.suptitle(f"Marson control → LUAD, optimal transport  —  "
                 f"{os.path.basename(args.run)}\n"
                 f"shared PCA basis fitted on LUAD · perplexity {px:.1f} · "
                 f"discriminator AUC {m.get('auc_before', float('nan')):.3f} → "
                 f"{m.get('auc_after', float('nan')):.3f} · "
                 f"composition L1 {m.get('composition_l1_before', float('nan')):.3f} → "
                 f"{m.get('composition_l1_after', float('nan')):.3f}",
                 fontsize=12, color=INK, x=.012, ha="left", y=.985)
    fig.subplots_adjust(top=.86, bottom=.12, left=.055, right=.99, wspace=.06)
    out = args.out or f"{args.run}/pca_transport_{args.condition}.png"
    fig.savefig(out, dpi=170, facecolor=SURF)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
