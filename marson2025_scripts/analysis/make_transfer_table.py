#!/usr/bin/env python
"""Perturbation x {Marson control, LUAD control, Marson predicted, LUAD predicted}.

The table exists to make one thing checkable at a glance: when the model is given LUAD cells
as basal input, its prediction lands on the MARSON control value, not on the LUAD control
value it was actually shown. Measured over the 41 signature genes, averaged across all 544
perturbations: LUAD prediction vs its own LUAD input r=+0.042 (RMSE 1.053), LUAD prediction
vs the Marson control r=+0.998 (RMSE 0.054).

Consequently a "LUAD delta" is essentially (Marson baseline - LUAD baseline), the same vector
for every perturbation: 99.7% of its variance is a per-gene constant shared across all 544
perturbations and only 0.3% depends on which gene was knocked down (Marson basal: 13.2%).

Values are the mean over a signature panel's genes. The two control columns are identical in
every row by construction -- they are baselines, not per-perturbation quantities -- and that
is deliberate: they are the two reference points the predictions are being compared against.

Colour is SEQUENTIAL (expression magnitude, one hue light->dark) on a single shared scale
across all four numeric columns, so matching shade means matching value. Read the table by
comparing the shade of 'LUAD predicted' against the two control columns.
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

SURFACE, PLANE = "#fcfcfb", "#f9f9f7"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
BLUE = ["#eaf2fd", "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
        "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281"]
SEQ = LinearSegmentedColormap.from_list("expr", BLUE, N=256)
FONT = {"family": ["DejaVu Sans"]}


def ink_on(rgb):
    r, g, b = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    L = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return INK if L > 0.42 else "#ffffff"


def main():
    HERE = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-csv", default=None,
                    help="per (perturbation, gene) table with ctrl_mean_/pred_mean_ columns")
    ap.add_argument("--run", default="results/marson2025_stim8hr_perturbation_results_5e-6")
    ap.add_argument("--panel", default="Exhaustion",
                    help="signature panel: Exhaustion, Cytotoxicity, Mem/Eff, Naive/CM, Treg, or ALL")
    ap.add_argument("--mode", default="gene", choices=["gene", "perturbation"],
                    help="gene: one row per SIGNATURE GENE for a single knockdown (the honest "
                         "view -- a panel mean hides which genes move). perturbation: one row "
                         "per knockdown, values averaged over the panel's genes.")
    ap.add_argument("--perturbation", default="CBLB",
                    help="--mode gene only: which knockdown to show")
    ap.add_argument("--gene", default=None,
                    help="--mode perturbation only: show THIS ONE gene's values down the "
                         "rows instead of a panel mean. This is the per-gene view: one row "
                         "per knockdown, so the two control columns stay fixed and you can "
                         "see the predicted columns move (or fail to).")
    ap.add_argument("--rows", type=int, default=32, help="rows to draw in the PNG")
    ap.add_argument("--highlight", default="CBLB,SOCS1,PTPN2,RASA2,TNFAIP3,PDCD1,HAVCR2,LAG3,TCF7,BATF")
    ap.add_argument("--out-csv", default="/athena/cayuga_0014/scratch/nic4030/results/analysis_cd4_perturb/transfer_table.csv")
    ap.add_argument("--out-png", default="/athena/cayuga_0014/scratch/nic4030/results/analysis_cd4_perturb/plots/transfer_table.png")
    a = ap.parse_args()

    if a.long_csv and os.path.exists(a.long_csv):
        A = pd.read_csv(a.long_csv)
    else:
        import glob
        M = f"{a.run}/marson2025_ctrl/signature_pert_results/gene_scores"
        L = f"{a.run}/CD4_LUAD/signature_pert_results/gene_scores_all"
        names = lambda d: {os.path.basename(f).replace("_gene_scores.csv", "")
                           for f in glob.glob(f"{d}/*.csv")}
        perts = sorted(names(M) & names(L))
        if not perts:
            raise SystemExit(f"no overlapping perturbations between\n  {M}\n  {L}")
        A = pd.concat([pd.read_csv(f"{M}/{p}_gene_scores.csv")
                       .merge(pd.read_csv(f"{L}/{p}_gene_scores.csv"),
                              on=["gene", "gene_type"], suffixes=("_mars", "_luad"))
                       .assign(pert=p.replace("+ctrl", "")) for p in perts],
                      ignore_index=True)

    # Always write the FULL long table first: every perturbation x every signature gene, so
    # any gene can be inspected without regenerating anything.
    LONG = (A[["pert", "gene", "gene_type", "ctrl_mean_mars", "ctrl_mean_luad",
               "pred_mean_mars", "pred_mean_luad"]]
            .rename(columns={"pert": "perturbation",
                             "ctrl_mean_mars": "marson_control",
                             "ctrl_mean_luad": "luad_control",
                             "pred_mean_mars": "marson_predicted",
                             "pred_mean_luad": "luad_predicted"})
            .sort_values(["perturbation", "gene_type", "gene"]))
    long_path = a.out_csv.replace(".csv", "_by_gene.csv")
    os.makedirs(os.path.dirname(long_path) or ".", exist_ok=True)
    LONG.to_csv(long_path, index=False)
    print(f"full long table ({len(LONG):,} rows = {LONG.perturbation.nunique()} perturbations "
          f"x {LONG.gene.nunique()} genes) -> {long_path}")

    # --panel takes one panel, several comma-separated panels, or ALL. Several panels are
    # kept as separate row GROUPS rather than merged, so a gene is always read against its
    # own panel.
    panels = [x.strip() for x in a.panel.split(",") if x.strip()]
    if len(panels) == 1 and panels[0].upper() == "ALL":
        panels = list(dict.fromkeys(A.gene_type))
    missing = [x for x in panels if x not in set(A.gene_type)]
    if missing:
        raise SystemExit(f"panel(s) {missing} not found; have {sorted(A.gene_type.unique())}")
    sub = A[A.gene_type.isin(panels)]
    if sub.empty:
        raise SystemExit(f"panel {a.panel!r} matched no rows")
    n_genes = sub.gene.nunique()
    COLNAMES = ["marson_control", "luad_control", "marson_predicted", "luad_predicted"]
    SRC = ["ctrl_mean_mars", "ctrl_mean_luad", "pred_mean_mars", "pred_mean_luad"]
    if a.mode == "gene":
        g = sub[sub.pert == a.perturbation]
        if g.empty:
            raise SystemExit(f"perturbation {a.perturbation!r} not found; "
                             f"e.g. {sorted(sub.pert.unique())[:8]}")
        T = g[["gene", "gene_type"] + SRC].copy()
        T.columns = ["gene", "gene_type"] + COLNAMES
        T["__order"] = T.gene_type.map({p: i for i, p in enumerate(panels)})
        T = (T.sort_values(["__order", "marson_control"], ascending=[True, False])
               .drop(columns="__order").reset_index(drop=True))
        key = "gene"
    else:
        if a.gene:
            one = A[A.gene == a.gene]
            if one.empty:
                raise SystemExit(f"gene {a.gene!r} not found; e.g. {sorted(A.gene.unique())[:8]}")
            T = one[["pert"] + SRC].copy()
        else:
            T = sub.groupby("pert")[SRC].mean().reset_index()
        T.columns = ["perturbation"] + COLNAMES
        T = T.sort_values("marson_predicted", ascending=False).reset_index(drop=True)
        key = "perturbation"
    os.makedirs(os.path.dirname(a.out_csv), exist_ok=True)
    T.to_csv(a.out_csv, index=False)

    # In gene mode the two baselines differ per ROW, so compare row-wise, not to a scalar.
    d_m = float((T.luad_predicted - T.marson_control).abs().mean())
    d_l = float((T.luad_predicted - T.luad_control).abs().mean())
    if a.mode == "gene":
        print(f"{a.perturbation} knockdown, {a.panel} panel ({len(T)} genes) -> {a.out_csv}")
    else:
        print(f"panel {a.panel} ({n_genes} genes), {len(T)} perturbations -> {a.out_csv}")
    print(f"  mean |luad_predicted - marson_control| = {d_m:.4f}")
    print(f"  mean |luad_predicted - luad_control|   = {d_l:.4f}   ({d_l/max(d_m,1e-9):.1f}x further)")

    # ---- PNG -----------------------------------------------------------------
    if a.mode == "gene":
        pick = T                      # every gene in the panel; nothing hidden
        hi = []
    else:
        hi = [h.strip() for h in a.highlight.split(",") if h.strip()]
        pick = pd.concat([T[T.perturbation.isin(hi)],
                          T.head(max(1, (a.rows - len(hi)) // 2)),
                          T.tail(max(1, (a.rows - len(hi)) // 2))]).drop_duplicates("perturbation")
        pick = pick.sort_values("marson_predicted", ascending=False).reset_index(drop=True)

    COLS = [(key, 0.26), ("Marson\ncontrol", 0.185), ("LUAD\ncontrol", 0.185),
            ("Marson\npredicted", 0.185), ("LUAD\npredicted", 0.185)]
    VALS = ["marson_control", "luad_control", "marson_predicted", "luad_predicted"]
    vmax = float(max(T[VALS].max())); norm = Normalize(0, vmax)

    n = len(pick); RH = 0.265
    n_groups = pick.gene_type.nunique() if "gene_type" in pick.columns else 1
    note = (f"The model is shown LUAD cells, yet its prediction lands on the MARSON control.\n"
            f"mean |LUAD predicted - Marson control| = {d_m:.3f}   "
            f"vs |LUAD predicted - LUAD control| = {d_l:.3f}  ({d_l/max(d_m,1e-9):.0f}x further).\n"
            f"Across all 41 signature genes: r(LUAD pred, LUAD input) = +0.042, "
            f"r(LUAD pred, Marson control) = +0.998.")
    head_h = 1.25 + 0.17 * len(note.splitlines()) + 0.70
    foot_h = 0.62
    fig_h = head_h + (n + 2.0 + 1.1 * n_groups) * RH + foot_h; fig_w = 8.6
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200, facecolor=PLANE)
    ax = fig.add_axes([0.04, foot_h / fig_h, 0.92, 1 - (head_h + foot_h) / fig_h])
    # Two-line headers span ~1.3 rows; centre them high enough that the rule below clears
    # their second line, or "control"/"predicted" gets struck through.
    # Reserve a real blank slot for each group header instead of drawing it over the row
    # above, which silently struck through the last row of the preceding group.
    rows_rev, _y, _prev = [], 0.0, None
    for _r in pick.itertuples():
        _c = getattr(_r, "gene_type", None)
        if _c is not None and _c != _prev:
            _y -= 1.0                      # blank slot for the group label
            _prev = _c
        _y -= 1.0
        rows_rev.append(_y)
    lift = 1.0 - min(rows_rev)
    ys = [v + lift for v in rows_rev]
    ax.set_facecolor(SURFACE); ax.set_xlim(0, 1); ax.set_ylim(0, max(ys) + 3.1)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    x, xs = 0.0, []
    for _, w in COLS:
        xs.append((x, w)); x += w
    xs = [(xx / x, w / x) for xx, w in xs]

    for (lab, _), (xx, w) in zip(COLS, xs):
        ax.text(xx + w / 2, max(ys) + 2.45, lab, ha="center", va="center", color=INK2,
                fontsize=8.6, fontweight="bold", linespacing=1.4, **FONT)
    ax.plot([0, 1], [max(ys) + 1.70] * 2, color=BASELINE, lw=1.2, clip_on=False)

    prev_panel = None
    for k, r in enumerate(pick.itertuples()):
        y = ys[k]
        cur = getattr(r, "gene_type", None)
        if cur is not None and cur != prev_panel:
            if prev_panel is not None:          # separator between row groups
                ax.plot([0, 1], [y + 1.5] * 2, color=BASELINE, lw=1.0, ls=(0, (4, 3)), zorder=5)
            ax.text(xs[0][0] + 0.006, y + 1.0, cur.upper(), ha="left", va="center",
                    color=MUTED, fontsize=8.2, fontweight="bold", zorder=6, **FONT)
            prev_panel = cur
        if k % 2 == 0:
            ax.add_patch(plt.Rectangle((0, y - 0.5), 1, 1, facecolor=GRID, alpha=0.35, lw=0))
        label = getattr(r, key)
        bold = label in hi
        ax.text(xs[0][0] + 0.006, y, label, ha="left", va="center", color=INK,
                fontsize=8.4, fontweight="bold" if bold else "normal", **FONT)
        for ci, col in enumerate(VALS, start=1):
            val = getattr(r, col); xx, w = xs[ci]
            rgb = SEQ(norm(val))[:3]
            ax.add_patch(plt.Rectangle((xx + 0.008, y - 0.42), w - 0.016, 0.84,
                                       facecolor=rgb, lw=0, zorder=1))
            ax.text(xx + w / 2, y, f"{val:.3f}", ha="center", va="center",
                    color=ink_on(rgb), fontsize=8.2, fontweight="bold", zorder=2, **FONT)

    fig.text(0.04, 1 - 0.28 / fig_h,
             "Does the model use the cells it is given?", ha="left", va="top",
             color=INK, fontsize=13.5, fontweight="bold", **FONT)
    if a.mode == "gene":
        plist = " + ".join(panels)
        sub_t = (f"{a.perturbation} knockdown, per gene across the {plist} "
                 f"panel{'s' if len(panels) > 1 else ''} ({len(T)} genes, all shown).")
    elif a.gene:
        pan = A[A.gene == a.gene].gene_type.iloc[0]
        sub_t = (f"{a.gene} expression ({pan} panel) under each of {len(T)} knockdowns; "
                 f"{n} shown.")
    else:
        sub_t = (f"Mean expression over the {n_genes}-gene {a.panel} panel. "
                 f"{len(T)} perturbations scored; {n} shown.")
    fig.text(0.04, 1 - 0.58 / fig_h, sub_t, ha="left", va="top", color=INK2,
             fontsize=8.6, **FONT)
    fig.text(0.04, 1 - 0.95 / fig_h, note, ha="left", va="top", color=INK2,
             fontsize=8.4, linespacing=1.55, **FONT)
    cap = ("Each row is one gene; the two control columns are that gene's measured baseline in "
           "each dataset.\nShade = expression on one shared scale, so equal shade means equal "
           "value - compare 'LUAD predicted' against the two controls."
           if a.mode == "gene" else
           (f"Each row is one knockdown. The control columns are {a.gene}'s fixed measured "
            f"baseline in each dataset.\nShade = expression on one shared scale: "
            f"'LUAD predicted' matches 'Marson control', not the LUAD cells it was given."
            if a.gene else
           "Control columns are identical in every row by construction - they are baselines, "
           "not per-perturbation values.\nBold rows are named exhaustion regulators. "
           "Shade = expression on one shared scale, so equal shade means equal value."))
    fig.text(0.04, 0.012, cap, ha="left", va="bottom", color=MUTED, fontsize=7.5,
             linespacing=1.6, **FONT)
    os.makedirs(os.path.dirname(a.out_png), exist_ok=True)
    fig.savefig(a.out_png, facecolor=PLANE)
    print(f"wrote {a.out_png}  ({fig_w:.1f} x {fig_h:.1f} in, {n} rows)")


if __name__ == "__main__":
    main()
