#!/usr/bin/env python
"""
Rank OT-transported perturbations in LUAD space under every scoring mode that applies.

Mirrors the scoring semantics of perturbation_predict_marson2025.py -- same panels, same
leave-one-out, same net axes, same cross-perturbation z -- but on TRANSPORTED MEASURED
CELLS instead of model predictions.

    python score_transported_all_modes.py --run results/ot_final_reg0005

Modes
-----
  raw       panel mean minus the transported-control panel mean.
  zscore    per gene, z across the perturbation cohort, then panel means. This is the
            predict script's primary readout. Zero means "average perturbation", not
            "no effect", and the reference is whatever else was scored.
  ctrl_sd   (pert_mean_g - ctrl_mean_g) / ctrl_sd_g, standardised by the biological
            spread of the transported control cells. This is the second scoring variant
            deferred in NEXT_STEPS section A -- OT gives it for free, because the control
            cells are real cells with a real per-gene spread, so no re-run is needed.

NOT ported: reep5 / emc7. Those baselines are MODEL PREDICTIONS of knocking out two
neutral genes (`predict_marson("REEP5+ctrl")`), subtracted to remove the model's
systematic prediction bias. Neither gene is a screened perturbation, and there is no model
here, so the modes have no analogue. The transported control cells are the baseline.

Coverage: only perturbations with measured cells can be transported. That is 241 for
stim8hr (235 rest, 241 stim48hr), NOT the 544 the predict script scores -- 250 of those
are external genes with no cells. The union across the three conditions is 656 but only 9
perturbations are shared by all three, so pooling conditions means comparing
near-disjoint gene sets (see "Constraints to respect" in NEXT_STEPS).
"""
import argparse
import os

import anndata as ad
import numpy as np
import pandas as pd

ROOT = "/athena/cayuga_0014/scratch/nic4030"

# verbatim from perturbation_predict_marson2025.py
PANELS = {
    "cyto":     ["PRF1", "GNLY", "NKG7", "GZMB", "GZMA", "GZMH", "CST7", "CTSW", "IFNG"],
    "mem_eff":  ["IL7R", "CXCR3", "TBX21", "IFNG", "TNF", "CCL3", "CCL4", "GZMK", "CD40LG"],
    "exhaust":  ["PDCD1", "CXCL13", "TOX", "CTLA4", "TIGIT", "HAVCR2", "LAG3", "ENTPD1",
                 "TNFRSF9", "RGS1", "RGS2", "DUSP4", "BTLA", "CD200", "IL21"],
    "naive_cm": ["CCR7", "TCF7", "LEF1", "SELL", "IL7R", "LTB"],
    "treg":     ["FOXP3", "IL2RA", "CTLA4", "IKZF2", "TNFRSF18", "TIGIT"],
}
# NET_AXIS in the predict script
NETS = [("cyto", "exhaust"), ("mem_eff", "exhaust"), ("naive_cm", "exhaust"),
        ("mem_eff", "treg"), ("naive_cm", "treg")]
EPS = 1e-9


def panel_scores(vec, genes, drop=None):
    """Panel means of one expression vector, leaving out the perturbed gene.

    Leave-one-out matters for the same reason as in the predict script: a gene inside its
    own panel is driven toward zero by its own knockout and drags that panel's mean down,
    which is an artefact of the perturbation rather than a state change. Dropping it from
    BOTH sides of a delta keeps the comparison coherent.
    """
    gi = {g: i for i, g in enumerate(genes)}
    out = {}
    for p, gs in PANELS.items():
        idx = [gi[g] for g in gs if g in gi and g != drop]
        out[p] = float(np.mean(vec[idx])) if idx else np.nan
    return out


def effect_sizes(Xp, Xc, genes, drop=None):
    """Per-CELL effect sizes for one perturbation: Cohen's d and AUC, per panel.

    The mean-shift modes above collapse each perturbation to one number before comparing,
    so a shift driven by a handful of extreme cells is indistinguishable from one the whole
    population moved. These two use the cell-level distributions instead:

      Cohen's d = (mean_pert - mean_ctrl) / pooled SD. Standardised by the spread of the
        CELLS, so it is unaffected by what other perturbations were scored -- unlike the
        cohort z, whose reference the five extreme perturbations in GSE119450_full_5e-6
        (SGTA, DUS1L, RPL26L1, CBX6, RELA) distort: they contribute 13-15% of the per-gene
        SD and push the median of everything else to -0.28 while the mean sits at 0.
      AUC = P(a perturbed cell scores above a control cell). Rank-based, so a few extreme
        cells cannot move it at all. 0.5 = no separation.

    NOT a t-statistic: with ~500 perturbed cells against 32,000 controls the standard error
    is tiny and everything is "significant". d and AUC answer the useful question, which is
    how large and how consistent the shift is.
    """
    from scipy.stats import mannwhitneyu
    gi = {g: i for i, g in enumerate(genes)}
    out = {}
    for p, gs in PANELS.items():
        idx = [gi[g] for g in gs if g in gi and g != drop]
        if not idx:
            out[f"d_{p}"] = out[f"auc_{p}"] = np.nan
            continue
        a, b = Xp[:, idx].mean(1), Xc[:, idx].mean(1)
        n1, n2 = len(a), len(b)
        sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
        out[f"d_{p}"] = float((a.mean() - b.mean()) / sp) if sp > 0 else np.nan
        out[f"auc_{p}"] = float(mannwhitneyu(a, b, alternative="two-sided").statistic / (n1 * n2))
    # the net axis, computed per cell before the comparison rather than as a difference of
    # two separately-standardised numbers
    for fav, unf in NETS:
        fi = [gi[g] for g in PANELS[fav] if g in gi and g != drop]
        ui = [gi[g] for g in PANELS[unf] if g in gi and g != drop]
        if not fi or not ui:
            continue
        a = Xp[:, fi].mean(1) - Xp[:, ui].mean(1)
        b = Xc[:, fi].mean(1) - Xc[:, ui].mean(1)
        n1, n2 = len(a), len(b)
        sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
        out[f"d_{fav}_minus_{unf}"] = float((a.mean() - b.mean()) / sp) if sp > 0 else np.nan
        out[f"auc_{fav}_minus_{unf}"] = float(
            mannwhitneyu(a, b, alternative="two-sided").statistic / (n1 * n2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=f"{ROOT}/results/ot_final_reg0005")
    ap.add_argument("--condition", default="stim8hr")
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    out_dir = args.out_dir or args.run
    os.makedirs(out_dir, exist_ok=True)

    pert = ad.read_h5ad(f"{args.run}/transported_perturbed_{args.condition}.h5ad")
    ctrl = ad.read_h5ad(f"{args.run}/transported_{args.condition}_ctrl_to_luad.h5ad")
    genes = list(pert.var_names)
    assert genes == list(ctrl.var_names), "gene order differs between perturbed and control"
    col = next(c for c in ("perturbed_gene_name", "condition", "guide_id") if c in pert.obs)
    print(f"perturbed {pert.shape}, ctrl {ctrl.shape}, grouping on '{col}'")

    X = np.asarray(pert.X, dtype=np.float32)
    lab = pert.obs[col].astype(str).values
    keep = [p for p in pd.unique(lab) if p not in ("ctrl", "") and (lab == p).sum() >= args.min_cells]
    M = np.vstack([X[lab == p].mean(0) for p in keep])          # (n_perts, n_genes)
    n_cells = np.array([(lab == p).sum() for p in keep])
    print(f"{len(keep)} perturbations with >= {args.min_cells} cells "
          f"(median {int(np.median(n_cells))} cells)")

    Xc = np.asarray(ctrl.X, dtype=np.float32)
    ctrl_mean, ctrl_sd = Xc.mean(0), Xc.std(0)
    print(f"control-cell per-gene sd: median {np.median(ctrl_sd):.3f}, "
          f"min {ctrl_sd.min():.3f} (floored at {EPS})")

    # cohort z, per gene across perturbations -- the predict script's primary readout
    coh_mean, coh_sd = M.mean(0), M.std(0)
    modes = {
        "raw":     M - ctrl_mean,
        "zscore":  (M - coh_mean) / (coh_sd + EPS),
        "ctrl_sd": (M - ctrl_mean) / (ctrl_sd + EPS),
    }

    frames = {}
    for mode, Z in modes.items():
        rows = []
        for i, p in enumerate(keep):
            # for zscore the baseline is the cohort mean, already subtracted, so the
            # panel score is read directly; raw and ctrl_sd are already deltas too
            s = panel_scores(Z[i], genes, drop=p)
            for a, b in NETS:
                s[f"{a}_minus_{b}"] = s[a] - s[b]
            s["perturbation"] = p
            s["n_cells"] = int(n_cells[i])
            rows.append(s)
        df = pd.DataFrame(rows).set_index("perturbation")
        df = df.sort_values("mem_eff_minus_exhaust", ascending=False)
        frames[mode] = df
        f = f"{out_dir}/ranking_{args.condition}_{mode}.csv"
        df.to_csv(f)
        print(f"  wrote {f}")

    # per-cell effect sizes: Cohen's d and AUC
    rows = []
    for p in keep:
        s = effect_sizes(X[lab == p], Xc, genes, drop=p)
        s["perturbation"] = p
        s["n_cells"] = int((lab == p).sum())
        rows.append(s)
    eff = pd.DataFrame(rows).set_index("perturbation").sort_values(
        "d_mem_eff_minus_exhaust", ascending=False)
    frames["cohens_d"] = eff.rename(columns={"d_mem_eff_minus_exhaust": "mem_eff_minus_exhaust"})
    f = f"{out_dir}/ranking_{args.condition}_effect_sizes.csv"
    eff.to_csv(f)
    print(f"  wrote {f}")
    print("\n=== per-cell effect sizes, mem_eff - exhaust ===")
    print(f"  Cohen's d: median {eff.d_mem_eff_minus_exhaust.median():+.3f}  "
          f"range {eff.d_mem_eff_minus_exhaust.min():+.3f} to {eff.d_mem_eff_minus_exhaust.max():+.3f}")
    print(f"  AUC:       median {eff.auc_mem_eff_minus_exhaust.median():.3f}  "
          f"range {eff.auc_mem_eff_minus_exhaust.min():.3f} to {eff.auc_mem_eff_minus_exhaust.max():.3f}")
    print(f"  |d| > 0.2 (a small effect): {int((eff.d_mem_eff_minus_exhaust.abs() > 0.2).sum())}"
          f" of {len(eff)} perturbations")
    print(eff.head(10)[["d_mem_eff_minus_exhaust", "auc_mem_eff_minus_exhaust", "n_cells"]].round(3).to_string())

    # agreement between modes on the primary axis: if raw and zscore rank alike the
    # normalisation is not doing much; if they diverge, which one is reported matters
    print("\n=== rank agreement between modes (mem_eff - exhaust) ===")
    from scipy.stats import spearmanr
    ms = list(frames)   # includes cohens_d, added after the mean-shift modes
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            common = frames[a].index.intersection(frames[b].index)
            r = spearmanr(frames[a].loc[common, "mem_eff_minus_exhaust"],
                          frames[b].loc[common, "mem_eff_minus_exhaust"]).correlation
            print(f"  {a:8s} vs {b:8s}  rho {r:+.3f}")

    for mode in ms:
        d = frames[mode]
        print(f"\n=== {mode}: top 10 / bottom 5 by mem_eff - exhaust ===")
        cols = ["mem_eff", "exhaust", "mem_eff_minus_exhaust", "n_cells"]
        print(pd.concat([d.head(10), d.tail(5)])[cols].round(3).to_string())


if __name__ == "__main__":
    main()
