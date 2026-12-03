"""Rank every perturbation in the CD4 screen by its MEASURED effect on the exhaustion panel.

This reads the screen's own differential-expression statistics, not model predictions, so
the output is ground truth: for each of ~11,400 perturbed genes in each culture condition,
how much did the exhaustion signature move?

    python screen_exhaustion_response.py
    python screen_exhaustion_response.py --panel exhaust --min-kd 70 --top 40
    python screen_exhaustion_response.py --panel cyto --outdir /tmp/out

SIGN CONVENTION. The `log_fc` layer is perturbed-vs-control, verified against the on-target
effect: a knockdown's own gene always has a negative log_fc. So a NEGATIVE panel score means
the signature went DOWN, which for the exhaustion panel is the favourable direction. The
column `reversal` is the negated score, so positive = exhaustion reduced, for convenience.

TWO SUMMARY STATISTICS, both reported, because they disagree and neither is strictly right:

  exh_lfc   unweighted mean log2FC across the panel genes. Interpretable in fold-change
            units, but the panel's genes have very unequal spread in this screen -- SD of
            log2FC runs from 0.13 (DUSP4) to 1.01 (TIGIT) -- so this statistic is dominated
            by a few high-variance genes.
  exh_z     mean of the `zscore` layer across the same genes. Each gene is standardised by
            its own sampling variability first, so all panel members contribute comparably.
            PREFERRED for ranking. Note it mixes effect size with precision: a gene measured
            in many cells gets a larger z for the same fold change.

LEAVE-ONE-OUT. A knockdown drives its own target toward zero, so a perturbation of a gene
that is itself in the panel would score as "reducing the signature" for purely arithmetic
reasons. The target gene is dropped from its own panel before averaging. In v1 this artefact
alone put HAVCR2, BTLA, LAG3 and ENTPD1 at ranks 1-4.

RELIABILITY GATE. Three independent requirements, all reported as separate columns so they
can be re-thresholded without recomputing:
  ontarget_ok    the dataset's own call, `ontarget_effect_category == "on-target KD"`.
  true_kd        knockdown percent computed as (1 - 2**own_log_fc) * 100, from the TARGET
                 GENE'S OWN log_fc. Do NOT use `obs.ontarget_effect_size` for this -- that
                 field is a Z-SCORE, not a log2 fold change (r=0.998 with the zscore layer,
                 r=0.385 with log_fc), and the formula (1 - 2**ontarget_effect_size) * 100
                 reports a median 99.6% knockdown where the truth is 82%.
  target_baseMean  expression of the target. Below ~10 the effect is not resolvable even at
                 high knockdown -- TOX is 94% knocked down at baseMean 3.1.

THE n_DE GATE IS THE ONE THAT MATTERS. `true_kd` and `target_baseMean` only establish that
the knockdown WORKED; `n_total_de_genes` establishes that it DID something. The median
gate-passing perturbation in this screen changes 3-4 genes out of 10,282, and 60-63% change
5 or fewer. Those are transcriptionally inert: the guide cut, the transcript fell, and
nothing downstream moved. Inert perturbations still carry SD(panel z) ~ 0.39 of pure
measurement noise, so any |z| below ~0.8 from a low-n_DE perturbation is not an effect.

This is not a minor filter. Of the 17 genes the v3 table calls "measured right in both
conditions", 10 have n_DE <= 5 -- including PDCD1 (n_DE=1), CTLA4 (1) and HAVCR2 (1), whose
apparent exhaustion reductions of -0.59, -0.48 and -0.75 are noise. That is biologically
expected rather than a data problem: these are surface checkpoints that need ligand
engagement to signal, and an in vitro screen with no PD-L1-bearing target cell gives PD-1
deletion nothing to do. The checkpoint class cannot be assayed here. Use --min-de.

THE ACTIVATION RESIDUAL. 57-70% of ALL gate-passing perturbations lower the exhaustion panel,
because most knockdowns reduce activation and the panel's members (PDCD1, CTLA4, TIGIT, LAG3,
HAVCR2) are activation-induced genes. The strongest reducers in the raw ranking are therefore
the TCR signalosome -- CD3G, CD3E, CD3D, LAT, ZAP70, PLCG1, VAV1 reach z of -3 to -4.6, five
times any curated candidate -- because a cell that never activates expresses no
activation-induced marker. That is abolished T-cell function, not reversed exhaustion, and it
is the opposite of a useful therapeutic hit.

`{panel}_resid` corrects for this: the panel z regressed on an ACTIVATION score (IL2RA, CD69,
MYC, TNFRSF4, IL2, LTA, CD38), fitted within each condition over gate-passing perturbations.
A negative residual means the panel fell MORE than that perturbation's loss of activation
accounts for. The activation set deliberately EXCLUDES the immediate-early genes EGR2, EGR3
and NR4A1: they are activation markers but also exhaustion-associated, so including them
would partly regress the exhaustion signal out of itself. Activation is the best covariate
tested -- r = +0.54/+0.44/+0.48 with exhaustion z across Rest/Stim8hr/Stim48hr, versus
mem_eff +0.45/+0.48/+0.44, cyto +0.34/+0.43/+0.40, proliferation ~0 and log n_DE +0.06/+0.12.

WHAT THE RANKING IS NOT. A gene is only interesting if it beats the background rate, so the
output gives each perturbation's percentile against the gate-passing background rather than
against zero.
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import h5py
import anndata as ad

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEFAULT_H5 = os.path.join(ROOT, "data", "marson2025_data", "GWCD4i.DE_stats.h5ad")

PANELS = {
    "exhaust":  ["PDCD1", "CXCL13", "TOX", "CTLA4", "TIGIT", "HAVCR2", "LAG3", "ENTPD1",
                 "TNFRSF9", "RGS1", "RGS2", "DUSP4", "BTLA", "CD200", "IL21"],
    "cyto":     ["PRF1", "GNLY", "NKG7", "GZMB", "GZMA", "GZMH", "CST7", "CTSW", "IFNG"],
    "mem_eff":  ["IL7R", "CXCR3", "TBX21", "IFNG", "TNF", "CCL3", "CCL4", "GZMK", "CD40LG"],
    "naive_cm": ["CCR7", "TCF7", "LEF1", "SELL", "IL7R", "LTB"],
    "treg":     ["FOXP3", "IL2RA", "CTLA4", "IKZF2", "TNFRSF18", "TIGIT"],
    # Covariate for the residual, NOT a scorable panel. EGR2/EGR3/NR4A1 are deliberately
    # left out: activation-induced but also exhaustion-associated, so they would regress the
    # signal out of itself.
    "_activation_covariate": ["IL2RA", "CD69", "MYC", "TNFRSF4", "IL2", "LTA", "CD38"],
}
ACTIVATION = "_activation_covariate"


def load_table(analysis_dir=HERE):
    """The v3 direction table, for annotating which hits are already candidates."""
    import importlib.util
    p = os.path.join(analysis_dir, "EXPECTED_DIRECTION_v3.py")
    if not os.path.isfile(p):
        return {}, {}
    spec = importlib.util.spec_from_file_location("ed3", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    scored = mod.EXPECTED_DIRECTION
    # Annotate by CITATION strength, not by anything this screen measured -- the table's
    # screen-derived direction tiers were removed on purpose (see its CITATION TIERS block).
    # Using them here would have fed this screen's own output back in as the label.
    tier = {}
    for g in getattr(mod, "CITED_3_PLUS", set()):
        tier[g] = "cit3+"
    for g in getattr(mod, "CITED_2", set()):
        tier[g] = "cit2"
    for g in getattr(mod, "CITED_1", set()):
        tier[g] = "cit1"
    for g in getattr(mod, "CONTESTED_DIRECTION", {}):
        tier[g] = "contested"
    cls = {g: v[1] for g, v in scored.items()}
    for g, v in getattr(mod, "CONTESTED_DIRECTION", {}).items():
        cls[g] = v[1]
    return tier, cls


def own_gene_logfc(h5_path, symbols, targets, chunk=3000):
    """Each row's own target-gene log_fc, via chunked bulk reads.

    Per-row h5py indexing over 34k rows does not finish in reasonable time; reading row
    blocks and gathering with numpy does. Returns NaN where the target symbol is absent
    from var or appears more than once (ambiguous column).
    """
    uniq = {}
    seen = pd.Series(symbols).value_counts()
    for s in set(targets):
        if seen.get(s, 0) == 1:
            uniq[s] = int(np.where(symbols == s)[0][0])
    own = np.array([uniq.get(t, -1) for t in targets])
    out = np.full(len(targets), np.nan, dtype=np.float64)
    with h5py.File(h5_path, "r") as f:
        L = f["layers/log_fc"]
        for s in range(0, L.shape[0], chunk):
            blk = L[s:s + chunk, :]
            o = own[s:s + len(blk)]
            ok = o >= 0
            if ok.any():
                out[s:s + len(blk)][ok] = blk[np.arange(len(blk))[ok], o[ok]]
    return out, own


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", default=DEFAULT_H5)
    ap.add_argument("--panel", default="exhaust",
                   choices=sorted(k for k in PANELS if not k.startswith("_")))
    ap.add_argument("--min-kd", type=float, default=55.0,
                    help="minimum TRUE knockdown percent (default 55)")
    ap.add_argument("--min-basemean", type=float, default=10.0)
    ap.add_argument("--require-ontarget", action="store_true", default=True)
    ap.add_argument("--no-require-ontarget", dest="require_ontarget", action="store_false")
    ap.add_argument("--min-de", type=float, default=20.0,
                    help="minimum n_total_de_genes. Below this the perturbation is "
                         "transcriptionally inert and its panel score is noise "
                         "(default 20; 0 disables)")
    ap.add_argument("--no-residual", action="store_true",
                    help="skip the activation-residualised column")
    ap.add_argument("--top", type=int, default=30, help="rows to print per condition")
    ap.add_argument("--outdir", default=HERE)
    ap.add_argument("--prefix", default=None)
    a = ap.parse_args()

    adata = ad.read_h5ad(a.h5, backed="r")
    obs = adata.obs
    sym = np.asarray(adata.var["gene_name"].astype(str))
    targets = obs["target_contrast_gene_name"].astype(str).values

    panel = PANELS[a.panel]
    found = [(p, int(np.where(sym == p)[0][0])) for p in panel if (sym == p).sum() == 1]
    found.sort(key=lambda x: x[1])
    names = [n for n, _ in found]
    cols = [c for _, c in found]
    missing = sorted(set(panel) - set(names))
    print(f"panel '{a.panel}': {len(names)}/{len(panel)} genes present"
          + (f"   absent: {missing}" if missing else ""))

    # Any gene in BOTH the scored panel and the activation covariate would regress part of
    # the signal out of itself, so drop the overlap from the covariate. treg shares IL2RA.
    cov_genes = [g for g in PANELS[ACTIVATION] if g not in set(panel)]
    dropped_cov = sorted(set(PANELS[ACTIVATION]) - set(cov_genes))
    if dropped_cov:
        print(f"NOTE: {dropped_cov} are in both the '{a.panel}' panel and the activation "
              f"covariate; dropped from the covariate to avoid circularity")
    act = [(p, int(np.where(sym == p)[0][0])) for p in cov_genes
           if (sym == p).sum() == 1]
    act.sort(key=lambda x: x[1])
    act_names = [n for n, _ in act]
    act_cols = [c for _, c in act]
    print(f"activation covariate: {len(act_names)}/{len(cov_genes)} genes "
          f"({', '.join(act_names)})")

    with h5py.File(a.h5, "r") as f:
        P_lfc = f["layers/log_fc"][:, cols]
        P_z = f["layers/zscore"][:, cols]
        P_padj = f["layers/adj_p_value"][:, cols]
        A_z = f["layers/zscore"][:, act_cols]
    print(f"loaded panel matrices: {P_lfc.shape}")

    # leave-one-out: blank the target's own column
    pos = {n: i for i, n in enumerate(names)}
    selfcol = np.array([pos.get(t, -1) for t in targets])
    m = selfcol >= 0
    for M in (P_lfc, P_z, P_padj):
        M[np.arange(len(M))[m], selfcol[m]] = np.nan
    apos = {n: i for i, n in enumerate(act_names)}
    aself = np.array([apos.get(t, -1) for t in targets])
    am = aself >= 0
    A_z = A_z.astype(float)
    A_z[np.arange(len(A_z))[am], aself[am]] = np.nan
    print(f"leave-one-out applied to {int(m.sum())} rows "
          f"({sorted(set(targets[m]))[:8]}{'...' if m.sum() > 8 else ''})")

    print("extracting each target's own log_fc for the true-knockdown gate ...")
    own_lfc, _ = own_gene_logfc(a.h5, sym, targets)
    true_kd = (1 - 2 ** own_lfc) * 100

    tier, cls = load_table()
    df = pd.DataFrame({
        "gene": targets,
        "condition": obs["culture_condition"].astype(str).values,
        "n_cells": obs["n_cells_target"].values,
        "target_baseMean": obs["target_baseMean"].values,
        "true_kd": true_kd,
        "ontarget_ok": (obs["ontarget_effect_category"].astype(str) == "on-target KD").values,
        "offtarget_flag": obs["offtarget_flag"].values,
        f"{a.panel}_lfc": np.nanmean(P_lfc, axis=1),
        f"{a.panel}_z": np.nanmean(P_z, axis=1),
        "n_panel_down_sig": np.nansum((P_padj < 0.05) & (P_lfc < 0), axis=1),
        "n_panel_up_sig": np.nansum((P_padj < 0.05) & (P_lfc > 0), axis=1),
        "n_total_de_genes": obs["n_total_de_genes"].values,
        "activation_z": np.nanmean(A_z, axis=1),
    })
    df["reversal"] = -df[f"{a.panel}_z"]
    df["in_v3_table"] = df.gene.map(lambda g: tier.get(g, ""))
    df["v3_class"] = df.gene.map(lambda g: cls.get(g, ""))

    df["passes_gate"] = (df.true_kd > a.min_kd) & (df.target_baseMean > a.min_basemean)
    if a.require_ontarget:
        df["passes_gate"] &= df.ontarget_ok
    df["active"] = df.n_total_de_genes >= a.min_de
    if a.min_de > 0:
        df["passes_gate"] &= df.active

    # Activation residual, fitted per condition over gate-passing rows only, so inert and
    # failed perturbations cannot drag the fit.
    rcol = f"{a.panel}_resid"
    df[rcol] = np.nan
    if not a.no_residual:
        for cond in df.condition.unique():
            sel = (df.condition == cond) & df.passes_gate
            sub = df[sel]
            good = sub[f"{a.panel}_z"].notna() & sub.activation_z.notna()
            if good.sum() < 50:
                continue
            x = sub.loc[good, "activation_z"].values
            y = sub.loc[good, f"{a.panel}_z"].values
            b1, b0 = np.polyfit(x, y, 1)
            idx = sub.index[good]
            df.loc[idx, rcol] = y - (b0 + b1 * x)
            print(f"  residual fit {cond}: {a.panel}_z = {b0:+.3f} {b1:+.3f}*activation_z "
                  f"(n={int(good.sum())}, r={np.corrcoef(x, y)[0,1]:+.3f})")

    prefix = a.prefix or f"screen_{a.panel}_response"
    os.makedirs(a.outdir, exist_ok=True)

    sortcol = f"{a.panel}_z" if a.no_residual else rcol
    summary = []
    for cond, grp in df.groupby("condition"):
        ok = grp[grp.passes_gate & grp[sortcol].notna()].copy()
        ok["rank"] = ok[sortcol].rank(method="min").astype(int)
        ok["percentile"] = 100 * ok[sortcol].rank(pct=True)
        ok = ok.sort_values(sortcol)
        p = os.path.join(a.outdir, f"{prefix}_{cond}.csv")
        ok.to_csv(p, index=False)
        bg_down = (ok[f"{a.panel}_z"] < 0).mean()
        summary.append(dict(condition=cond, n_gate=len(ok),
                            frac_down=bg_down,
                            median_z=ok[f"{a.panel}_z"].median()))
        print(f"\n{'='*100}\n{cond}: {len(ok)} perturbations pass the gate "
              f"(kd>{a.min_kd:g}%, baseMean>{a.min_basemean:g}, n_DE>={a.min_de:g}"
              f"{', on-target' if a.require_ontarget else ''})")
        print(f"  {100*bg_down:.1f}% of them LOWER the {a.panel} panel  "
              f"(median z {ok[f'{a.panel}_z'].median():+.3f})  <-- background rate")
        print(f"  ranked by {sortcol}")
        print(f"  -> {p}")
        hdr=(f"  {'rank':>5} {'gene':11}{'resid':>8}{'z':>8}{'actv':>7}{'lfc':>8}"
             f"{'kd%':>6}{'bm':>8}{'nDE':>6}{'cells':>7}  v3")
        def line(r):
            rv=r[rcol]
            return (f"  {r['rank']:>5} {r.gene:11}"
                    f"{(f'{rv:+8.2f}' if np.isfinite(rv) else '      --')}"
                    f"{r[f'{a.panel}_z']:+8.2f}{r.activation_z:+7.2f}"
                    f"{r[f'{a.panel}_lfc']:+8.3f}{r.true_kd:6.0f}{r.target_baseMean:8.1f}"
                    f"{int(r.n_total_de_genes):6}{int(r.n_cells):7}  {r.in_v3_table}")
        if a.top:
            print(f"\n  TOP {a.top} that lower the panel most, activation-corrected:")
            print(hdr)
            for _, r in ok.head(a.top).iterrows(): print(line(r))
            print(f"\n  TOP 10 that RAISE it most:")
            print(hdr)
            for _, r in ok.tail(10).iloc[::-1].iterrows(): print(line(r))

    # cross-condition consistency
    piv = df[df.passes_gate].pivot_table(index="gene", columns="condition",
                                         values=sortcol, aggfunc="first")
    piv["n_cond"] = piv.notna().sum(axis=1)
    both = piv[piv.n_cond >= 2]
    conds = [c for c in piv.columns if c != "n_cond"]
    piv["all_down"] = (both[conds] < 0).all(axis=1)
    piv["all_up"] = (both[conds] > 0).all(axis=1)
    piv["mean_z"] = piv[conds].mean(axis=1)
    cp = os.path.join(a.outdir, f"{prefix}_by_gene.csv")
    piv.sort_values("mean_z").to_csv(cp)
    cons = piv[(piv.n_cond >= 2) & piv.all_down].sort_values("mean_z")
    print(f"\n{'='*92}\nCONSISTENT across >=2 conditions: {int((piv.n_cond>=2).sum())} genes "
          f"measured in 2+, of which {len(cons)} lower the panel in ALL of them")
    print(f"  -> {cp}")
    print(f"\n  TOP 30 most consistent reducers (mean z across conditions):")
    print(f"  {'gene':11}{'mean z':>9}{'n_cond':>7}  v3")
    for g, r in cons.head(30).iterrows():
        print(f"  {g:11}{r.mean_z:+9.2f}{int(r.n_cond):7}  {tier.get(g,'')}")
    pd.DataFrame(summary).to_csv(os.path.join(a.outdir, f"{prefix}_summary.csv"), index=False)
    print(f"\ndone. background rates: "
          + ", ".join(f"{s['condition']} {100*s['frac_down']:.0f}%" for s in summary))


if __name__ == "__main__":
    main()
