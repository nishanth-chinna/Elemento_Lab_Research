#!/usr/bin/env python
"""
One row per (run, cell class): every diagnostic we have accumulated for the CD4 LUAD
signature ranking, in one table.

    python run_summary_table.py                     # CD4, writes run_summary_cd4.csv
    python run_summary_table.py --screen cd8        # CD8 / GSE119450
    python run_summary_table.py --top 25            # also print the best rows to stdout

Columns, and why each is here
-----------------------------
run / condition / arch / lr / cell_class
    The run identity, split out so the table can be pivoted.

n_perts, n_cand
    Perturbations scored, and how many of them carry an expected-direction label (the
    labelled subset is all the rho / AUC columns can use).

min_z, mean_z, median_z, max_z, sd_z
    The net z-score axis (mem_eff_z - exhaust_z) across perturbations. mean_z is ~0 BY
    CONSTRUCTION -- the z is centred per gene across the cohort -- so it is a check that
    the scoring ran, not a result. sd_z is the usable spread, and min/max show whether the
    cohort is symmetric or dragged by a tail (the CD8 negative offset was a few extreme
    perturbations stretching one side).

min_d, mean_d, median_d, max_d, sd_d
    Same for the gene-wise Cohen's d. Here the centre is NOT fixed by construction: a
    negative median_d means the typical perturbation is predicted to move toward
    exhaustion relative to the REEP5 baseline, which is a real (and consistent) offset.
    min_d/max_d are in interpretable units -- |d| past ~3 is not a believable effect for a
    single knockout read out on a gene panel, and seeing where the extremes sit is what
    separates a run with a few strong predictions from one whose whole cohort is inflated.

sd_mean_shift, median_pooled_sd
    The two factors d is built from, panel-level, from the per-cell npz:
    d = (mean_pert - mean_ctrl) / pooled_cell_SD. sd_mean_shift is how much the NUMERATOR
    varies across perturbations; median_pooled_sd is the typical DENOMINATOR. Separating
    them matters because a large sd_d can come from either, and the two mean opposite
    things -- a big numerator is a strong predicted effect, a tiny denominator is a
    collapsed per-cell variance (the model predicting the same value for every cell).
    The high-learning-rate runs are the second case, not the first.

rho_z / p_z / rho_d / p_d
    Spearman of the score against the expected direction over the labelled genes, with
    the two-sided p. n=58 for CD4, so SE(rho) ~ 0.13 and p is not small for anything here.

auc_z / auc_d / auc_se
    P(a favourable gene ranks above an unfavourable one). Scale-free, so unlike rho it
    cannot be flattered by the weight magnitudes -- only the sign of the label is used.

z_vs_d
    Spearman between the two scores over the whole cohort. High means the two metrics
    agree on the ranking; it drops exactly where one of them is reading noise.

pred_lo / pred_hi / n_neg_panel
    Predicted panel means in log1p-normalised expression units, for the two panels on the
    axis. The observed LUAD control panel means are ~0.3-2.0 and log1p of a normalised
    count cannot be negative, so these three columns are a sanity check on the predictions
    themselves rather than on the ranking. They are what showed the pretrained runs emit
    negative (scGPT) or ~27 (scGenePT) panel means.

rank_rho_z_valid / rank_rho_d_valid / rank_auc_z_valid
    Rank within the cell class, best first, over the VALID rows only -- invalid rows are NA.
    Ranking the invalid rows alongside the rest was dropped: once a row is marked as having
    no differential prediction or a runaway spread, a position in the ordering only invites
    it to be read as a result. Rows are sorted by cell class then rank_rho_z_valid, so the
    file reads as the ranked list directly and the invalid rows fall to the bottom.

shift_candidate / shift_unlabelled / sign_acc_raw / sign_acc_centred
    The centring constant (median net d of the labelled candidates, and of the unlabelled
    perturbations as a non-circular alternative) and the fraction of labelled genes whose
    SIGN is right before and after subtracting it. Ranking metrics are unaffected by the
    shift; these columns exist so a d value's sign can be quoted at all.

valid / invalid_reason
    Three levels: valid, valid-with-a-warning (`warn` / `warning_reason` -- still ranked,
    but the effect sizes should not be read at face value), and invalid.
    Marked per ROW, not per run. Two rules: a run-level list, and a row-level floor of
    sd_d <= 0.01 that invalidates an individual cell class whatever the rest of the run
    does. Every row is kept and ranked; invalid ones are marked, not dropped. Three for
    runaway spread (stim8hr_1e-4, stim8hr_5e-5, stim48hr_1e-4) and the six pretrained for
    having no differential prediction. The list is explicit rather than a threshold: sd_d is
    continuous with no gap, and the two failure modes sit at opposite ends of it. The
    diagnostic columns above (sd_d, median_pooled_sd, pred_lo/pred_hi, flag_*) are what the
    call rests on, so it stays auditable.
"""
import argparse
import ast
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = "/athena/cayuga_0014/scratch/nic4030"
HERE = os.path.dirname(os.path.abspath(__file__))
W = {"high": 2.0, "med": 1.0, "low": 0.5}

SCREENS = {
    "cd4": dict(pattern="results/marson2025_*perturbation_results*", subdir="CD4_LUAD",
                strip="marson2025_", fav="mem_eff", unf="exhaust",
                groups=["all", "exhausted", "pre_exhausted", "mem_eff", "treg"],
                core=["all", "exhausted", "pre_exhausted"], dead_classes=["treg"],
                eval_script=f"{HERE}/evaluate_runs.py"),
    "cd8": dict(pattern="results/GSE119450_*perturbation_results*", subdir="CD8_LUAD",
                strip="GSE119450_", fav="cyto", unf="exhaust",
                groups=["all", "cytotoxic", "exhausted"],
                core=["all", "exhausted"], dead_classes=[],
                eval_script=f"{ROOT}/scripts/GSE119450_scripts/analysis/evaluate_runs.py"),
}


def _frozen(path):
    src = open(path, encoding="utf-8").read()
    ed = next(ast.literal_eval(n.value) for n in ast.parse(src).body
              if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "id", None) == "EXPECTED_DIRECTION")
    return {g: W.get(v[2], 1.0) * (1.0 if v[0] == "FAV" else -1.0)
            for g, v in ed.items() if v[0] in ("FAV", "UNF")}


def expected(path, scheme="sign"):
    """Signed expected-direction weights.

    v2 (default) is the four-tier restratification in EXPECTED_DIRECTION_v2_proposed.py:
    |3| in-vivo knockout evidence, |2| strong human in-vitro or a clinical axis, |1|
    suggestive, |0.5| contested. It exists because the frozen table piles 47 of 59 genes at
    |2.0|, making the "confidence-weighted" rho effectively a binary contrast.

    v2 covers the CD4 gene set. Genes it does not list -- the CD8-specific entries -- fall
    back to their frozen weight, so the CD8 table is a mix and only the shared genes are
    regraded.

    CAVEAT that must travel with any rho computed from v2: the tiers were assigned AFTER
    the rankings were seen, so a v2 rho is not out-of-sample. Directions are unchanged from
    frozen, so AUC and the sign test are unaffected by construction -- only rho moves.
    Pass scheme="frozen" for the blind comparison.
    """
    froz = _frozen(path)
    if scheme == "sign":
        # DEFAULT. Direction only, +/-1. Three reasons the graded weights were dropped:
        #   * AUC never used them -- ranking_auc() reads only sign(label), so every AUC ever
        #     reported here was already a +/-1 analysis.
        #   * they were near-binary anyway: frozen puts 47 of 59 genes at |2|.
        #   * they are not blind. The v2 tiers were assigned AFTER the rankings were seen
        #     (see EXPECTED_DIRECTION_v2_proposed.py), and frozen vs v2 agree at rho=0.977
        #     across 55 runs, so the re-tiering bought almost nothing for a real bias risk.
        # Cost of the switch, measured: exhaustion-axis rho falls +0.129 -> +0.107 and run
        # rankings shift (frozen vs sign agree at rho=0.77). That drop is the honest
        # direction -- the weighted version was borrowing signal from post-hoc tiers.
        # NOTE: with +/-1, rho and AUC both depend only on sign, so they are near-duplicates.
        # Report AUC as primary and rho as a secondary view, never as independent evidence.
        return {g: (1.0 if w > 0 else -1.0) for g, w in froz.items()}
    if scheme == "frozen":
        return froz
    src = open(f"{HERE}/EXPECTED_DIRECTION_v2_proposed.py", encoding="utf-8").read()
    v2 = next(ast.literal_eval(n.value) for n in ast.parse(src).body
              if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "id", None) == "EXPECTED_DIRECTION_V2")
    out = dict(froz)
    out.update({g: float(v[2]) * (1.0 if v[0] == "FAV" else -1.0)
                for g, v in v2.items() if v[0] in ("FAV", "UNF")})
    return out


def auc(scores, labels):
    s, l = np.asarray(scores, float), np.asarray(labels, float)
    f, u = s[l > 0], s[l < 0]
    if not len(f) or not len(u):
        return np.nan, np.nan
    a = mannwhitneyu(f, u, alternative="two-sided").statistic / (len(f) * len(u))
    se = np.sqrt((len(f) + len(u) + 1) / (12.0 * len(f) * len(u)))
    return float(a), float(se)


def parse_run(name, strip):
    r = name.replace(strip, "").replace("_perturbation_results", "").replace("perturbation_results_", "")
    cond = r.split("_")[0]
    arch = "scGenePT" if "scgenept" in r else "scGPT"
    m = re.search(r"(1e-4|5e-5|1e-5|5e-6|1e-6)$", r)
    lr = m.group(1) if m else ("pretrained" if "pretrained" in r else "?")
    return r, cond, arch, lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", default="cd4", choices=list(SCREENS))
    ap.add_argument("--weights", default="sign", choices=["sign", "v2", "frozen"],
                    help="expected-direction weighting; v2 is the four-tier restratification")
    ap.add_argument("--since", type=float, default=1790827200,
                    help="ignore score files older than this epoch (default: 2026-10-01, "
                         "i.e. only the re-run outputs that carry the Cohen's d columns)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--top", type=int, default=0, help="also print this many best rows by rho_z")
    args = ap.parse_args()
    S = SCREENS[args.screen]
    w = expected(S["eval_script"], args.weights)
    axis = f"{S['fav']}_minus_{S['unf']}"
    rows = []

    for d in sorted(glob.glob(os.path.join(ROOT, S["pattern"]))):
        run, cond, arch, lr = parse_run(os.path.basename(d), S["strip"])
        sd = f"{d}/{S['subdir']}/signature_pert_results"
        for g in S["groups"]:
            pz = f"{sd}/LUAD_signature_scores_{g}_zscore.csv"
            pe = f"{sd}/LUAD_signature_scores_{g}_effect_size.csv"
            if not (os.path.exists(pz) and os.path.exists(pe)):
                continue
            if os.path.getmtime(pe) < args.since:
                continue
            zf, ef = pd.read_csv(pz), pd.read_csv(pe)
            zc = f"{axis}_zscore"
            dc = f"dg_{axis}"
            if zc not in zf.columns or dc not in ef.columns:
                continue
            zf, ef = zf.set_index("perturbation"), ef.set_index("perturbation")
            i = zf.index.intersection(ef.index)
            zs, ds = zf.loc[i, zc].astype(float), ef.loc[i, dc].astype(float)

            gene = pd.Series(i, index=i).str.replace(r"\+ctrl", "", regex=True)
            lab = gene[gene.isin(w)].map(w)
            r = dict(run=run, condition=cond, arch=arch, lr=lr, cell_class=g,
                     n_perts=len(i), n_cand=len(lab))
            rz = spearmanr(lab, zs.loc[lab.index])
            rd = spearmanr(lab, ds.loc[lab.index])
            az, ase = auc(zs.loc[lab.index], lab)
            ad, _ = auc(ds.loc[lab.index], lab)
            r.update(min_z=zs.min(), mean_z=zs.mean(), median_z=zs.median(),
                     max_z=zs.max(), sd_z=zs.std(),
                     min_d=ds.min(), mean_d=ds.mean(), median_d=ds.median(),
                     max_d=ds.max(), sd_d=ds.std(),
                     rho_z=rz.correlation, p_z=rz.pvalue,
                     rho_d=rd.correlation, p_d=rd.pvalue,
                     auc_z=az, auc_d=ad, auc_se=ase,
                     z_vs_d=spearmanr(zs, ds).correlation)

            # Candidate-median centring. d has no fixed zero: it measures the shift against
            # the REEP5 neutral-knockout prediction, and that baseline carries a systematic
            # offset -- 76% of CD8 perturbations read d>0, 27% of CD4 ones do. Subtracting
            # the median of the LABELLED candidates puts the middle of a set that is roughly
            # half favourable and half unfavourable at zero, so the SIGN of d becomes
            # readable. Rank, rho and AUC are untouched: it is a constant shift.
            #
            # Caveat to carry when reporting: centring on the candidates and then scoring
            # sign accuracy on those same candidates is mildly circular. `shift_unlabelled`
            # is the same statistic over the perturbations with no expected direction and
            # lands within ~0.03-0.15 of it, so it is the non-circular check.
            cand_mask = gene.isin(w)
            shift_c = float(ds[cand_mask.values].median()) if cand_mask.any() else np.nan
            shift_u = float(ds[~cand_mask.values].median()) if (~cand_mask).any() else np.nan
            r.update(shift_candidate=shift_c, shift_unlabelled=shift_u)
            if np.isfinite(shift_c):
                cc_ = ds.loc[lab.index] - shift_c
                fav_pos = int((cc_[lab > 0] > 0).sum()); unf_neg = int((cc_[lab < 0] < 0).sum())
                r.update(sign_acc_centred=(fav_pos + unf_neg) / len(lab),
                         fav_pos_centred=fav_pos, unf_neg_centred=unf_neg)
                raw = ds.loc[lab.index]
                r["sign_acc_raw"] = (int((raw[lab > 0] > 0).sum())
                                     + int((raw[lab < 0] < 0).sum())) / len(lab)

            # numerator / denominator of d, from the per-cell panel scores
            npz = f"{sd}/per_cell_panel_scores_{g}.npz"
            if os.path.exists(npz):
                z = np.load(npz, allow_pickle=True)
                pan = [str(x) for x in z["panels"]]
                if S["fav"] in pan and S["unf"] in pan:
                    a, b = pan.index(S["fav"]), pan.index(S["unf"])
                    netp = z["scores"][:, :, a] - z["scores"][:, :, b]
                    netb = z["ctrl_reep5"][:, a] - z["ctrl_reep5"][:, b]
                    num = netp.mean(1) - netb.mean()
                    n1 = n2 = netp.shape[1]
                    sp = np.sqrt(((n1 - 1) * netp.var(1, ddof=1)
                                  + (n2 - 1) * netb.var(ddof=1)) / (n1 + n2 - 2))
                    r.update(sd_mean_shift=float(num.std()),
                             median_pooled_sd=float(np.median(sp)))

            # predicted panel means in expression units -- a check on the predictions, not the ranking
            pr = f"{sd}/LUAD_signature_scores_{g}_raw.csv"
            if os.path.exists(pr):
                raw = pd.read_csv(pr)
                cols = [c for c in (f"{S['fav']}_score", f"{S['unf']}_score") if c in raw.columns]
                if cols:
                    r.update(pred_lo=float(raw[cols].min().min()),
                             pred_hi=float(raw[cols].max().max()))
                sc = [c for c in raw.columns if c.endswith("_score")]
                if sc:
                    r["n_neg_panel"] = int((raw[sc] < 0).sum().sum())
            r["_zs"], r["_ds"] = zs, ds
            rows.append(r)

    t = pd.DataFrame(rows)

    # Cross-cell-class coherence: for each row, the MEDIAN Spearman of its ranking against
    # the same run's other cell classes. The decisive check on a high-rho row -- the cell
    # classes of one run are the same 544 predictions read out on different LUAD cells, so a
    # run with real signal ranks perturbations consistently across them (+0.9 and up is
    # typical). A single cell class that disagrees with its own run's others is reading that
    # cell class's noise, however good its rho against the expected direction looks.
    coh_z, coh_d = {}, {}
    for run, grp in t.groupby("run"):
        for i, row in grp.iterrows():
            oz, od = [], []
            for j, other in grp.iterrows():
                if i == j:
                    continue
                common = row["_zs"].index.intersection(other["_zs"].index)
                if len(common) < 10:
                    continue
                oz.append(spearmanr(row["_zs"].loc[common], other["_zs"].loc[common]).correlation)
                od.append(spearmanr(row["_ds"].loc[common], other["_ds"].loc[common]).correlation)
            coh_z[i] = float(np.median(oz)) if oz else np.nan
            coh_d[i] = float(np.median(od)) if od else np.nan
    t["coh_z"] = pd.Series(coh_z)
    t["coh_d"] = pd.Series(coh_d)
    t = t.drop(columns=["_zs", "_ds"])
    med_pool = t.median_pooled_sd.median() if "median_pooled_sd" in t else np.nan

    # Validity is an EXPLICIT list, not a threshold. Every run stays in the table and in the
    # rankings; the invalid ones are marked so a reader can see them and discount them.
    #
    # Why a list rather than a cut on sd_d or range: sd_d is continuous across the grid with
    # no gap to cut at, and the two failure modes sit at opposite ends of it, so no single
    # threshold separates both from the usable middle. The three runaway-spread runs were
    # chosen by inspecting the cohort whisker figures; they are the top three by net-d range
    # (48.4 / 35.0 / 32.8 against 21.9 for the next one), so the boundary is a judgement
    # call and stim8hr_scgenept_1e-4 sits just below it.
    INVALID = {
        # runaway spread: net d reaches +-12 to +-31, driven by a collapsed per-cell
        # denominator (pooled SD 0.003-0.006 vs a 0.015 cohort median), not by larger
        # predicted shifts -- the predicted EXPRESSION of these runs is in normal range.
        "stim8hr_1e-4":  "runaway spread (net d range 48.4)",
        "stim8hr_5e-5":  "runaway spread (net d range 35.0)",
        "stim48hr_1e-4": "runaway spread (net d range 32.8)",
        # pretrained: no differential prediction. sd(net d) ~0.001, every per-perturbation
        # AUC in 0.497-0.503. Reported only as the near-zero-range control, never as an
        # untrained baseline -- their predicted panel means are out of range too (scGPT
        # negative, scGenePT ~27 against an observed 0.3-2.0).
        **{f"{c}{a}_pretrained": "pretrained: no differential prediction (sd_d ~0.001)"
           # both screens' condition names -- CD8's are full/stim/nostim, and listing only
           # CD4's left the CD8 pretrained controls to be caught by the sd_d floor alone,
           # which is scaled to CD4 (CD8's pooled per-cell SD is ~10x larger).
           for c in ("rest", "stim8hr", "stim48hr", "full", "stim", "nostim")
           for a in ("", "_scgenept")},
    }
    # Row-level rule on top of the run-level list: any cell class whose net-d spread is at
    # or below 0.01 predicts nothing for that cell class and is invalid regardless of how
    # the rest of the run behaves. 0.01 sits an order of magnitude above the measured noise
    # floor (the pretrained runs and the flat scGenePT runs are all <= 0.0018) and well
    # below the 5th percentile of rows that do have spread (0.124), so nothing with a real
    # effect is caught by it.
    # A warning is not an invalidation: these rows stay valid and stay in the rankings, but
    # carry the same collapsed-denominator pattern as the three invalidated runs at a
    # milder degree (sd_d ~1.9-2.8 with a pooled per-cell SD of 0.004-0.006 against a 0.015
    # cohort median), so a reader should not take their effect sizes at face value.
    WARN = {
        "stim48hr_5e-5":         "wide spread from a collapsed denominator (sd_d up to 2.84, pooled ~0.005)",
        "stim8hr_scgenept_1e-4": "wide spread from a collapsed denominator (sd_d up to 2.80, pooled ~0.005)",
    }
    # The treg cell class cannot support this axis: the score is mem_eff minus exhaustion,
    # and neither panel describes what a regulatory T cell is doing, so a rho computed on
    # treg cells is not interpretable however well it behaves numerically. CD8 has no treg
    # class, so this is empty there.
    DEAD_CLASSES = S.get("dead_classes", [])

    # A run must agree with ITSELF across the core cell classes. They are the same 544
    # predictions read out on different LUAD cells, so a run with real signal gives a
    # similar rho on each. The threshold is 2 SE of rho (n=58 -> SE 0.132, so 0.26): the
    # measured spread is a median of 0.095 with a clean gap between 0.205 and 0.276, so the
    # cut falls in empty space rather than splitting a continuum.
    CORE = S.get("core", [])
    CORE_SPAN_MAX = 0.26

    SD_D_FLOOR = 0.01
    # core-class disagreement, computed before the row rules so it can be reported per run
    span = {}
    if CORE:
        cv = t[t.cell_class.isin(CORE)]
        for r, g in cv.groupby("run"):
            if len(g) < len(CORE):
                continue      # not all core classes scored yet; cannot judge
            span[r] = max(g.rho_z.max() - g.rho_z.min(), g.rho_d.max() - g.rho_d.min())
    t["core_span"] = t.run.map(span)
    incons = {r: (f"inconsistent across {'/'.join(CORE)} (rho span {v:.2f} > {CORE_SPAN_MAX})")
              for r, v in span.items() if v > CORE_SPAN_MAX}

    run_reason = t.run.map(INVALID).fillna("")
    run_reason = np.where(run_reason != "", run_reason, t.run.map(incons).fillna(""))
    run_reason = pd.Series(run_reason, index=t.index)
    dead = np.where(t.cell_class.isin(DEAD_CLASSES),
                    "cell class not interpretable for this axis", "")
    row_reason = np.where(t.sd_d <= SD_D_FLOOR,
                          f"no differential prediction (sd_d <= {SD_D_FLOOR})", "")
    # the run-level reason is the more specific one, so it wins where both apply
    t["invalid_reason"] = np.where(dead != "", dead,
                          np.where(run_reason != "", run_reason, row_reason))
    t["valid"] = t.invalid_reason == ""
    t["warning_reason"] = np.where(t.valid, t.run.map(WARN).fillna(""), "")
    t["warn"] = t.warning_reason != ""
    # the individual flags too, since they are not mutually exclusive and the verdict
    # reports only the first one that fires
    t["flag_bad_scale"] = ((t.get("n_neg_panel", 0) > 0) | (t.get("pred_hi", 0) > 6)).astype(int)
    t["flag_flat"] = (t.sd_d < 0.05).astype(int)
    t["flag_low_cell_var"] = (t.median_pooled_sd < 0.5 * med_pool).astype(int) \
        if "median_pooled_sd" in t else 0
    t["flag_incoherent"] = (t.coh_d < 0.5).astype(int)
    t["flag_metrics_disagree"] = (t.z_vs_d < 0.5).astype(int)
    # Ranks WITHIN each cell class, so the file is the ranked list as well as the data.
    # Two sets: over every row, and over the valid rows only (invalid rows get NA there),
    # because "3rd" means something different depending on whether the pretrained controls
    # are counted. Warned rows are ranked in both -- a warning is not an exclusion.
    for metric in ("rho_z", "rho_d", "auc_z"):
        t[f"rank_{metric}"] = (t.groupby("cell_class")[metric]
                               .rank(ascending=False, method="min").astype("Int64"))
        v = t[t.valid]
        t[f"rank_{metric}_valid"] = (v.groupby("cell_class")[metric]
                                     .rank(ascending=False, method="min")).astype("Int64")

    order = ["run", "condition", "arch", "lr", "cell_class",
             "n_perts", "n_cand",
             "min_z", "mean_z", "median_z", "max_z", "sd_z",
             "min_d", "mean_d", "median_d", "max_d", "sd_d",
             "sd_mean_shift", "median_pooled_sd",
             "rho_z", "p_z", "rho_d", "p_d", "auc_z", "auc_d", "auc_se",
             "z_vs_d", "coh_z", "coh_d", "pred_lo", "pred_hi", "n_neg_panel",
             "shift_candidate", "shift_unlabelled", "sign_acc_raw", "sign_acc_centred",
             "fav_pos_centred", "unf_neg_centred",
             "core_span", "valid", "invalid_reason", "warn", "warning_reason",
             "rank_rho_d_valid", "rank_rho_z_valid", "rank_auc_z_valid",
             "flag_bad_scale", "flag_flat", "flag_low_cell_var",
             "flag_incoherent", "flag_metrics_disagree"]
    t = t[[c for c in order if c in t.columns]]
    t = t.sort_values(["cell_class", "rank_rho_z_valid"])
    out = args.out or os.path.join(
        HERE, f"run_summary_{args.screen}{'' if args.weights == 'v2' else '_frozen'}.csv")
    t.to_csv(out, index=False, float_format="%.5f")
    print(f"{len(t)} rows ({t.run.nunique()} runs x {t.cell_class.nunique()} cell classes) -> {out}")
    print(f"weights: {args.weights}" + ("  (tiers assigned after seeing the rankings; "
          "rho is not out-of-sample, AUC/sign unaffected)" if args.weights == "v2" else ""))
    print(f"cohort median pooled per-cell SD = {med_pool:.5f} "
          f"(low_cell_var flags below {0.5 * med_pool:.5f})")
    print(f"\nmarked invalid: {int((~t.valid).sum())} of {len(t)} rows")
    for why, grp in t[~t.valid].groupby("invalid_reason"):
        print(f"  {len(grp):>3d} rows  {why}")
        print(f"            {', '.join(sorted(grp.run.unique()))}")
    print(f"valid: {int(t.valid.sum())} rows across {t[t.valid].run.nunique()} runs")
    if t.warn.any():
        print(f"  of which {int(t.warn.sum())} rows carry a warning (still ranked):")
        for why, grp in t[t.warn].groupby("warning_reason"):
            print(f"    {', '.join(sorted(grp.run.unique()))}: {why}")
    # "mixed" means SOME cell classes invalid and some valid -- not simply fewer rows than
    # the full set. A run still being written has only the cell classes scored so far, and
    # counting those as invalidated reported four in-progress runs as partially invalid.
    per = t.groupby("run").valid.agg(["sum", "count"])
    mixed = per[(per["sum"] > 0) & (per["sum"] < per["count"])]
    if len(mixed):
        print("  mixed runs (some cell classes invalid, some valid):")
        for r, row in mixed.iterrows():
            bad = sorted(t[(t.run == r) & (~t.valid)].cell_class)
            print(f"    {r:30s} {int(row['sum'])}/{int(row['count'])} valid; invalid: {', '.join(bad)}")
    incomplete = per[per["count"] < t.cell_class.nunique()]
    if len(incomplete):
        print(f"  incomplete runs (still being scored, not a validity problem): "
              f"{len(incomplete)}")
        for r, row in incomplete.iterrows():
            have = sorted(t[t.run == r].cell_class)
            print(f"    {r:30s} {int(row['count'])}/{t.cell_class.nunique()} cell classes written"
                  f"  ({', '.join(have)})")
    if args.top:
        cols = ["run", "cell_class", "sd_d", "median_pooled_sd", "rho_z", "p_z",
                "rho_d", "p_d", "auc_z", "z_vs_d", "valid"]
        print(f"\ntop {args.top} rows by rho_z:")
        print(t.sort_values("rho_z", ascending=False).head(args.top)[cols]
              .to_string(index=False, float_format=lambda v: f"{v:+.3f}"))


if __name__ == "__main__":
    main()
