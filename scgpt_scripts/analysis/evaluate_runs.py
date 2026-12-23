"""
Evaluate cd4_perturb fine-tuning runs and their downstream LUAD signature rankings.

A preflight plus six analyses, all read-only.

  0. SCRIPT PREFLIGHT
     The signature panels exist in three places that no import connects: preprocess (decides
     which genes survive HVG selection), predict (decides what is scored) and SIGS below
     (recomputes the scores here). Nothing fails loudly when they drift -- a panel gene that
     preprocess forgets to retain is simply skipped at scoring time, and the run still
     produces a full set of CSVs. This parses the pipeline scripts and refuses to trust the
     downstream numbers when the panels, the candidate list or SIGS disagree.

Six analyses over an existing results tree:

  1. LOG CURRENCY + DELTA METRICS
     `pearson_delta`, `pearson_delta_de`, `pearson_delta_top20_de_non_dropout` are computed
     by deeper_analysis()/non_dropout_analysis() in the finetune scripts but are only written
     to run.log -- never to *_test_metrics.json. run.log is APPENDED across job restarts, so
     this anchors on the logged compute_metrics dict whose pearson_de matches
     final_test_metrics.json and reads the block that follows it, then verifies that block is
     also the last one in the file.

  2. RANKING QUALITY SCORECARD
     Recomputes the mem/eff-minus-exhaustion net z-score from the per-gene CSVs, with and
     without leave-one-out signature scoring (excluding the perturbed gene from its own
     signature mean), and scores each run on circularity, known-biology direction and
     cross-run reproducibility.

  3. DIRECTION-OF-CHANGE ACCURACY
     Counts correct vs incorrect predicted direction for known positive/negative regulators.

  4. SHORTLIST
     Consensus ranking across chosen runs with an empirical p-value against the `external`
     (never-perturbed) genes. NOTE: that null has only ~250 members, so BH-FDR across ~500
     perturbations cannot reach significance. Replace with an expression-matched random
     gene-set null before treating the output as a discovery list.

     Do NOT screen candidates on n_external_better. The `external` split is not a null: it
     is whatever the screen did not target, so a genuinely novel driver sits in it by
     construction. In v1 its top entries included IGSF11 (VSIG3, the VISTA ligand) and
     SERPINB9 (granzyme B inhibitor) next to PTH2R and ROPN1L. Filter on pct_sd_allruns
     instead -- stability penalises noise without penalising novelty.

  5. WHICH RUNS GET EACH GENE RIGHT
     A gene x run matrix of OK/X against the expected knockout direction, plus a per-gene
     scGPT-vs-scGenePT comparison and the same broken down by functional gene class.
     Expected directions come from EXPECTED_DIRECTION, the single source of truth below.

  6. AXIS COMPARISON
     Analyses 2-5 all run on ONE contrast (--axis). The prediction script computes and plots
     four, but nothing downstream ever read the others. This compares two head to head:
     ranking agreement per run, direction accuracy on each, and how many genes each axis can
     actually score -- FOXP3 is AMB on the exhaustion axis but defensible on the Treg one,
     via AXIS_OVERRIDES.

Usage:
    python evaluate_runs.py                      # all non-scGenePT cd4_perturb runs
    python evaluate_runs.py --pattern 'cd4_perturb/scgpt/scgenept/cd4_perturb_*'
    python evaluate_runs.py --shortlist-runs rest_1e-05 rest_5e-06
    python evaluate_runs.py --axis mem_eff_minus_treg
    python evaluate_runs.py --compare-axes mem_eff_minus_exhaust naive_cm_minus_exhaust

Pretrained baselines appear as runs with lr "pretrained", so they sort and group alongside
the fine-tuned ones in every analysis without special handling.
"""
import os
import argparse, ast, glob, json, os, pickle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, binomtest, fisher_exact

RESULTS_DIR = "" + os.environ.get("PROJECT_ROOT", ".") + "/results"
# No trailing "_" before the wildcard: the pretrained baseline directories end at
# "..._pretrained_perturbation_results" with no learning rate, and a trailing "_*"
# would skip them silently. parse_run() reports their lr as "pretrained".
DEFAULT_PATTERN = "cd4_perturb/scgpt/*/cd4_perturb_*perturbation_results*"
DELTA_KEYS = ["pearson_delta", "pearson_delta_de",
              "pearson_delta_top20_de_non_dropout", "pearson_top20_de_non_dropout"]

# Signature panels -- must match perturbation_predict_cd4_perturb.py
SIGS = {
    "cyto":     ["PRF1", "GNLY", "NKG7", "GZMB", "GZMA", "GZMH", "CST7", "CTSW", "IFNG"],
    "mem_eff":  ["IL7R", "CXCR3", "TBX21", "IFNG", "TNF", "CCL3", "CCL4", "GZMK", "CD40LG"],
    "exhaust":  ["PDCD1", "CXCL13", "TOX", "CTLA4", "TIGIT", "HAVCR2", "LAG3", "ENTPD1",
                 "TNFRSF9", "RGS1", "RGS2", "DUSP4", "BTLA", "CD200", "IL21"],
    "naive_cm": ["CCR7", "TCF7", "LEF1", "SELL", "IL7R", "LTB"],
    "treg":     ["FOXP3", "IL2RA", "CTLA4", "IKZF2", "TNFRSF18", "TIGIT"],
}
SIG_ALL = set().union(*SIGS.values())

# Single source of truth for what a knockout is expected to do on the
# mem/eff-minus-exhaustion axis.  gene -> (direction, class, confidence)
#   FAV  KO should move toward memory/effector      -> correct if percentile < 50
#   UNF  KO should move toward exhaustion / loss    -> correct if percentile > 50
#   AMB  no defensible single direction on this axis -> reported, never scored
# Class is the functional grouping; it is what exposed the scGPT-vs-scGenePT crossover
# (scGenePT better on exhaustion-associated genes, scGPT better on required-for-function).
EXPECTED_DIRECTION = {
    # --- surface checkpoints / exhaustion receptors -- KO favourable ---
    "PDCD1":  ("FAV", "checkpoint", "high"),   "CTLA4": ("FAV", "checkpoint", "high"),
    "LAG3":   ("FAV", "checkpoint", "high"),   "TIGIT": ("FAV", "checkpoint", "high"),
    "HAVCR2": ("FAV", "checkpoint", "high"),   "ENTPD1": ("FAV", "checkpoint", "med"),
    # --- exhaustion transcription factors ---
    "TOX":   ("FAV", "exhaustion_tf", "high"), "TOX2":  ("FAV", "exhaustion_tf", "low"),
    "NR4A1": ("FAV", "exhaustion_tf", "high"), "NR4A2": ("FAV", "exhaustion_tf", "high"),
    "NR4A3": ("FAV", "exhaustion_tf", "high"),
    # --- signalling / cytokine brakes ---
    "SOCS1": ("FAV", "brake", "high"),  "PTPN2": ("FAV", "brake", "high"),
    "PTPN22": ("FAV", "brake", "high"), "DGKZ":  ("FAV", "brake", "high"),
    "DGKA":  ("FAV", "brake", "high"),  "CBLB":  ("FAV", "brake", "high"),
    "RASA2": ("FAV", "brake", "high"),  "TNFAIP3": ("FAV", "brake", "high"),
    "UBASH3A": ("FAV", "brake", "high"), "ZC3H12A": ("FAV", "brake", "high"),
    "TCEB2": ("FAV", "brake", "high"),  "ELOB":  ("FAV", "brake", "high"),
    "CUL5":  ("FAV", "brake", "high"),  "MEF2D": ("FAV", "brake", "med"),
    "CD5":   ("FAV", "brake", "low"),   # direction genuinely contested in CD4s
    # --- chromatin / transcriptional regulators ---
    "TET2":  ("FAV", "chromatin", "high"), "SUV39H1": ("FAV", "chromatin", "med"),
    "ARID1A": ("FAV", "chromatin", "low"), "MED12": ("FAV", "chromatin", "med"),
    "RNF20": ("FAV", "chromatin", "med"),  "FLI1":  ("FAV", "chromatin", "med"),
    "TMEM222": ("FAV", "chromatin", "med"),
    # --- required for TCR signalling / costim / NF-kB / cytokine / memory -- KO unfavourable ---
    "LCP2": ("UNF", "required", "high"), "ZAP70": ("UNF", "required", "high"),
    "LAT":  ("UNF", "required", "high"), "LCK":   ("UNF", "required", "high"),
    "VAV1": ("UNF", "required", "high"), "RHOH":  ("UNF", "required", "high"),
    "ITK":  ("UNF", "required", "high"), "PLCG1": ("UNF", "required", "high"),
    "GRAP2": ("UNF", "required", "high"), "CD247": ("UNF", "required", "high"),
    "CD28": ("UNF", "required", "high"), "ICOS":  ("UNF", "required", "high"),
    "CARD11": ("UNF", "required", "high"), "BCL10": ("UNF", "required", "high"),
    "MALT1": ("UNF", "required", "high"), "RELA":  ("UNF", "required", "high"),
    "IL2RB": ("UNF", "required", "high"), "IL2RG": ("UNF", "required", "high"),
    "JAK1": ("UNF", "required", "high"), "JAK3":  ("UNF", "required", "high"),
    "STAT5B": ("UNF", "required", "high"), "TCF7": ("UNF", "required", "high"),
    "MYB":  ("UNF", "required", "high"), "TBX21": ("UNF", "required", "high"),
    "BATF": ("UNF", "required", "med"),  "BCL6":  ("UNF", "required", "med"),
    # --- no defensible direction on THIS axis (FOXP3 belongs on mem_eff-vs-treg) ---
    "FOXP3": ("AMB", "lineage_tf", ""), "PRDM1": ("AMB", "lineage_tf", ""),
    "IRF4":  ("AMB", "lineage_tf", ""),
}

# EXPECTED_DIRECTION above is written for the mem/eff-minus-exhaustion axis. A few genes have
# a different -- or newly defensible -- direction on another contrast; those go here.
AXIS_OVERRIDES = {
    "mem_eff_minus_treg": {
        # Knocking out the Treg master TF collapses Treg identity, lowering the treg arm of
        # the contrast and so RAISING mem_eff - treg. On the exhaustion axis the same
        # knockout has no defensible direction, which is why it is AMB by default.
        "FOXP3": ("FAV", "lineage_tf", "high"),
        # GATA3 is required for Treg fitness as well as Th2; still not defensible either way.
    },
    "naive_cm_minus_treg": {
        "FOXP3": ("FAV", "lineage_tf", "high"),
    },
}


def expected_for(axis):
    """
    Expected-direction table for one axis: the default table plus any axis overrides.
    """
    table = dict(EXPECTED_DIRECTION)
    table.update(AXIS_OVERRIDES.get(axis, {}))
    return table


NEG_REGULATORS = [g for g, (d, _, _) in EXPECTED_DIRECTION.items() if d == "FAV"]
POS_REGULATORS = [g for g, (d, _, _) in EXPECTED_DIRECTION.items() if d == "UNF"]

AXES = {
    "mem_eff_minus_exhaust":  ("mem_eff", "exhaust"),
    "cyto_minus_exhaust":     ("cyto", "exhaust"),
    "naive_cm_minus_exhaust": ("naive_cm", "exhaust"),
    "mem_eff_minus_treg":     ("mem_eff", "treg"),
}


def run_name(path):
    return os.path.basename(path).replace("cd4_perturb_", "").replace("_perturbation_results", "")


def parse_run(name):
    """
    'rest_scgenept_1e-05' -> ('scgenept', 'rest', '1e-05').
    """
    parts = name.split("_")
    lr = parts[-1]
    # v1 directories were named from Python's float repr ("1e-05", "0.0001"); v2 uses the
    # string as typed on the command line ("1e-5", "1e-4"). Canonicalise so the same learning
    # rate groups together across both, otherwise a groupby would split 1e-5 from 1e-05. The
    # untouched directory name is still available in the `run` column. "pretrained" is not a
    # number and passes through unchanged.
    try:
        lr = f"{float(lr):g}"
    except ValueError:
        pass
    model = "scgenept" if "scgenept" in parts else "scgpt"
    cond = "_".join(p for p in parts[:-1] if p != "scgenept")
    return model, cond, lr


def discover(pattern, require_scoring=True):
    out = []
    for d in sorted(glob.glob(os.path.join(RESULTS_DIR, pattern))):
        if "SMOKETEST" in d:
            continue
        if require_scoring and not os.path.isdir(f"{d}/CD4_LUAD/signature_pert_results/gene_scores_all"):
            continue
        out.append(d)
    return out


# ---------------------------------------------------------------- 1. delta metrics
def extract_delta_metrics(paths):
    rows = []
    for p in paths:
        log, fm = f"{p}/run.log", f"{p}/metrics/final_test_metrics.json"
        if not (os.path.exists(log) and os.path.exists(fm)):
            continue
        final_pde = json.load(open(fm))["pearson_de"]
        lines = open(log, errors="replace").read().split("\n")
        # compute_metrics logs its dict as "{'mse': ..., 'pearson_de': 0.7759}"; take the
        # value after the last key so a run can be matched to its final_test_metrics.json.
        anchors = []
        for i, l in enumerate(lines):
            if "{'mse':" not in l or "'pearson_de':" not in l:
                continue
            try:
                anchors.append((i, float(l.rsplit("'pearson_de':", 1)[1].strip().rstrip("}"))))
            except ValueError:
                pass
        if not anchors:
            continue
        matching = [i for i, v in anchors if abs(v - final_pde) < 1e-9]
        start = matching[-1] if matching else anchors[-1][0]

        # then the deeper-analysis lines, "...testing: test_unseen_single_<metric>: <value>"
        marker = "testing: test_unseen_single_"
        vals = {}
        for l in lines[start:start + 400]:
            if marker not in l:
                continue
            key, sep, value = l.split(marker, 1)[1].partition(": ")
            if sep and key in DELTA_KEYS:
                try:
                    vals[key] = float(value)
                except ValueError:
                    pass
        model, cond, lr = parse_run(run_name(p))
        rows.append(dict(run=run_name(p), model=model, cond=cond, lr=lr, pearson_de=final_pde,
                         n_log_blocks=len(anchors), n_matching=len(matching),
                         used_last_block=bool(matching and matching[-1] == anchors[-1][0]),
                         **vals))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- shared: prediction matrix
def load_pred_matrices(paths, cache):
    mats = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    for p in paths:
        key = run_name(p)
        if key in mats:
            continue
        files = glob.glob(f"{p}/CD4_LUAD/signature_pert_results/gene_scores_all/*_gene_scores.csv")
        if len(files) < 50:
            continue
        d = {}
        for f in files:
            pk = os.path.basename(f).replace("_gene_scores.csv", "").replace("+ctrl", "")
            s = pd.read_csv(f, usecols=["gene", "pred_mean"])
            d[pk] = dict(zip(s.gene, s.pred_mean))
        mats[key] = pd.DataFrame(d).T
        print(f"  loaded {key}: {mats[key].shape}", flush=True)
    pickle.dump(mats, open(cache, "wb"))
    return mats


def signature_z(M, leave_one_out=True):
    """
    Gene-wise z across perturbations, then per-signature means.
    """
    Z = (M - M.mean(axis=0)) / (M.std(axis=0) + 1e-9)
    out = {}
    for k, genes in SIGS.items():
        cols = [g for g in set(genes) if g in Z.columns]
        out[k] = pd.Series({
            p: Z.loc[p, [g for g in cols if not (leave_one_out and g == p)]].mean()
            for p in Z.index})
    return out


def net_scores(M, leave_one_out=True):
    sz = signature_z(M, leave_one_out)
    return {ax: sz[a] - sz[b] for ax, (a, b) in AXES.items()}


def splits_for(path):
    f = f"{path}/CD4_LUAD/signature_pert_results/LUAD_signature_scores_all_zscore.csv"
    if not os.path.exists(f):
        return {}
    d = pd.read_csv(f)
    return dict(zip(d.perturbation.str.replace("+ctrl", "", regex=False), d.split))


# ---------------------------------------------------------------- 2. scorecard
def scorecard(mats, axis="mem_eff_minus_exhaust"):
    rows, cache = [], {}
    for mode in ("asis", "loo"):
        cache[mode] = {k: net_scores(M, mode == "loo")[axis]
                       for k, M in mats.items()}
    for mode in ("asis", "loo"):
        for k, s in cache[mode].items():
            pct = s.rank(ascending=False, pct=True) * 100
            exh_only = [g for g in set(SIGS["exhaust"]) - set(SIGS["mem_eff"]) - set(SIGS["cyto"])
                        if g in pct.index]
            neg = [g for g in NEG_REGULATORS if g in pct.index]
            pos = [g for g in POS_REGULATORS if g in pct.index]
            model, cond, lr = parse_run(k)
            rows.append(dict(mode=mode, run=k, model=model, cond=cond, lr=lr,
                             circ_exh_median_pct=np.median(pct[exh_only]) if exh_only else np.nan,
                             neg_median_pct=np.median(pct[neg]) if len(neg) >= 3 else np.nan,
                             pos_median_pct=np.median(pct[pos]) if len(pos) >= 3 else np.nan,
                             bio_gap=(np.median(pct[pos]) - np.median(pct[neg]))
                             if (len(neg) >= 3 and len(pos) >= 3) else np.nan))
    Q = pd.DataFrame(rows)
    for mode in ("asis", "loo"):
        for (mdl, cond) in Q[Q["mode"] == mode][["model", "cond"]].drop_duplicates().itertuples(index=False):
            ks = [k for k in cache[mode] if parse_run(k)[:2] == (mdl, cond)]
            S = pd.DataFrame({k: cache[mode][k] for k in ks}).dropna()
            for k in ks:
                rho = np.median([spearmanr(S[k], S[o]).statistic for o in ks if o != k]) if len(ks) > 1 else np.nan
                Q.loc[(Q["mode"] == mode) & (Q.run == k), "repro"] = rho
    return Q, cache


# ---------------------------------------------------------------- 3. direction accuracy
def direction_accuracy(mats, axis="mem_eff_minus_exhaust"):
    EXP = expected_for(axis)
    neg_all = [g for g, (d, _, _) in EXP.items() if d == "FAV"]
    pos_all = [g for g, (d, _, _) in EXP.items() if d == "UNF"]
    rows, detail = [], {}
    for run, M in sorted(mats.items()):
        pct = net_scores(M, True)[axis].rank(ascending=False, pct=True) * 100
        neg = [g for g in neg_all if g in pct.index]
        pos = [g for g in pos_all if g in pct.index]
        nc = sum(pct[g] < 50 for g in neg)
        pc = sum(pct[g] > 50 for g in pos)
        tc, tw = nc + pc, (len(neg) - nc) + (len(pos) - pc)
        model, cond, lr = parse_run(run)
        rows.append(dict(run=run, model=model, cond=cond, lr=lr,
                         neg_n=len(neg), neg_correct=nc, neg_wrong=len(neg) - nc,
                         pos_n=len(pos), pos_correct=pc, pos_wrong=len(pos) - pc,
                         total_correct=tc, total_wrong=tw,
                         pct_correct=round(100 * tc / (tc + tw), 1),
                         binom_p=round(binomtest(tc, tc + tw, 0.5, alternative="greater").pvalue, 4)))
        detail[run] = {g: ("neg", pct[g], pct[g] < 50) for g in neg}
        detail[run].update({g: ("pos", pct[g], pct[g] > 50) for g in pos})
    return pd.DataFrame(rows), detail


def pooled(T, by):
    g = T.groupby(by)[["neg_correct", "neg_wrong", "pos_correct", "pos_wrong",
                       "total_correct", "total_wrong"]].sum()
    g["pct_correct"] = (100 * g.total_correct / (g.total_correct + g.total_wrong)).round(1)
    g["binom_p"] = [round(binomtest(int(r.total_correct),
                                    int(r.total_correct + r.total_wrong), 0.5,
                                    alternative="greater").pvalue, 5) for _, r in g.iterrows()]
    return g


def per_gene(detail):
    genes = sorted({g for d in detail.values() for g in d})
    rows = []
    for gene in genes:
        hits = [(d[gene][2], d[gene][1]) for d in detail.values() if gene in d]
        klass = [d[gene][0] for d in detail.values() if gene in d][0]
        rows.append(dict(gene=gene, klass=klass, n_runs=len(hits),
                         n_correct=sum(h[0] for h in hits),
                         median_pct=round(float(np.median([h[1] for h in hits])), 1)))
    R = pd.DataFrame(rows)
    R["frac"] = (R.n_correct / R.n_runs).round(2)
    return R.sort_values(["klass", "n_correct"], ascending=[True, False])


# ---------------------------------------------------------------- 5. per-gene, per-run
def gene_run_matrix(mats, axis="mem_eff_minus_exhaust"):
    """
    Which specific runs get each gene's direction right.

    One row per gene, one column per run, "OK" / "X" / "" (gene absent from that run's
    perturbation set). AMB genes are reported with their percentile but never scored, since
    they have no defensible expected direction on this axis.
    """
    pcts = {run: net_scores(M, True)[axis].rank(ascending=False, pct=True) * 100
            for run, M in mats.items()}
    runs = sorted(pcts, key=lambda r: (parse_run(r)[0], parse_run(r)[1], parse_run(r)[2]))
    rows = []
    for gene, (direction, klass, conf) in expected_for(axis).items():
        if not any(gene in pcts[r].index for r in runs):
            continue
        row = {"gene": gene, "expected": direction, "cls": klass, "conf": conf}
        n_ok = n_tot = 0
        for r in runs:
            if gene not in pcts[r].index:
                row[r] = ""
                continue
            p = pcts[r][gene]
            row[f"{r}__pct"] = round(p, 1)
            if direction == "AMB":
                row[r] = "-"
            else:
                ok = (p < 50) if direction == "FAV" else (p > 50)
                row[r] = "OK" if ok else "X"
                n_ok += ok
                n_tot += 1
        row["n_correct"], row["n_scored"] = n_ok, n_tot
        row["frac"] = round(n_ok / n_tot, 2) if n_tot else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    verdict_cols = ["gene", "expected", "cls", "conf"] + runs + ["n_correct", "n_scored", "frac"]
    pct_cols = ["gene"] + [f"{r}__pct" for r in runs if f"{r}__pct" in df.columns]
    return df[verdict_cols].sort_values(["expected", "cls", "frac"],
                                        ascending=[True, True, False]), df[pct_cols]


def gene_model_comparison(mats, axis="mem_eff_minus_exhaust"):
    """
    Per gene: scGPT vs scGenePT correct counts, with a Fisher test on the difference.
    """
    pcts = {run: net_scores(M, True)[axis].rank(ascending=False, pct=True) * 100
            for run, M in mats.items()}
    rows = []
    for gene, (direction, klass, conf) in expected_for(axis).items():
        if direction == "AMB":
            continue
        counts = {}
        for mdl in ("scgpt", "scgenept"):
            rs = [r for r in pcts if parse_run(r)[0] == mdl and gene in pcts[r].index]
            if not rs:
                counts[mdl] = (0, 0)
                continue
            v = np.array([pcts[r][gene] for r in rs])
            ok = (v < 50) if direction == "FAV" else (v > 50)
            counts[mdl] = (int(ok.sum()), len(v))
        (a, na), (b, nb) = counts["scgpt"], counts["scgenept"]
        if na == 0 and nb == 0:
            continue
        p = fisher_exact([[a, na - a], [b, nb - b]])[1] if na and nb else np.nan
        rows.append(dict(gene=gene, cls=klass, conf=conf, expected=direction,
                         scGPT=f"{a}/{na}", scGenePT=f"{b}/{nb}", diff=a - b,
                         combined=f"{a + b}/{na + nb}",
                         combined_frac=round((a + b) / (na + nb), 2) if (na + nb) else np.nan,
                         fisher_p=round(p, 4) if p == p else np.nan))
    return pd.DataFrame(rows).sort_values("diff", ascending=False)


def class_model_comparison(mats, axis="mem_eff_minus_exhaust"):
    """
    Correct-direction rate by functional gene class and model.
    """
    pcts = {run: net_scores(M, True)[axis].rank(ascending=False, pct=True) * 100
            for run, M in mats.items()}
    tally = {}
    for gene, (direction, klass, _) in expected_for(axis).items():
        if direction == "AMB":
            continue
        for run in pcts:
            if gene not in pcts[run].index:
                continue
            mdl = parse_run(run)[0]
            p = pcts[run][gene]
            ok = (p < 50) if direction == "FAV" else (p > 50)
            c, n = tally.get((klass, mdl), (0, 0))
            tally[(klass, mdl)] = (c + int(ok), n + 1)
    rows = []
    for klass in sorted({k for k, _ in tally}):
        a, na = tally.get((klass, "scgpt"), (0, 0))
        b, nb = tally.get((klass, "scgenept"), (0, 0))
        p = fisher_exact([[a, na - a], [b, nb - b]])[1] if na and nb else np.nan
        rows.append(dict(cls=klass,
                         scGPT=f"{a}/{na}" + (f" ({100*a/na:.0f}%)" if na else ""),
                         scGenePT=f"{b}/{nb}" + (f" ({100*b/nb:.0f}%)" if nb else ""),
                         diff_pts=round(100 * a / na - 100 * b / nb, 1) if na and nb else np.nan,
                         fisher_p=round(p, 4) if p == p else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. shortlist
def shortlist(mats, paths, runs, top_pct=10, min_axes=3, axis="mem_eff_minus_exhaust"):
    splits = splits_for([p for p in paths if run_name(p) == runs[0]][0])
    per = {r: net_scores(mats[r], True) for r in runs}
    res = {}
    for ax in AXES:
        df = pd.DataFrame({r: per[r][ax] for r in runs}).dropna()
        df["consensus"] = df.mean(axis=1)
        df["split"] = [splits.get(g, "?") for g in df.index]
        null = df.loc[df.split == "external", "consensus"].values
        # Descriptive background check: how many of the ~250 never-perturbed genes outscore
        # this one. A plain count, no inference -- it answers "would I have picked this gene
        # over a random one?" without needing the null to be calibrated. Worth reading even
        # when the FDR column is uninformative, which it is at this null size.
        df["n_external_better"] = [int((null >= v).sum()) for v in df.consensus]
        df["n_external"] = len(null)
        df["p_emp"] = [(1 + (null >= v).sum()) / (1 + len(null)) for v in df.consensus]
        o = df.sort_values("p_emp"); m = len(o)
        o["fdr"] = np.minimum.accumulate((o.p_emp.values * m / np.arange(1, m + 1))[::-1])[::-1]
        df["fdr"] = o["fdr"]
        df["pct"] = df.consensus.rank(ascending=False, pct=True) * 100
        res[ax] = df
    main = res[axis]
    cand = main[[g not in SIG_ALL for g in main.index]].copy()
    for ax in AXES:
        cand[f"pct_{ax}"] = res[ax]["pct"].reindex(cand.index).round(0)
    cand["n_axes_favourable"] = (cand[[c for c in cand.columns if c.startswith("pct_")]] < 50).sum(axis=1)

    # Cross-run stability over EVERY run available, not just the consensus runs.
    #
    # This is the filter to lean on, not n_external_better. The `external` split is not a
    # null: it is whatever the screen happened not to target, so a genuinely novel driver
    # will sit in it by construction. Among the v1 top hits it contained IGSF11 (VSIG3, the
    # VISTA ligand) and SERPINB9 (granzyme B inhibitor) next to PTH2R and ROPN1L. Screening
    # on external-ness discards the first two to remove the last two.
    #
    # Stability separates them without any assumption about which genes are interesting: a
    # real effect should rank consistently, noise should not. Every v1 external hit swung
    # 25-36 percentile points across runs, SERPINB9 from 0.2 to 99.4.
    all_pct = pd.DataFrame({r: net_scores(M, True)[axis].rank(ascending=False, pct=True) * 100
                            for r, M in mats.items()})
    common = cand.index.intersection(all_pct.index)
    cand["pct_mean_allruns"] = all_pct.loc[common].mean(axis=1).round(1)
    cand["pct_sd_allruns"] = all_pct.loc[common].std(axis=1).round(1)
    cand["pct_worst_allruns"] = all_pct.loc[common].max(axis=1).round(1)
    cand["n_runs"] = all_pct.loc[common].notna().sum(axis=1)

    sel = cand[(cand.pct <= top_pct) & (cand.n_axes_favourable >= min_axes)]
    return res, sel.sort_values("consensus", ascending=False)


def external_contamination(res, axis="mem_eff_minus_exhaust", tops=(20, 50, 100)):
    """
    How much of the top of the ranking is made of never-perturbed genes.

    Descriptive only: no p-values, nothing to correct, and NOT a quality score. A high
    external fraction has two possible causes that this function cannot separate -- the
    model producing inflated predictions for genes it never saw perturbed, or real novel
    drivers, which are un-perturbed by definition. In v1 the top 20 was 55% external against
    a 48.5% background, and it contained both (IGSF11, SERPINB9 vs PTH2R, ROPN1L).

    Use it to see how deep you have to go before the list stops looking like the background,
    not to decide whether a particular gene is real. For that, read pct_sd_allruns.
    """
    df = res[axis]
    background = (df.split == "external").mean() * 100
    rows = []
    for n in tops:
        top = df.nlargest(n, "consensus")
        ext = (top.split == "external").mean() * 100
        rows.append(dict(top_n=n,
                         pct_external=round(ext, 1),
                         background_pct=round(background, 1),
                         enrichment=round(ext / background, 2) if background else np.nan,
                         at_or_above_background=bool(ext >= background)))
    return pd.DataFrame(rows)


def axis_comparison(mats, axes=("mem_eff_minus_exhaust", "mem_eff_minus_treg")):
    """
    Do two contrasts rank the same genes, and does one recover known biology better?

    Both axes are computed and plotted by the prediction script, but every other analysis
    here reads only one of them. This compares them head to head:
      - agreement: Spearman + top-20 overlap between the two rankings, per run
      - biology:   direction accuracy on each, using that axis's expected-direction table
      - coverage:  how many genes each axis can actually score (FOXP3 is AMB on the
                   exhaustion axis but defensible on the Treg one)
    """
    a1, a2 = axes
    agree, acc = [], []
    for run, M in sorted(mats.items()):
        ns = net_scores(M, True)
        s1, s2 = ns[a1].dropna(), ns[a2].dropna()
        i = s1.index.intersection(s2.index)
        t1, t2 = set(s1[i].nlargest(20).index), set(s2[i].nlargest(20).index)
        agree.append(dict(run=run, model=parse_run(run)[0], cond=parse_run(run)[1],
                          n=len(i), rho=round(spearmanr(s1[i], s2[i]).statistic, 3),
                          top20_overlap=len(t1 & t2)))
        for ax in axes:
            EXP = expected_for(ax)
            pct = ns[ax].rank(ascending=False, pct=True) * 100
            c = w = 0
            for g, (d, _, _) in EXP.items():
                if d == "AMB" or g not in pct.index:
                    continue
                ok = (pct[g] < 50) if d == "FAV" else (pct[g] > 50)
                c += ok; w += not ok
            acc.append(dict(run=run, axis=ax, correct=c, wrong=w, n_scored=c + w,
                            pct_correct=round(100 * c / (c + w), 1) if c + w else np.nan))
    A, B = pd.DataFrame(agree), pd.DataFrame(acc)
    pooled_acc = B.groupby("axis")[["correct", "wrong"]].sum()
    pooled_acc["pct_correct"] = (100 * pooled_acc.correct /
                                 (pooled_acc.correct + pooled_acc.wrong)).round(1)
    pooled_acc["binom_p"] = [round(binomtest(int(r.correct), int(r.correct + r.wrong), 0.5,
                                             alternative="greater").pvalue, 5)
                             for _, r in pooled_acc.iterrows()]
    return A, B, pooled_acc



# Which pipeline scripts define the panels, per dataset. The preflight picks a set from the
# discovery pattern, so --pattern 'GSE119450_*' checks the CD8 scripts without a second flag.
SCRIPTS_ROOT = "" + os.environ.get("PROJECT_ROOT", ".") + "/scripts"
SCRIPT_SETS = {
    "cd4_perturb": {
        "preprocess": f"{SCRIPTS_ROOT}/cd4_perturb_scripts/data_prep/preprocess_cd4_perturb.py",
        "predict": f"{SCRIPTS_ROOT}/cd4_perturb_scripts/perturbation_predict/"
                   "perturbation_predict_cd4_perturb.py",
        "finetune": f"{SCRIPTS_ROOT}/cd4_perturb_scripts/perturbation_finetune/"
                    "perturbation_finetune_cd4_perturb.py",
    },
    "GSE119450": {
        "preprocess": f"{SCRIPTS_ROOT}/GSE119450_scripts/preprocess_GSE119450.py",
        "predict": f"{SCRIPTS_ROOT}/GSE119450_scripts/perturbation_predict/"
                   "perturbation_predict_GSE119450.py",
        "finetune": f"{SCRIPTS_ROOT}/GSE119450_scripts/perturbation_finetune/"
                    "perturbation_finetune_GSE119450.py",
    },
}
# SIGS key -> variable name in the pipeline scripts. CD8 defines no mem_eff or treg panel,
# so absent names are skipped rather than reported missing.
SIG_VARNAME = {"cyto": "cytotoxicity_signature", "mem_eff": "mem_eff_signature",
               "exhaust": "exhaustion_signature", "naive_cm": "naive_cm_signature",
               "treg": "treg_signature"}


def gene_lists(path):
    """
    Every module-level assignment of a plain list of strings, by variable name.

    Reads the source rather than importing it: these scripts parse command-line arguments
    and load torch at import time. Only the first binding of a name is kept, so a later
    conditional rebinding cannot mask the definition being checked.
    """
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    out = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            continue
        try:
            value = ast.literal_eval(node.value)
        except Exception:
            continue
        if isinstance(value, list) and value and all(isinstance(g, str) for g in value):
            out.setdefault(node.targets[0].id, value)
    return out


def preflight(dataset):
    """
    Check the gene lists agree across the pipeline scripts and with SIGS.

    Returns a list of problem strings, empty when everything lines up. Missing scripts are
    reported and skipped: the CD8 predict script is still being ported, and a partial check
    is worth more than none.
    """
    scripts = SCRIPT_SETS.get(dataset)
    if scripts is None:
        return [f"no script set registered for dataset {dataset!r}"]

    problems, parsed = [], {}
    for label, path in scripts.items():
        if not os.path.isfile(path):
            problems.append(f"{label}: script not found at {path}")
            continue
        try:
            parsed[label] = gene_lists(path)
        except SyntaxError as exc:
            problems.append(f"{label}: does not parse ({exc})")
    if not parsed:
        return problems

    # (a) a panel defined in more than one script must be identical in each
    everywhere = sorted({name for lists in parsed.values() for name in lists
                         if name.endswith("_signature") or name in
                         ("PRIORITY_GENES", "candidate_genes")})
    for name in everywhere:
        seen = {label: lists[name] for label, lists in parsed.items() if name in lists}
        if len(seen) < 2:
            continue
        if len({tuple(v) for v in seen.values()}) > 1:
            sizes = ", ".join(f"{lab}={len(v)}" for lab, v in sorted(seen.items()))
            union = set().union(*(set(v) for v in seen.values()))
            common = set.intersection(*(set(v) for v in seen.values()))
            problems.append(f"{name} differs between {sorted(seen)} ({sizes}); "
                            f"not shared: {sorted(union - common)}")

    pre, pred = parsed.get("preprocess", {}), parsed.get("predict", {})

    # (b) predict scores genes preprocess never promised to keep
    if "candidate_genes" in pred and "PRIORITY_GENES" in pre:
        dropped = [g for g in pred["candidate_genes"] if g not in set(pre["PRIORITY_GENES"])]
        if dropped:
            problems.append(f"candidate_genes not in PRIORITY_GENES, so preprocess will not "
                            f"protect them from HVG selection: {sorted(dropped)}")

    # (c) the union each script builds its retention / scoring on
    def union(lists):
        return set().union(*(set(v) for name, v in lists.items()
                             if name.endswith("_signature"))) if lists else set()
    if pre and pred:
        only_pred, only_pre = union(pred) - union(pre), union(pre) - union(pred)
        if only_pred:
            problems.append(f"scored by predict but not retained by preprocess: "
                            f"{sorted(only_pred)}")
        if only_pre:
            # Not a defect. Retaining a gene only protects it from HVG selection, so a panel
            # that preprocess keeps and predict does not score costs nothing and leaves the
            # gene available if that panel is scored later. The reverse is the real bug.
            print(f"  note: retained by preprocess, not scored by predict "
                  f"({len(only_pre)} genes): {sorted(only_pre)}")

    # (d) SIGS in this file is a further copy, and it is the one the numbers below come from
    for key, panel in SIGS.items():
        varname = SIG_VARNAME.get(key)
        if varname is None or varname not in pred:
            continue
        if list(panel) != list(pred[varname]):
            extra, missing = set(panel) - set(pred[varname]), set(pred[varname]) - set(panel)
            problems.append(f"SIGS[{key!r}] does not match predict.{varname}"
                            + (f"; only here: {sorted(extra)}" if extra else "")
                            + (f"; only in predict: {sorted(missing)}" if missing else ""))

    for label in ("preprocess", "predict"):
        lists = parsed.get(label, {})
        counts = ", ".join(f"{n.replace('_signature', '')}={len(v)}"
                           for n, v in sorted(lists.items()) if n.endswith("_signature"))
        sizes = [f"{label:11s} {counts}"]
        for name in ("PRIORITY_GENES", "candidate_genes"):
            if name in lists:
                sizes.append(f"{name}={len(lists[name])}")
        print("  " + "  ".join(sizes))
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default=DEFAULT_PATTERN)
    ap.add_argument("--exclude", default="",
                    help="substring to drop from discovered runs, e.g. 'scgenept'; "
                         "default keeps every run")
    ap.add_argument("--outdir", default="" + os.environ.get("PROJECT_ROOT", ".") + "/results/cd4_perturb/analysis/scgpt/rankings")
    ap.add_argument("--cache", default="" + os.environ.get("PROJECT_ROOT", ".") + "/results/cd4_perturb/analysis/scgpt/rankings/pred_matrices.pkl")
    ap.add_argument("--shortlist-runs", nargs="*", default=["rest_1e-05", "rest_5e-06"])
    ap.add_argument("--axis", default="mem_eff_minus_exhaust",
                    choices=list(AXES),
                    help="signature contrast all analyses are computed on")
    ap.add_argument("--compare-axes", nargs=2, metavar=("AXIS1", "AXIS2"),
                    default=["mem_eff_minus_exhaust", "mem_eff_minus_treg"],
                    help="two contrasts to compare head to head in analysis 6")
    a = ap.parse_args()

    paths = discover(a.pattern, require_scoring=False)
    if a.exclude:
        paths = [p for p in paths if a.exclude not in p]
    scored = [p for p in paths
              if os.path.isdir(f"{p}/CD4_LUAD/signature_pert_results/gene_scores_all")]
    print(f"{len(paths)} runs found, {len(scored)} with completed LUAD scoring")
    print(f"axis for analyses 2-5: {a.axis}")
    for p in paths:
        if p not in scored:
            print(f"  SKIPPED (no LUAD scoring): {run_name(p)}")

    print("\n" + "=" * 110)
    print("0. SCRIPT PREFLIGHT  (gene lists agree across preprocess / predict / SIGS)")
    print("=" * 110)
    dataset = next((d for d in SCRIPT_SETS if d in a.pattern), "cd4_perturb")
    print(f"  script set: {dataset}")
    issues = preflight(dataset)
    for issue in issues:
        print(f"  PROBLEM: {issue}")
    if issues:
        print(f"\n  {len(issues)} problem(s). Every number below is computed with the SIGS")
        print("  panels in this file, so a mismatch means the analysis is scoring a")
        print("  different gene set than the pipeline did. Fix before trusting the output.")
    else:
        print("  all gene lists consistent")

    # Analyses 2-6 all index columns that only exist once at least one run has been scored.
    # Stop here instead of dying on a KeyError deep in scorecard() when the grid is still
    # running or the results tree has been archived.
    if not scored:
        print("\nNo run has completed LUAD scoring yet; analyses 1-6 need at least one.")
        return

    print("\n" + "=" * 110)
    print("1. DELTA METRICS (recovered from run.log; absent from *_test_pert_res.json)")
    print("=" * 110)
    D = extract_delta_metrics(paths)
    print(D.round(4).to_string(index=False))
    if not D.empty and not D.used_last_block.all():
        print("  WARNING: for some runs the JSON-matching block was not the last in the log.")
    D.to_csv(f"{a.outdir}/delta_metrics.csv", index=False)

    print("\nloading per-gene prediction matrices...")
    mats = load_pred_matrices(scored, a.cache)
    mats = {k: v for k, v in mats.items() if k in {run_name(p) for p in scored}}

    print("\n" + "=" * 110)
    print("2. RANKING QUALITY SCORECARD  (circ ~50 = clean; bio_gap > 0 = correct direction)")
    print("=" * 110)
    Q, _ = scorecard(mats, a.axis)
    for mode, lab in [("asis", "AS SHIPPED"), ("loo", "LEAVE-ONE-OUT")]:
        print(f"\n### {lab}")
        print(Q[Q["mode"] == mode][["run", "model", "cond", "lr", "circ_exh_median_pct",
                                    "neg_median_pct", "pos_median_pct", "bio_gap", "repro"]]
              .round(2).to_string(index=False))
    L = Q[Q["mode"] == "loo"]
    QCOL = ["circ_exh_median_pct", "bio_gap", "repro"]
    for by in (["model"], ["model", "lr"], ["model", "cond"], ["lr"], ["cond"]):
        print(f"\nLeave-one-out, by {' x '.join(by)}:")
        print(L.groupby(by)[QCOL].mean().round(2).to_string())
    Q.to_csv(f"{a.outdir}/ranking_quality.csv", index=False)

    print("\n" + "=" * 110)
    print("3. DIRECTION-OF-CHANGE ACCURACY")
    print("=" * 110)
    T, detail = direction_accuracy(mats, a.axis)
    print(T.to_string(index=False))
    for by in (["model"], ["model", "cond"], ["model", "lr"], ["cond"], ["lr"]):
        print(f"\nPooled by {' x '.join(by)}:")
        print(pooled(T, by).to_string())
    R = per_gene(detail)
    print("\nPer gene across runs:");    print(R.to_string(index=False))
    T.to_csv(f"{a.outdir}/direction_accuracy.csv", index=False)
    R.to_csv(f"{a.outdir}/direction_per_gene.csv", index=False)

    print("\n" + "=" * 110)
    print("5. WHICH RUNS GET EACH GENE RIGHT")
    print("   OK = predicted direction matches expectation, X = does not, '-' = no defensible")
    print("   expectation on this axis, blank = gene absent from that run's perturbation set.")
    print("=" * 110)
    GRM, GRP = gene_run_matrix(mats, a.axis)
    print(GRM.to_string(index=False))
    GRM.to_csv(f"{a.outdir}/gene_run_matrix.csv", index=False)
    GRP.to_csv(f"{a.outdir}/gene_run_percentiles.csv", index=False)

    print("\nPer gene, scGPT vs scGenePT:")
    GMC = gene_model_comparison(mats, a.axis)
    print(GMC.to_string(index=False))
    GMC.to_csv(f"{a.outdir}/gene_model_comparison.csv", index=False)
    sig = GMC[GMC.fisher_p < 0.05]
    print(f"\n  genes differing between models at nominal p<0.05 (uncorrected, "
          f"{len(GMC)} tests): {sig.gene.tolist() or 'none'}")

    print("\nBy functional gene class:")
    CMC = class_model_comparison(mats, a.axis)
    print(CMC.to_string(index=False))
    CMC.to_csv(f"{a.outdir}/class_model_comparison.csv", index=False)

    runs = [r for r in a.shortlist_runs if r in mats]
    if runs:
        print("\n" + "=" * 110)
        print(f"4. SHORTLIST from {runs}")
        print("   FDR floor is ~1.0 with the 250-gene external null -- see module docstring.")
        print("=" * 110)
        res, sel = shortlist(mats, scored, runs, axis=a.axis)
        cols = ["split", "consensus", "pct", "n_external_better",
                "pct_mean_allruns", "pct_sd_allruns", "pct_worst_allruns", "n_runs",
                "n_axes_favourable"]
        print(sel[cols].round(3).to_string())
        print("\n   n_external_better  descriptive only. The `external` split is NOT a null --")
        print("                      it is whatever the screen did not target, so a genuinely")
        print("                      novel driver sits in it by construction. Do not filter on it.")
        print("   pct_sd_allruns     the filter to lean on. A real effect ranks consistently;")
        print("                      noise does not. Penalises instability, not novelty.")
        print("   pct_worst_allruns  where the gene lands in its least favourable run.")

        print("\nHow much of the top of the ranking is never-perturbed genes:")
        print(external_contamination(res, a.axis).to_string(index=False))
        for ax, df in res.items():
            df.to_csv(f"{a.outdir}/shortlist_{ax}.csv")
    if len(mats) >= 2:
        ax1, ax2 = a.compare_axes
        print("\n" + "=" * 110)
        print(f"6. AXIS COMPARISON - {ax1}  vs  {ax2}")
        print("   Both are computed and plotted by the prediction script, but analyses 2-5")
        print("   read only one. This asks whether the choice changes the answer.")
        print("=" * 110)
        AG, PERRUN, POOLED = axis_comparison(mats, (ax1, ax2))
        print("\nAgreement between the two rankings, per run:")
        print(AG.to_string(index=False))
        print(f"\n  median rho = {AG.rho.median():+.3f}   "
              f"median top-20 overlap = {AG.top20_overlap.median():.0f}/20")
        print("\nDirection accuracy on each axis, pooled over runs:")
        print(POOLED.to_string())
        print("\n  n_scored per run (a gene with no defensible direction on an axis is skipped):")
        print(PERRUN.groupby("axis").n_scored.agg(["min", "max"]).to_string())
        AG.to_csv(f"{a.outdir}/axis_agreement.csv", index=False)
        PERRUN.to_csv(f"{a.outdir}/axis_direction_accuracy.csv", index=False)

    print(f"\nCSVs written to {a.outdir}/")


if __name__ == "__main__":
    main()
