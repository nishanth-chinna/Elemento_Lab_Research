"""Build a stratified train/val/test split for a v2 Marson dataset, and write it in the
format GEARS loads.

Why not GEARS' own simulation split: it draws perturbations at random, so the small
signature arms get whatever test representation chance gives them -- treg (4 genes) usually
0 or 1, mem_eff (9) about 2 -- and the 13 negative-regulator genes inside the exhaustion arm
land on both sides of the split, making held-out performance partly predictable from a
pathway neighbour rather than learned.

This generator instead:
  * allocates a fixed test fraction PER ARM (exhaustion 1/2, other signatures 1/3,
    background 1/4), so every arm has guaranteed representation
  * stratifies within each arm by DE effect tier, so a test set is not accidentally all
    low-effect perturbations
  * stratifies the exhaustion arm by functional subgroup -- for even coverage only, NOT as a
    leakage control: measured 2026-11-06, pairwise correlation of genome-wide log-FC profiles
    is +0.048 for the 12 neg_regulators and +0.057 for the 4 "chromatin" genes, against a
    random-perturbation baseline of +0.039. They are not clusters. The one real cluster is
    the TCR signalosome at +0.544 (LAT/ZAP70/PLCG1/VAV1/CD247/BCL10/LCK/MALT1/CD28), which
    the method detects easily -- so the measure is sensitive and those two simply are not
    pathways in any predictive sense. An earlier version held the chromatin subgroup out
    whole as a "novel mechanism" test; that was unfounded (BRD9 is ncBAF, EZH2 is PRC2,
    MED12 is Mediator, TET2 is a DNA demethylase, with effects spanning 58-4142 DE genes),
    so --holdout-subgroup now defaults to none.
  * NOTE on the TCR arm: because the signalosome IS a real cluster and the split straddles it
    (LAT/LCK/PLCG1/BCL10/CD28 in train, CD247/VAV1/MALT1 in test), held-out TCR performance
    is inflated by train-set relatives. Report arm_tcr as a SANITY CHECK ("does the model
    notice a catastrophic perturbation"), never as generalisation evidence.
  * writes per-arm entries into test_subgroup, which the finetune script already iterates
    over -- so pearson_delta_de is reported per arm with no code change. This matters because
    TCR knockouts average ~2000 DE genes against ~27 for exhaustion, so any pooled metric is
    dominated by the TCR arm and says nothing about exhaustion.

Run AFTER preprocessing where possible: pass the GEARS perturb_processed.h5ad so the split
only contains perturbations that actually survived. Passing the pre-preprocessing
*_selected_perts_v2.h5ad is allowed for planning but the split is then provisional, because
filter_genes(min_cells=3) can still drop a target gene.

Usage:
  python make_split_v2.py --adata <path.h5ad> --condition stim8hr [--out-dir DIR]
  python make_split_v2.py ... --test-frac-exhaustion 0.5 --holdout-subgroup chromatin
"""
import argparse, os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad

sys.path.insert(0, str(Path(__file__).resolve().parent))
from signature_perturbations import exhaustion_subgroup, all_priority_genes

ap = argparse.ArgumentParser()
ap.add_argument("--adata", required=True, help="v2 filtered h5ad, or the GEARS perturb_processed.h5ad (preferred)")
ap.add_argument("--condition", required=True, choices=["rest", "stim8hr", "stim48hr"])
ap.add_argument("--de-stats", default="/athena/cayuga_0014/scratch/nic4030/data/marson2025_data/GWCD4i.DE_stats.h5ad")
ap.add_argument("--out-dir", default=None, help="where to write the pickles (default: a staging dir)")
ap.add_argument("--dataset-name", default=None,
                help="GEARS dataset_name, which is what the split FILENAME is built from -- "
                     "pertdata.py:121 does dataset_name + '_' + split + '_' + seed + '_' + "
                     "train_gene_set_size + '.pkl'. For a v2 dataset this is "
                     "marson2025_<cond>_v2, NOT marson2025_<cond>; getting it wrong writes a "
                     "file GEARS never looks for, and it silently uses its own random split.")
ap.add_argument("--split-name", default="simulation", help="must match prepare_split(split=...)")
ap.add_argument("--seed", type=int, default=1, help="must match prepare_split(seed=...)")
ap.add_argument("--train-gene-set-size", type=float, default=0.75, help="only used for the filename GEARS expects")
ap.add_argument("--test-frac-exhaustion", type=float, default=1/3,
                help="1/3 by default: the leakage argument for 1/2 was disproven (see module "
                     "docstring), leaving only the training-signal argument, which favours 1/3")
ap.add_argument("--test-frac-signature", type=float, default=1/3)
ap.add_argument("--test-frac-background", type=float, default=0.25)
ap.add_argument("--val-frac", type=float, default=0.075, help="of all perturbations")
ap.add_argument("--candidate-plan",
                default="/athena/cayuga_0014/scratch/nic4030/data/marson2025_data/candidate_plan_v3.csv",
                help="v3 plan CSV (gene,class,direction,confidence,role). Candidates listed "
                     "as 'train' are FORCED into train and those listed 'valtest' into "
                     "val/test, overriding the arm/tier stratification. v2 stratified only "
                     "on arm and tier -- taxonomies the expected-direction classes cut "
                     "across -- which put 0 of 7 chromatin candidates in train and 0 "
                     "exhaustion_tf in test. Pass '' to disable and reproduce v2 behaviour.")
ap.add_argument("--holdout-subgroup", default="none",
                help="exhaustion subgroup placed ENTIRELY in test ('none' to disable)")
ap.add_argument("--no-treg-test", action="store_true", default=True,
                help="keep all treg genes in train (only 4 exist; test membership is uninformative)")
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
A = ad.read_h5ad(a.adata, backed="r")
obs = A.obs
PERT_COL = "perturbed_gene_name" if "perturbed_gene_name" in obs else None
assert PERT_COL, f"no perturbed_gene_name in {a.adata}"
preprocessed = "condition" in obs and obs["condition"].astype(str).str.contains(r"\+ctrl").any()
print(f"input      : {a.adata}")
print(f"looks preprocessed (has 'condition'): {preprocessed}"
      f"{'' if preprocessed else '   <- PROVISIONAL split, rerun after preprocessing'}")

# ---- per-perturbation table ------------------------------------------------------------
cols = {"sig": "signature_group", "arm": "selection_arm", "dir": "expected_direction"}
have = {k: v for k, v in cols.items() if v in obs.columns}
agg = {k: (v, "first") for k, v in have.items()}
g = obs.groupby(PERT_COL, observed=True).agg(n_cells=(PERT_COL, "size"), **agg)
g = g[g.index.astype(str) != "NTC"]
if "sig" not in g:
    PRI = all_priority_genes()
    g["sig"] = [PRI.get(str(i), ("none", "none"))[0] for i in g.index]
    g["arm"] = ["priority" if str(i) in PRI else "background" for i in g.index]
g.index = g.index.astype(str)

# ---- DE effect tier, for stratification ------------------------------------------------
import h5py
from anndata.io import read_elem
with h5py.File(a.de_stats, "r") as f:
    d = read_elem(f["obs"])
cond_tag = a.condition[0].upper() + a.condition[1:]
d = d[d["culture_condition"].astype(str) == cond_tag]
tier = d.set_index(d["target_contrast_gene_name"].astype(str))["n_total_genes_category"].astype(str)
g["tier_coarse"] = [tier.get(i, "unknown") for i in g.index]
# GEARS' n_total_genes_category has only three levels and its top bucket is ">10 DE genes",
# which puts LAT (5536 DE genes) and CARD11 (407) in the same stratum. Across this screen the
# median knockout changes 3 genes and the 99th percentile is ~2000, so ">10" spans almost the
# entire dynamic range. The TCR arm in particular is bimodal -- 9 genes at 1500-5500 (the
# proximal signalosome, which abolishes activation) and 5 at 1-358 -- so a coarse draw can put
# every test gene at the catastrophic end. Stratify on log-binned DE counts instead.
_nde = d.set_index(d["target_contrast_gene_name"].astype(str))["n_total_de_genes"].astype(float)
g["n_de"] = [float(_nde.get(i, np.nan)) for i in g.index]
_bins = [-0.5, 1.5, 10, 100, 1000, np.inf]
_labs = ["de_1", "de_2-10", "de_11-100", "de_101-1000", "de_1000+"]
g["tier"] = pd.cut(g["n_de"].fillna(-1), bins=_bins, labels=_labs).astype(str)
g.loc[g["n_de"].isna(), "tier"] = "unknown"
g["subgroup"] = [exhaustion_subgroup(i) if s == "exhaustion" else "-"
                 for i, s in zip(g.index, g["sig"])]
print(f"perturbations: {len(g)}")

# ---- allocation ------------------------------------------------------------------------
def take(pool, frac):
    """PROPORTIONAL stratified draw: each (subgroup, tier) stratum contributes frac of its
    own members, so the draw preserves the pool's tier composition.

    An earlier version round-robined across strata, which equalises COUNTS per stratum and
    therefore over-samples small ones: with background tiers of 114/98/25 and a budget of
    59, it took ~20 from each and sent 80% of the 1-DE-gene perturbations to test against
    18% of the high-effect ones. That stacks the test set with the weakest perturbations and
    depresses every metric computed on it.
    """
    pool = list(pool)
    if not pool or frac <= 0:
        return []
    k = int(round(frac * len(pool)))
    if k <= 0:
        return []
    strata = g.loc[pool].groupby(["subgroup", "tier"], observed=True).groups
    chosen, remainders = [], []
    for s, members in strata.items():
        m = list(rng.permutation(list(members)))
        exact = frac * len(m)
        n = int(exact)                      # floor
        chosen += m[:n]
        if len(m) > n:                      # remember the fractional part for largest-remainder
            remainders.append((exact - n, m[n]))
    # largest-remainder method, so the total lands on k without distorting proportions
    for _, cand in sorted(remainders, key=lambda t: -t[0]):
        if len(chosen) >= k:
            break
        chosen.append(cand)
    return chosen[:k]

# ---- v3: honour the candidate plan BEFORE the arm/tier stratification ------------------
# These genes are pinned: the plan is the whole point of v3, and letting the stratifier
# reassign them would reproduce the class imbalance it exists to fix.
PLAN_TRAIN, PLAN_VALTEST = set(), set()
if a.candidate_plan:
    import csv as _csv, os as _os
    if _os.path.exists(a.candidate_plan):
        with open(a.candidate_plan) as _fh:
            _rows = list(_csv.DictReader(_fh))
        PLAN_TRAIN = {r["gene"] for r in _rows if r["role"] == "train"} & set(g.index)
        PLAN_VALTEST = {r["gene"] for r in _rows if r["role"] == "valtest"} & set(g.index)
        _ext = {r["gene"] for r in _rows if r["role"] == "external"} & set(g.index)
        print(f"candidate plan: {len(PLAN_TRAIN)} pinned to train, "
              f"{len(PLAN_VALTEST)} pinned to val/test")
        if _ext:
            raise SystemExit(
                f"FATAL: {len(_ext)} genes marked EXTERNAL are present in this dataset: "
                f"{sorted(_ext)[:10]}. External means excluded from the h5ad -- the v3 "
                f"filter should have dropped them. Refusing to build a split that trains "
                f"on genes the plan says the model must never see.")
    else:
        print(f"WARNING: no candidate plan at {a.candidate_plan}; stratifying as v2")

test, val, train = [], [], []
holdout_whole = []
if a.holdout_subgroup and a.holdout_subgroup != "none":
    holdout_whole = g.index[(g["sig"] == "exhaustion") & (g["subgroup"] == a.holdout_subgroup)].tolist()
    test += holdout_whole
    print(f"\nheld out WHOLE exhaustion subgroup '{a.holdout_subgroup}': {sorted(holdout_whole)}")

FRACS = {"exhaustion": a.test_frac_exhaustion, "none": a.test_frac_background}
for arm in sorted(g["sig"].unique()):
    pool = [p for p in g.index[g["sig"] == arm]
            if p not in holdout_whole and p not in PLAN_TRAIN and p not in PLAN_VALTEST]
    if arm == "treg" and a.no_treg_test:
        train += pool
        continue
    frac = FRACS.get(arm, a.test_frac_signature)
    # the whole-subgroup holdout already counts toward this arm's test budget
    budget = int(round(frac * len(g.index[g["sig"] == arm]))) - len(
        [p for p in holdout_whole if g.loc[p, "sig"] == arm])
    sel = take(pool, max(budget, 0) / max(len(pool), 1))
    test += sel
    rest = [p for p in pool if p not in sel]
    nval = int(round(a.val_frac * len(g.index[g["sig"] == arm])))
    v = take(rest, nval / max(len(rest), 1)) if nval else []
    val += v
    train += [p for p in rest if p not in v]

# pinned candidates: plan-train straight to train; plan-valtest split between val and test
train += sorted(PLAN_TRAIN)
_vt = sorted(PLAN_VALTEST)
test += _vt[::2]          # alternate so both groups get coverage at small n
val += _vt[1::2]

test, val, train = sorted(set(test)), sorted(set(val)), sorted(set(train))
assert not (set(test) & set(val)) and not (set(test) & set(train)) and not (set(val) & set(train))
assert len(test) + len(val) + len(train) == len(g), f"{len(test)}+{len(val)}+{len(train)} != {len(g)}"

# ---- report ----------------------------------------------------------------------------
g["split"] = np.where(g.index.isin(test), "test", np.where(g.index.isin(val), "val", "train"))
print("\n" + "=" * 72)
print(pd.crosstab(g["sig"], g["split"]).loc[:, ["train", "val", "test"]].to_string())
print("=" * 72)
print(f"TOTAL  train {len(train)}   val {len(val)}   test {len(test)}")
# v3: the thing that went wrong in v2 -- candidate CLASS vs split
if PLAN_TRAIN or PLAN_VALTEST:
    import csv as _csv2
    with open(a.candidate_plan) as _fh:
        _pl = {r["gene"]: r["class"] for r in _csv2.DictReader(_fh)}
    _sub = g[g.index.isin(_pl)].copy()
    _sub["class"] = [_pl[i] for i in _sub.index]
    print("\ncandidate CLASS by split (the v2 failure mode -- chromatin must have train):")
    print(pd.crosstab(_sub["class"], _sub["split"]).to_string())

print("\nexhaustion arm, by functional subgroup:")
ex = g[g["sig"] == "exhaustion"]
print(pd.crosstab(ex["subgroup"], ex["split"]).to_string())
print("\ntest set by effect tier (log-binned DE count):")
ct = pd.crosstab(g["tier"], g["split"])
ct["pct_test"] = (100 * ct.get("test", 0) / ct.sum(1)).round(0)
print(ct.to_string())
print("\nTCR arm by effect tier (checks the bimodality is spread across splits):")
print(pd.crosstab(g.loc[g["sig"] == "tcr", "tier"], g.loc[g["sig"] == "tcr", "split"]).to_string())

# ---- write the GEARS pickles -----------------------------------------------------------
def conds(names):
    return [f"{n}+ctrl" for n in names]

set2conditions = {"train": conds(train) + ["ctrl"], "val": conds(val), "test": conds(test)}
def arm_members(names, sig):
    return conds([n for n in names if g.loc[n, "sig"] == sig])
test_subgroup = {
    "combo_seen0": [], "combo_seen1": [], "combo_seen2": [],
    "unseen_single": conds(test),                      # the standard metric, unchanged
}
for sig in sorted(g["sig"].unique()):
    m = arm_members(test, sig)
    if m:
        test_subgroup[f"arm_{sig if sig != 'none' else 'background'}"] = m
if holdout_whole:
    test_subgroup[f"exh_{a.holdout_subgroup}_novel"] = conds(sorted(holdout_whole))
val_subgroup = {"combo_seen0": [], "combo_seen1": [], "combo_seen2": [],
                "unseen_single": conds(val)}

out_dir = Path(a.out_dir) if a.out_dir else (
    Path("/athena/cayuga_0014/scratch/nic4030/data/marson2025_data")
    / f"_split_staging_{a.condition}_v2")
out_dir.mkdir(parents=True, exist_ok=True)
ds = a.dataset_name or f"marson2025_{a.condition}"
base = f"{ds}_{a.split_name}_{a.seed}_{a.train_gene_set_size}"
p1, p2 = out_dir / f"{base}.pkl", out_dir / f"{base}_subgroup.pkl"
pickle.dump(set2conditions, open(p1, "wb"))
pickle.dump({"test_subgroup": test_subgroup, "val_subgroup": val_subgroup}, open(p2, "wb"))
g.to_csv(out_dir / f"{base}_assignment.csv")
print(f"\nwrote {p1}")
print(f"wrote {p2}")
print(f"wrote {out_dir / f'{base}_assignment.csv'}")
print(f"\ntest_subgroup keys (each becomes a 'test_<key>_pearson_delta_de' log line):")
for k, v in test_subgroup.items():
    if v:
        print(f"   {k:28s} {len(v)}")
print(f"\ndataset_name used for the filename: {ds}")
print(f"\nTo use: copy both pickles into the v2 GEARS dir's splits/ folder BEFORE the first")
print(f"prepare_split(split='{a.split_name}', seed={a.seed}) call -- GEARS loads an existing")
print(f"split file instead of drawing a new one ('Local copy of split is detected').")
