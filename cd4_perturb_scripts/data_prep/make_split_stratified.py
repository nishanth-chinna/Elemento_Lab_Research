"""Build a stratified train/val/test split for a tagged CD4 screen dataset, in GEARS format.

Test fraction is fixed PER ARM (exhaustion 1/2, signatures 1/3, background 1/4) and stratified
by DE effect tier, so small arms get guaranteed representation. Arms go into test_subgroup
because a pooled metric is dominated by TCR: ~2000 DE genes against ~27 for exhaustion.
Exhaustion subgroups are stratified for coverage, NOT as a leakage control, so
`--holdout-subgroup` defaults to none. The split straddles the real TCR cluster -- report
arm_tcr as a sanity check, never as generalisation evidence. Run after preprocessing (pass
perturb_processed.h5ad) so dropped targets are excluded.

  python make_split_stratified.py --adata <path.h5ad> --condition stim8hr [--out-dir DIR]
"""
import argparse, os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad

PRIORITY_FILE = Path(__file__).resolve().parent / "priority_genes.txt"


def read_priority():
    """gene -> (signature, subgroup), from the grouped gene list."""
    out, sig, sub = {}, None, "-"
    for line in open(PRIORITY_FILE):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line.lstrip("# ").split()
            if len(parts) == 2:
                sig, sub = parts
            continue
        out.setdefault(line, (sig, sub))
    return out

ap = argparse.ArgumentParser()
ap.add_argument("--adata", required=True, help="tagged filtered h5ad, or the GEARS perturb_processed.h5ad (preferred)")
ap.add_argument("--condition", required=True, choices=["rest", "stim8hr", "stim48hr"])
ap.add_argument("--de-stats", default="" + os.environ.get("PROJECT_ROOT", ".") + "/data/cd4_perturb_data/GWCD4i.DE_stats.h5ad")
ap.add_argument("--out-dir", default=None, help="where to write the pickles (default: a staging dir)")
ap.add_argument("--dataset-name", default=None,
                help="GEARS dataset_name, which is what the split FILENAME is built from -- "
                     "pertdata.py:121 does dataset_name + '_' + split + '_' + seed + '_' + "
                     "train_gene_set_size + '.pkl'. For a tagged dataset this is "
                     "cd4_perturb_<cond>_v2, NOT cd4_perturb_<cond>; getting it wrong writes a "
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
cols = {"sig": "signature_group", "arm": "selection_arm"}
have = {k: v for k, v in cols.items() if v in obs.columns}
agg = {k: (v, "first") for k, v in have.items()}
g = obs.groupby(PERT_COL, observed=True).agg(n_cells=(PERT_COL, "size"), **agg)
g = g[g.index.astype(str) != "NTC"]
PRI = read_priority()
if "sig" not in g:
    g["sig"] = [PRI.get(str(i), ("none", "-"))[0] for i in g.index]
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
# Stratify on log-binned DE counts: GEARS' 3 levels put LAT (5,536 DE genes) and CARD11 (407) in one bucket.
nde = d.set_index(d["target_contrast_gene_name"].astype(str))["n_total_de_genes"].astype(float)
g["n_de"] = [float(nde.get(i, np.nan)) for i in g.index]
bins = [-0.5, 1.5, 10, 100, 1000, np.inf]
labs = ["de_1", "de_2-10", "de_11-100", "de_101-1000", "de_1000+"]
g["tier"] = pd.cut(g["n_de"].fillna(-1), bins=bins, labels=labs).astype(str)
g.loc[g["n_de"].isna(), "tier"] = "unknown"
g["subgroup"] = [PRI.get(i, ("none", "-"))[1] if s == "exhaustion" else "-"
                 for i, s in zip(g.index, g["sig"])]
print(f"perturbations: {len(g)}")

# ---- allocation ------------------------------------------------------------------------
def take(pool, frac):
    """PROPORTIONAL stratified draw: each (subgroup, tier) stratum contributes frac of its members.

    Round-robin instead equalises counts per stratum, stacking test with the weakest tiers."""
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

test, val, train = [], [], []
holdout_whole = []
if a.holdout_subgroup and a.holdout_subgroup != "none":
    holdout_whole = g.index[(g["sig"] == "exhaustion") & (g["subgroup"] == a.holdout_subgroup)].tolist()
    test += holdout_whole
    print(f"\nheld out WHOLE exhaustion subgroup '{a.holdout_subgroup}': {sorted(holdout_whole)}")

FRACS = {"exhaustion": a.test_frac_exhaustion, "none": a.test_frac_background}
for arm in sorted(g["sig"].unique()):
    pool = [p for p in g.index[g["sig"] == arm] if p not in holdout_whole]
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

test, val, train = sorted(set(test)), sorted(set(val)), sorted(set(train))
assert not (set(test) & set(val)) and not (set(test) & set(train)) and not (set(val) & set(train))
assert len(test) + len(val) + len(train) == len(g), f"{len(test)}+{len(val)}+{len(train)} != {len(g)}"

# ---- report ----------------------------------------------------------------------------
g["split"] = np.where(g.index.isin(test), "test", np.where(g.index.isin(val), "val", "train"))
print("\n" + "=" * 72)
print(pd.crosstab(g["sig"], g["split"]).loc[:, ["train", "val", "test"]].to_string())
print("=" * 72)
print(f"TOTAL  train {len(train)}   val {len(val)}   test {len(test)}")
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
    Path("" + os.environ.get("PROJECT_ROOT", ".") + "/data/cd4_perturb_data")
    / f"_split_staging_{a.condition}_v2")
out_dir.mkdir(parents=True, exist_ok=True)
ds = a.dataset_name or f"cd4_perturb_{a.condition}"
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
print(f"\nTo use: copy both pickles into the GEARS dir's splits/ folder BEFORE the first")
print(f"prepare_split(split='{a.split_name}', seed={a.seed}) call -- GEARS loads an existing")
print(f"split file instead of drawing a new one ('Local copy of split is detected').")
