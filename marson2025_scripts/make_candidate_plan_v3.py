#!/usr/bin/env python
"""v3 candidate plan: per expected-direction CLASS, 40% train / 10% val+test / 50% external.

Why this exists. v2 stratified the split on selection arm and effect tier -- taxonomies the
expected-direction classes cut across -- so class membership was never controlled. The
result was 0 of 7 chromatin candidates in training and 0 exhaustion_tf in test, which makes
those classes untestable and unlearnable respectively.

The plan here is explicit and per class:
  train     40%  seen during fine-tuning
  val+test  10%  held out inside the dataset, measured ground truth
  external  50%  NOT in the dataset at all -- the model never sees them in any form,
                 which is the only genuinely zero-shot group

"external" means excluded from the h5ad, so this drives the FILTER, not just the split.
Only the train and val+test genes (50%) need to clear the expression / knockdown gates;
external genes are scored from the model's vocabulary and need nothing.

exhaustion_tf is short: only 2 of its 5 genes clear the v2 gates, against 3 wanted. Per the
user's decision the gates are NOT relaxed for it -- that class takes 2 in-dataset and the
smaller training presence is accepted rather than forcing in a poorly knocked-down gene,
which would add noise to the one class with the fewest members.

Deterministic given --seed, and writes a plan CSV the filter and split generator both read,
so the three stages cannot disagree about which gene is in which group.
"""
import argparse, ast, sys
from pathlib import Path

ROOT = Path("/athena/cayuga_0014/scratch/nic4030")
HERE = ROOT / "scripts/marson2025_scripts/analysis"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="stim8hr")
    ap.add_argument("--train-frac", type=float, default=0.40)
    ap.add_argument("--valtest-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "data/marson2025_data/candidate_plan_v3.csv"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    import numpy as np, pandas as pd, anndata as ad, warnings
    warnings.filterwarnings("ignore")

    out = Path(a.out)
    if out.exists() and not a.overwrite:
        sys.exit(f"FATAL: {out} exists; pass --overwrite")

    src = (HERE / "evaluate_runs.py").read_text()
    ed = next(ast.literal_eval(n.value) for n in ast.parse(src).body
              if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "id", None) == "EXPECTED_DIRECTION")
    cand = {g: v for g, v in ed.items() if v[0] in ("FAV", "UNF")}

    # in the raw screen at all
    raw = ad.read_h5ad(ROOT / f"data/marson2025_data/D1_{a.condition.capitalize().replace('Stim','Stim')}.assigned_guide.h5ad"
                       if False else ROOT / "data/marson2025_data/D1_Stim8hr.assigned_guide.h5ad", backed="r")
    in_screen = set(raw.obs["perturbed_gene_name"].astype(str).unique())
    # clears the v2 gates (proxy: made it into the v2 dataset)
    v2 = ad.read_h5ad(ROOT / f"data/marson2025_data/marson2025_{a.condition}_v2_preprocessed.h5ad",
                      backed="r")
    gated = set(v2.obs["condition"].astype(str).str.replace(r"\+ctrl$", "", regex=True))

    rng = np.random.default_rng(a.seed)
    rows = []
    for cls in sorted({v[1] for v in cand.values()}):
        genes = sorted(g for g, v in cand.items() if v[1] == cls and g in in_screen)
        ok = [g for g in genes if g in gated]          # eligible to be IN the dataset
        no = [g for g in genes if g not in gated]      # can only ever be external
        n_in_target = int(round(len(genes) * (a.train_frac + a.valtest_frac)))
        n_in = min(n_in_target, len(ok))               # capped by what clears the gates
        pick = list(rng.permutation(ok))
        inside, rest_ok = pick[:n_in], pick[n_in:]
        n_tr = int(round(len(genes) * a.train_frac))
        n_tr = min(n_tr, max(0, len(inside) - 1)) if len(inside) > 1 else len(inside)
        for g in inside[:n_tr]:
            rows.append((g, cls, cand[g][0], cand[g][2], "train"))
        for g in inside[n_tr:]:
            rows.append((g, cls, cand[g][0], cand[g][2], "valtest"))
        for g in rest_ok + no:
            rows.append((g, cls, cand[g][0], cand[g][2], "external"))
        if n_in < n_in_target:
            print(f"  NOTE {cls}: wanted {n_in_target} in-dataset, only {len(ok)} clear the "
                  f"gates -> {n_in}")

    P = pd.DataFrame(rows, columns=["gene", "class", "direction", "confidence", "role"])
    P = P.sort_values(["class", "role", "gene"])
    out.parent.mkdir(parents=True, exist_ok=True)
    P.to_csv(out, index=False)

    piv = P.pivot_table(index="class", columns="role", aggfunc="size", fill_value=0)
    for c in ("train", "valtest", "external"):
        if c not in piv:
            piv[c] = 0
    piv = piv[["train", "valtest", "external"]]
    piv["total"] = piv.sum(1)
    print(f"\n{piv.to_string()}")
    print(f"\nTOTAL  train {int(piv.train.sum())}  val+test {int(piv.valtest.sum())}  "
          f"external {int(piv.external.sum())}  of {len(P)} candidates")
    print(f"wrote {out}")
    # direction balance matters: AUC needs both FAV and UNF in the evaluated groups
    for role in ("train", "valtest", "external"):
        s = P[P.role == role]
        print(f"  {role:9} FAV {int((s.direction == 'FAV').sum()):3} / "
              f"UNF {int((s.direction == 'UNF').sum()):3}")


if __name__ == "__main__":
    main()
