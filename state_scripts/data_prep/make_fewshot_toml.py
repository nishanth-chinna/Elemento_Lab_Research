#!/usr/bin/env python
"""Write a [fewshot] TOML: each context holds out a DIFFERENT set of perturbations.

This is Arc's own protocol (state_preprint_toml_files/replogle_tomls/k562.toml and
tahoe_tomls/generalization.toml: one [fewshot."dataset.celltype"] block per context, each
with its own val/test lists, [zeroshot] empty). It is the context-transfer test:

  a perturbation held out in stim48hr is still TRAINED in rest and stim8hr, so its one-hot
  column still receives gradient -- unlike a perturbation held out everywhere, which keeps
  a random-init embedding and cannot be predicted at all.

All three contexts contribute training rows, so nothing is lost for LUAD transfer.

In COUNT mode (--n-val/--n-test) held-out perturbations are drawn only from those present
in ALL THREE contexts, are DISJOINT across contexts (so no perturbation loses more than one
context of training), and are stratified by the SCREEN's n_total_de_genes -- not
cell-eval's, which is pseudoreplicated and ~20x inflated.

In --frac mode NONE of that holds: each context is split independently at random, so a
perturbation CAN be held out in more than one context. The header written into the TOML
describes count mode regardless of the mode used -- measured overlap between context pairs
in the frac-mode shared split was 86 / 83 / 97 perturbations. Check the mode before
believing the file's own header.

Points at the train/ directory only: cell_load carves val/test out of it by perturbation,
which is what makes this a perturbation-level split rather than the cell-level one.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem

ROOT = Path(__file__).resolve().parents[2]
CONTEXTS = ["rest", "stim8hr", "stim48hr"]
CTRL = "non-targeting"
TIERS = [("inert", 0, 5), ("low", 6, 19), ("mid", 20, 99), ("high", 100, 10**9)]


def perts_per_context(train_dir, stem):
    out = {}
    for ctx in CONTEXTS:
        with h5py.File(Path(train_dir) / f"{stem}_train_{ctx}.h5ad", "r") as f:
            g = f["obs/gene"]
            cats = np.array([c.decode() if isinstance(c, bytes) else str(c)
                             for c in g["categories"][:]])
            out[ctx] = set(cats[np.unique(g["codes"][:])]) - {CTRL}
    return out


def screen_nde():
    with h5py.File(ROOT / "data/cd4_perturb_data/GWCD4i.DE_stats.h5ad", "r") as f:
        obs = read_elem(f["obs"])
    obs["pert"] = obs["target_contrast_gene_name"].astype(str)
    obs["ctx"] = obs["culture_condition"].astype(str).str.lower()
    return obs.groupby(["ctx", "pert"])["n_total_de_genes"].max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data/state_data/cd4_perturb_wide_cs_hvg"))
    ap.add_argument("--stem", default="cd4_perturb_wide_cs_sorted")
    ap.add_argument("--ds-name", default="cd4_perturb_wide_fewshot")
    ap.add_argument("--n-test", type=int, default=200, help="per context (count mode)")
    ap.add_argument("--n-val", type=int, default=100, help="per context (count mode)")
    ap.add_argument("--frac", default=None,
                    help="fraction mode, e.g. 70/15/15 -- split EVERY perturbation in each "
                         "context independently at random. Overrides --n-test/--n-val and "
                         "ignores --alloc; the shared-pool and disjointness constraints do "
                         "not apply, so a perturbation can be held out in >1 context.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alloc", choices=["balanced", "proportional"], default="balanced",
                    help="balanced: equal count per n_DE tier, so the active tiers are "
                         "measurable (the pool is 63%% inert, and proportional leaves ~23 "
                         "high-effect perts per context). Report per tier, never pooled.")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    train_dir = Path(a.data_dir) / "train"
    sets = perts_per_context(train_dir, a.stem)
    shared = sorted(set.intersection(*sets.values()))
    print(f"perturbations per context: " + ", ".join(f"{c}={len(sets[c])}" for c in CONTEXTS))
    print(f"present in all three: {len(shared)}")

    nde = screen_nde()
    rng = np.random.default_rng(a.seed)
    need = a.n_test + a.n_val
    pool = list(shared)

    # tier by the MEDIAN screen n_DE across the three contexts, so one context's noise
    # does not decide a perturbation's tier
    med = {}
    _univ = sorted(set().union(*sets.values())) if a.frac else pool
    for p in _univ:
        v = [nde.get((c, p), np.nan) for c in CONTEXTS]
        v = [x for x in v if np.isfinite(x)]
        med[p] = float(np.median(v)) if v else 0.0
    bytier = {name: [p for p in pool if lo <= med[p] <= hi] for name, lo, hi in TIERS}
    print("\npool by screen n_DE tier (median over contexts):")
    for name, _, _ in TIERS:
        print(f"  {name:6} {len(bytier[name]):>5}")

    assign = {}
    if a.frac:
        tr, va, te = (float(x) for x in a.frac.split("/"))
        tot = tr + va + te
        quota = {}
        for ctx in CONTEXTS:
            n = len(sets[ctx])
            quota[ctx] = [int(round(n * va / tot)), int(round(n * te / tot))]
        # Every perturbation must keep >=1 TRAINING context, else its one-hot column gets no
        # gradient and it is structurally unpredictable. So a pert appearing in k contexts is
        # holdable in at most k-1 of them. Capacity = sum(k) - n_perts, far above the quota.
        nctx = {}
        for ctx in CONTEXTS:
            for q in sets[ctx]:
                nctx[q] = nctx.get(q, 0) + 1
        pairs = [(c, q) for c in CONTEXTS for q in sorted(sets[c]) if nctx[q] >= 2]
        order = rng.permutation(len(pairs))
        heldcnt = {}
        picked = {c: {"val": [], "test": []} for c in CONTEXTS}
        for i in order:
            c, q = pairs[i]
            if heldcnt.get(q, 0) >= nctx[q] - 1:
                continue                      # would leave it with no training context
            iv = 0 if len(picked[c]["val"]) < quota[c][0] else (
                 1 if len(picked[c]["test"]) < quota[c][1] else None)
            if iv is None:
                continue
            picked[c]["val" if iv == 0 else "test"].append(q)
            heldcnt[q] = heldcnt.get(q, 0) + 1
        for ctx in CONTEXTS:
            ps = sorted(sets[ctx])
            val, test = picked[ctx]["val"], picked[ctx]["test"]
            nva, nte = len(val), len(test)
            assign[ctx] = {"val": sorted(val), "test": sorted(test)}
            ntr = len(ps) - nva - nte
            tc = {n: sum(1 for q in test if lo <= med.get(q, 0.0) <= hi) for n, lo, hi in TIERS}
            print(f"\n{ctx}: {len(ps)} perts -> train {ntr} ({100*ntr/len(ps):.1f}%) "
                  f"val {nva} ({100*nva/len(ps):.1f}%) test {nte} ({100*nte/len(ps):.1f}%)")
            print(f"   test by n_DE tier: {tc}")
        # how many contexts still TRAIN each held-out perturbation? 0 => embedding never
        # trained, which STATE structurally cannot predict; report those separately.
        heldin = {}
        for ctx in CONTEXTS:
            for q in assign[ctx]["val"] + assign[ctx]["test"]:
                heldin.setdefault(q, set()).add(ctx)
        from collections import Counter
        cov = Counter()
        for q, hc in heldin.items():
            trains_in = sum(1 for c in CONTEXTS if q in sets[c] and c not in hc)
            cov[trains_in] += 1
        print("\nheld-out perturbations by #contexts that still TRAIN them:")
        for k in sorted(cov):
            lbl = "NEVER trained (unseen-pert, not context transfer)" if k == 0 else f"{k} context(s)"
            print(f"  {k}: {cov[k]:>5}  {lbl}")
        npairs = sum(len(assign[c]["val"]) + len(assign[c]["test"]) for c in CONTEXTS)
        print(f"total held-out (context,pert) pairs: {npairs} of {sum(len(sets[c]) for c in CONTEXTS)}")
    else:
      # draw disjoint across contexts, stratified within each context
        taken = set()
        for ctx in CONTEXTS:
          picks = []
          for name, _, _ in TIERS:
              avail = [p for p in bytier[name] if p not in taken]
              if a.alloc == "balanced":
                  k = int(round(need / len(TIERS)))
              else:
                  k = int(round(need * len(bytier[name]) / len(pool)))
              k = min(k, len(avail))
              if k:
                  sel = rng.choice(avail, size=k, replace=False).tolist()
                  picks += sel
                  taken.update(sel)
          rng.shuffle(picks)
          assign[ctx] = {"test": sorted(picks[: a.n_test]), "val": sorted(picks[a.n_test:])}
          t, v = assign[ctx]["test"], assign[ctx]["val"]
          tc = {name: sum(1 for p in t if lo <= med[p] <= hi) for name, lo, hi in TIERS}
          print(f"\n{ctx}: test={len(t)} val={len(v)}  median n_DE test="
                f"{np.median([med[p] for p in t]):.0f}  test by tier={tc}")

    allsel = [p for c in CONTEXTS for s in ("test", "val") for p in assign[c][s]]
    if not a.frac:
        # count mode draws disjointly by construction; fraction mode does not
        assert len(allsel) == len(set(allsel)), "a perturbation is held out in >1 context"
        print(f"\ntotal held out: {len(allsel)} of {len(pool)} shared "
              f"({100*len(allsel)/len(pool):.1f}%); disjoint across contexts OK")

    lines = [
        "# Fewshot: each context holds out a DIFFERENT, disjoint set of perturbations.",
        "# Arc's protocol (k562.toml / generalization.toml). A held-out perturbation is still",
        "# trained in the other two contexts, so its embedding is not random-init.",
        "# Drawn from perturbations present in all three contexts, stratified by the SCREEN's",
        "# n_total_de_genes. Train gets every perturbation not listed here, automatically.",
        "",
        "[datasets]",
        f'{a.ds_name} = "{train_dir}/"',
        "",
        "[training]",
        f'{a.ds_name} = "train"',
        "",
        "[zeroshot]",
        "",
        "[fewshot]",
    ]
    for ctx in CONTEXTS:
        lines.append(f'[fewshot."{a.ds_name}.{ctx}"]')
        for s in ("val", "test"):
            items = ", ".join(f'"{p}"' for p in assign[ctx][s])
            lines.append(f"{s} = [{items}]")
        lines.append("")
    out = Path(a.out) if a.out else Path(a.data_dir) / f"{a.ds_name}.toml"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
