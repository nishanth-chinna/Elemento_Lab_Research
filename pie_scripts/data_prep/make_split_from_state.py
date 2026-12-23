#!/usr/bin/env python
"""Give PIE the SAME per-context 70/15/15 split STATE uses, so the two are comparable.

PIE's perturbation set is a strict SUBSET of STATE's in every context, so PIE can simply
inherit STATE's assignment: a (context, perturbation) pair held out for PIE is then the same
pair held out for STATE, with the same label. Metrics restricted to the shared pairs are
directly comparable.

Two things need handling:

  repair   A perturbation may exist in 3 STATE contexts but only 2 PIE contexts. If STATE
           held it out in 2, PIE would have it held out in ALL of its own contexts and its
           embedding would never train. Those pairs are moved back to train (PIE-side only),
           which is why PIE's fractions land a little off 70/15/15.
  test     `pie` reads only train.json and val.json (pie/data/splits.py: SPLIT_FILES), so
           test.json is written for `pie eval split_path=...` rather than for training.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import toml

ROOT = Path(__file__).resolve().parents[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-toml",
                    default=str(ROOT / "data/state_data/cd4_perturb_wide_cs_hvg/cd4_perturb_wide_fs701515.toml"))
    ap.add_argument("--preprocessed",
                    default=str(ROOT / "data/pie_data/cd4_perturb_wide_sorted/preprocessed/cd4_perturb"))
    ap.add_argument("--out-dir",
                    default=str(ROOT / "data/pie_data/cd4_perturb_wide_sorted/splits_fs701515"))
    ap.add_argument("--dataset", default="cd4_perturb")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    P = Path(a.preprocessed)
    meta = json.loads((P / "meta.json").read_text())
    ctxn = {v: k for k, v in meta["context_to_id"].items()}
    pertn = {v: k for k, v in meta["pert_to_id"].items()}
    cid = np.load(P / "ctx_ids.npy")
    pid = np.load(P / "pert_ids.npy")
    present = {}
    for c, p in zip(cid.tolist(), pid.tolist()):
        present.setdefault(ctxn[c], set()).add(pertn[p])
    CTX = sorted(present)
    print("PIE perturbations per context: " + ", ".join(f"{c}={len(present[c])}" for c in CTX))

    fs = {k.split(".", 1)[1]: v for k, v in toml.load(a.state_toml)["fewshot"].items()}
    missing = [c for c in CTX if c not in fs]
    if missing:
        raise SystemExit(f"FATAL: STATE toml has no fewshot block for {missing}")

    # inherit
    assign = {c: {"val": set(fs[c]["val"]) & present[c],
                  "test": set(fs[c]["test"]) & present[c]} for c in CTX}

    # repair: every perturbation must keep >=1 PIE training context
    rng = np.random.default_rng(a.seed)
    held = {}
    for c in CTX:
        for p in assign[c]["val"] | assign[c]["test"]:
            held.setdefault(p, []).append(c)
    nrep = 0
    for p, hc in held.items():
        own = [c for c in CTX if p in present[c]]
        if len(hc) >= len(own):                      # no training context left
            free = rng.choice(sorted(hc))            # send one back to train
            assign[free]["val"].discard(p)
            assign[free]["test"].discard(p)
            nrep += 1
    print(f"repaired {nrep} perturbations that would have had no PIE training context")

    train, val, test = {}, {}, {}
    for c in CTX:
        v, t = assign[c]["val"], assign[c]["test"]
        tr = present[c] - v - t
        k = f"{a.dataset}.{c}"
        train[k] = sorted(tr); val[k] = sorted(v); test[k] = sorted(t)
        n = len(present[c])
        print(f"  {c}: train {len(tr)} ({100*len(tr)/n:.1f}%)  "
              f"val {len(v)} ({100*len(v)/n:.1f}%)  test {len(t)} ({100*len(t)/n:.1f}%)")

    cov = Counter()
    held2 = {}
    for c in CTX:
        for p in set(val[f'{a.dataset}.{c}']) | set(test[f'{a.dataset}.{c}']):
            held2.setdefault(p, set()).add(c)
    for p, hc in held2.items():
        cov[sum(1 for c in CTX if p in present[c] and c not in hc)] += 1
    print("\nheld-out perturbations by #PIE contexts still training them:")
    for k in sorted(cov):
        print(f"  {k}: {cov[k]:>5}" + ("   <-- STILL BROKEN" if k == 0 else ""))
    if cov.get(0):
        raise SystemExit("FATAL: repair failed")

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    for name, d in (("train", train), ("val", val), ("test", test)):
        f = out / f"{name}.json"
        f.write_text(json.dumps(d, indent=1))
        print(f"wrote {f}  ({sum(len(x) for x in d.values())} rows)")
    print("\nNOTE: pie trains on train.json + val.json only; evaluate test.json with\n"
          f"  pie eval split_path={out}/test.json row_set=test")


if __name__ == "__main__":
    main()
