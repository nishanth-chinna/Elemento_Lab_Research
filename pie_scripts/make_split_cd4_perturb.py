#!/usr/bin/env python
"""Write PIE train.json / val.json for a preprocessed dataset dir.

Held-out perturbations are held out in EVERY context, so a gene in val is never seen in
another context during training. Stratified by DE effect tier so val is not all inert.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path("/athena/cayuga_0014/scratch/nic4030")
DE_STATS = ROOT / "data/marson2025_data/GWCD4i.DE_stats.h5ad"
TIERS = (">10 DE genes", "2-10 DE genes", "1 DE gene")


def tier_map(de_stats: Path) -> dict[str, str]:
    """pert -> coarsest effect tier seen in any condition ('>10 DE genes' wins)."""
    import h5py

    with h5py.File(de_stats, "r") as f:

        def col(name):
            g = f[f"obs/{name}"]
            if isinstance(g, h5py.Group):
                cats = np.array(
                    [x.decode() if isinstance(x, bytes) else str(x) for x in g["categories"][:]]
                )
                return cats[g["codes"][:]]
            return g[:]

        pert, cat = col("target_contrast_gene_name"), col("n_total_genes_category")
    rank = {t: i for i, t in enumerate(TIERS)}
    best: dict[str, str] = {}
    for p, c in zip(pert, cat):
        if c not in rank:
            continue
        if p not in best or rank[c] < rank[best[p]]:
            best[p] = c
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preprocessed", required=True, help="dir holding meta.json + *_ids.npy")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--de-stats", default=str(DE_STATS))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    pdir = Path(a.preprocessed)
    meta = json.loads((pdir / "meta.json").read_text())
    dataset = meta["dataset"]
    if "." in dataset:
        raise SystemExit(f"dataset name {dataset!r} contains '.', which split keys cannot encode")
    ctx_names = {v: k for k, v in meta["context_to_id"].items()}
    pert_names = {v: k for k, v in meta["pert_to_id"].items()}

    ctx_ids = np.load(pdir / "ctx_ids.npy")
    pert_ids = np.load(pdir / "pert_ids.npy")
    if ctx_ids.shape != pert_ids.shape:
        raise SystemExit(f"ctx_ids {ctx_ids.shape} != pert_ids {pert_ids.shape}")

    # the (context, pert) pairs that actually have a label row
    pairs: dict[str, set[str]] = {}
    for c, p in zip(ctx_ids.tolist(), pert_ids.tolist()):
        pairs.setdefault(ctx_names[c], set()).add(pert_names[p])
    all_perts = sorted(set().union(*pairs.values())) if pairs else []
    print(f"{dataset}: {len(pairs)} contexts, {len(all_perts)} distinct perturbations")
    for k in sorted(pairs):
        print(f"   {k:12} {len(pairs[k]):>6} perturbations")

    tiers = tier_map(Path(a.de_stats)) if Path(a.de_stats).exists() else {}
    if not tiers:
        print("WARNING: no DE_stats tiers available; splitting without stratification")

    # choose the held-out set once, stratified, applied to every context
    rng = np.random.default_rng(a.seed)
    by_tier: dict[str, list[str]] = {}
    for p in all_perts:
        by_tier.setdefault(tiers.get(p, "unknown"), []).append(p)
    val: set[str] = set()
    for tier in sorted(by_tier):
        members = sorted(by_tier[tier])
        n = int(round(len(members) * a.val_frac))
        pick = rng.choice(members, size=n, replace=False).tolist() if n else []
        val.update(pick)
        print(f"   tier {tier:16} {len(members):>6} perts -> {len(pick):>5} held out")

    train_split = {
        f"{dataset}.{ctx}": sorted(ps - val) for ctx, ps in sorted(pairs.items()) if ps - val
    }
    val_split = {
        f"{dataset}.{ctx}": sorted(ps & val) for ctx, ps in sorted(pairs.items()) if ps & val
    }

    # a perturbation must never appear in both files
    tr = {(k, p) for k, ps in train_split.items() for p in ps}
    va = {(k, p) for k, ps in val_split.items() for p in ps}
    assert not (tr & va), "train/val overlap"
    assert not ({p for _, p in tr} & {p for _, p in va}), "a perturbation is in both files"

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, payload in (("train.json", train_split), ("val.json", val_split)):
        path = out / name
        if path.exists() and not a.overwrite:
            raise SystemExit(f"{path} exists; pass --overwrite")
        path.write_text(json.dumps(payload, indent=1, sort_keys=True))
        rows = sum(len(v) for v in payload.values())
        print(f"wrote {path}  ({len(payload)} keys, {rows} (context, pert) rows)")


if __name__ == "__main__":
    main()
