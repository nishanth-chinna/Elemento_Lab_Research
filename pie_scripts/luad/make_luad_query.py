#!/usr/bin/env python
"""Query file for `pie infer`: which perturbations to predict, in each LUAD context.

Format is a split file, {"dataset.context": [perts]}, and the context must exist in the
controls-only dir (datamodule.rows_from_query).

  --scope model      every perturbation the model knows (default)
  --scope allscreen  every gene the screen targets, not just PIE's train vocab

PIE has no learned perturbation embedding: identity comes from gene-keyed knowledge sources
(esm2 / ncbi_text / string_space / depmap_gene_effect), and rows_from_query validates only
dataset+context. So under --scope allscreen an unseen perturbation is still scorable, as long
as a source carries that gene; genes carried by too few sources are dropped and reported.
"""
from __future__ import annotations
import os
import argparse, json
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
GENE_SOURCES = ("esm2", "ncbi_text", "string_space", "depmap_gene_effect")


def source_keys(sources_dir: Path, name: str) -> set[str]:
    m = json.loads((sources_dir / name / "meta.json").read_text())
    keys = set(m.get("keys", []))
    ali = sources_dir / name / "aliases.yaml"
    if ali.exists():
        import re
        for line in ali.read_text().splitlines():
            mm = re.match(r"^\s*([A-Za-z0-9._-]+)\s*:\s*([A-Za-z0-9._-]+)", line)
            if mm and mm.group(2) in keys:
                keys.add(mm.group(1))
    return keys


def screen_targets(de_stats: Path, gate: str) -> set[str]:
    import h5py
    from anndata.io import read_elem
    with h5py.File(de_stats, "r") as f:
        obs = read_elem(f["obs"])
    if gate == "measurable":
        obs = obs[(obs.ontarget_effect_category == "on-target KD") & (obs.target_baseMean > 10)]
    elif gate == "ontarget":
        obs = obs[obs.ontarget_effect_category == "on-target KD"]
    elif gate != "all":
        raise SystemExit(f"unknown --gate {gate}")
    return set(obs.target_contrast_gene_name.astype(str))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--luad-preprocessed", required=True, help="controls-only LUAD dir")
    ap.add_argument("--model-preprocessed", default=None,
                    help="dir whose pert vocab to predict; required for --scope model, and "
                         "under --scope allscreen its vocab is unioned in and reported as 'seen'")
    ap.add_argument("--scope", default="model", choices=["model", "allscreen"])
    ap.add_argument("--contexts", nargs="*", default=None, help="default: all LUAD contexts")
    ap.add_argument("--out", required=True)
    # --scope allscreen only
    ap.add_argument("--de-stats", default=str(ROOT / "data/cd4_perturb_data/GWCD4i.DE_stats.h5ad"))
    ap.add_argument("--sources", default=str(ROOT / "data/pie_data/sources"))
    ap.add_argument("--gate", default="all", choices=["all", "ontarget", "measurable"])
    ap.add_argument("--min-sources", type=int, default=1,
                    help="drop a gene carried by fewer than this many gene-keyed sources")
    a = ap.parse_args()

    if a.scope == "model" and not a.model_preprocessed:
        raise SystemExit("--scope model requires --model-preprocessed")

    lm = json.loads((Path(a.luad_preprocessed) / "meta.json").read_text())
    ds = lm["dataset"]
    ctxs = a.contexts or sorted(lm["context_to_id"])
    missing = [c for c in ctxs if c not in lm["context_to_id"]]
    if missing:
        raise SystemExit(f"contexts not in {ds}: {missing}")

    seen: set[str] = set()
    if a.model_preprocessed:
        seen = set(json.loads((Path(a.model_preprocessed) / "meta.json").read_text())["pert_to_id"])

    if a.scope == "model":
        keep, dropped, cov, want = sorted(seen), [], {}, seen
    else:
        want = screen_targets(Path(a.de_stats), a.gate) | seen
        sdir = Path(a.sources)
        cov = {n: source_keys(sdir, n) for n in GENE_SOURCES}
        n_src = {g: sum(g in k for k in cov.values()) for g in want}
        keep = sorted(g for g in want if n_src[g] >= a.min_sources)
        dropped = sorted(want - set(keep))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({f"{ds}.{c}": keep for c in ctxs}, indent=1, sort_keys=True))

    print(f"wrote {a.out}")
    print(f"  dataset {ds}, contexts {ctxs}")
    if a.scope == "allscreen":
        print(f"  gate={a.gate}  screen targets + train vocab = {len(want):,}")
        for n in GENE_SOURCES:
            print(f"    {n:<22} covers {len(cov[n] & want):,}")
        print(f"  kept {len(keep):,} (>= {a.min_sources} source), dropped {len(dropped):,}")
        if seen:
            k = set(keep)
            print(f"  of the kept: {len(k & seen):,} seen in training, {len(k - seen):,} UNSEEN")
    print(f"  {len(keep):,} perturbations x {len(ctxs)} contexts = {len(keep)*len(ctxs):,} rows")
    if dropped[:10]:
        print(f"  dropped e.g. {dropped[:10]}")


if __name__ == "__main__":
    main()
