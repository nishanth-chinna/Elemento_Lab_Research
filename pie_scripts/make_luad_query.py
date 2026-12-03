#!/usr/bin/env python
"""Query file for `pie infer`: every perturbation the model knows, in each LUAD context.

Format is a split file, {"dataset.context": [perts]}, and the context must exist in the
controls-only dir (datamodule.rows_from_query).
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--model-preprocessed", required=True, help="dir whose pert vocab to predict")
ap.add_argument("--luad-preprocessed", required=True, help="controls-only LUAD dir")
ap.add_argument("--out", required=True)
ap.add_argument("--contexts", nargs="*", default=None, help="default: all LUAD contexts")
a = ap.parse_args()

mm = json.loads((Path(a.model_preprocessed) / "meta.json").read_text())
lm = json.loads((Path(a.luad_preprocessed) / "meta.json").read_text())
perts = sorted(mm["pert_to_id"])
ds = lm["dataset"]
ctxs = a.contexts or sorted(lm["context_to_id"])
missing = [c for c in ctxs if c not in lm["context_to_id"]]
if missing:
    raise SystemExit(f"contexts not in {ds}: {missing}")
query = {f"{ds}.{c}": perts for c in ctxs}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(query, indent=1, sort_keys=True))
print(f"wrote {a.out}")
print(f"  dataset {ds}, contexts {ctxs}")
print(f"  {len(perts)} perturbations x {len(ctxs)} contexts = {len(perts)*len(ctxs)} rows")
