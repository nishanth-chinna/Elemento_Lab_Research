#!/usr/bin/env python
"""Convert a STATE LUAD prediction h5ad into the inputs luad_aucell_rank.py expects.

STATE's own LUAD path scores with SignatureScorer (mean panel expression). PIE's scores
with AUCell. Those are different readouts, so the two models were not comparable. This
emits the parquet + minimal preprocessed dir AUCell reads, so both go through the SAME
rank-based scoring with the same matched null and maxRank sweep.

context = LUAD cell state (Exh / Pre-exh), delta = pert mean - that state's control mean.
"""
import argparse
import json
from pathlib import Path

import numpy as np

CHUNK = 20000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pert-col", default="gene")
    ap.add_argument("--ctx-col", default="cell_type")
    ap.add_argument("--control", default="non-targeting")
    a = ap.parse_args()

    import h5py
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    with h5py.File(a.sim, "r") as f:
        def cat(col):
            g = f[f"obs/{col}"]
            if isinstance(g, h5py.Group):
                c = np.array([x.decode() if isinstance(x, bytes) else str(x)
                              for x in g["categories"][:]])
                return c, g["codes"][:]
            v = g[:]
            c = np.array(sorted({x.decode() if isinstance(x, bytes) else str(x) for x in v}))
            idx = {s: i for i, s in enumerate(c)}
            return c, np.array([idx[x.decode() if isinstance(x, bytes) else str(x)] for x in v])

        pcat, pc = cat(a.pert_col)
        ccat, cc = cat(a.ctx_col)
        genes = [x.decode() if isinstance(x, bytes) else str(x) for x in f["var/_index"][:]]
        X = f["X"]; n, G = X.shape
        key = cc.astype(np.int64) * len(pcat) + pc.astype(np.int64)
        s = np.zeros((len(ccat) * len(pcat), G), np.float64)
        cnt = np.zeros(len(ccat) * len(pcat), np.int64)
        for i in range(0, n, CHUNK):
            j = min(i + CHUNK, n)
            np.add.at(s, key[i:j], X[i:j].astype(np.float64))
            np.add.at(cnt, key[i:j], 1)
    mu = s / np.maximum(cnt, 1)[:, None]
    print(f"{len(pcat)} perturbations x {len(ccat)} contexts, {G:,} genes")

    ci = int(np.where(pcat == a.control)[0][0])
    out = Path(a.out_dir); prep = out / "preprocessed" / "state_luad"
    prep.mkdir(parents=True, exist_ok=True)

    ctrl_rows, rows = [], []
    for k, cx in enumerate(ccat):
        base = k * len(pcat)
        if cnt[base + ci] == 0:
            raise SystemExit(f"no {a.control} cells in context {cx}")
        ctrl = mu[base + ci]
        ctrl_rows.append(ctrl.astype(np.float32))
        for pi, p in enumerate(pcat):
            if pi == ci or cnt[base + pi] == 0:
                continue
            rows.append({"context": str(cx), "perturbation": str(p),
                         "delta_p_pred": (mu[base + pi] - ctrl).astype(np.float32)})
        print(f"  {cx}: {cnt[base+ci]:,} control cells, "
              f"{sum(1 for pi in range(len(pcat)) if pi != ci and cnt[base+pi] > 0)} perturbations")

    np.save(prep / "ctrl_means.npy", np.vstack(ctrl_rows))
    json.dump({"genes": genes, "num_genes": G,
               "context_to_id": {str(c): i for i, c in enumerate(ccat)},
               "num_contexts": len(ccat), "num_rows": len(rows)},
              open(prep / "meta.json", "w"))
    tab = pa.table({"context": pa.array([r["context"] for r in rows]),
                    "perturbation": pa.array([r["perturbation"] for r in rows]),
                    "delta_p_pred": pa.array([r["delta_p_pred"].tolist() for r in rows],
                                             type=pa.list_(pa.float32()))})
    pq.write_table(tab, out / "state_luad_predictions.parquet")
    print(f"\nwrote {out}/state_luad_predictions.parquet ({len(rows)} rows)")
    print(f"wrote {prep}/ (meta.json + ctrl_means.npy)")


if __name__ == "__main__":
    main()
