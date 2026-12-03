#!/usr/bin/env python
"""
Label each transported cell with the LUAD state it landed in, then optionally subset.

Why this instead of restricting the OT target: fitting the map onto Exh+Pre-exh only
(3002 of 79854 cells) forces every source cell into the exhausted compartment, because
balanced OT must place all source mass on the available target mass. That makes the
composition diagnostic vacuous and, measured on ot_nopca_exh_reg001, drives the plan to
perplexity 4.2 with the discriminator AUC moving away from 0.5 rather than toward it.

Mapping to ALL of LUAD and filtering afterwards keeps the composition meaningful -- a cell
lands in the exhausted region because the map put it there, not because it had nowhere
else to go -- and the exhausted subset becomes a readout rather than a constraint.

Assignment is a k-NN vote over the real LUAD cells in the transport space, the same
construction `neighbour_composition` already uses for the aggregate, kept per cell so it
can be filtered. `conf` is the vote fraction for the winning label and `dist` the mean
distance to the k neighbours; a cell that lands between states has low conf, and one that
lands outside the LUAD manifold entirely has large dist even if conf is high.

    python assign_transported_state.py --run results/ot_nopca_all_reg001
    python assign_transported_state.py --run ... --keep exh --min-conf 0.5 --write-subset
"""
import argparse
import os

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

ROOT = "/athena/cayuga_0014/scratch/nic4030"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--condition", default="stim8hr")
    ap.add_argument("--which", default="ctrl", choices=["ctrl", "perturbed"],
                    help="which transported object to label")
    ap.add_argument("-k", type=int, default=15)
    ap.add_argument("--keep", default=None,
                    help="substring of the LUAD state to subset to, e.g. 'exh'")
    ap.add_argument("--min-conf", type=float, default=0.0,
                    help="drop cells whose winning label has a vote fraction below this")
    ap.add_argument("--max-dist-pct", type=float, default=100.0,
                    help="drop cells whose mean neighbour distance is above this percentile "
                         "of the distribution; guards cells that landed off-manifold")
    ap.add_argument("--write-subset", action="store_true")
    args = ap.parse_args()

    f = (f"{args.run}/transported_{args.condition}_ctrl_to_luad.h5ad" if args.which == "ctrl"
         else f"{args.run}/transported_perturbed_{args.condition}.h5ad")
    tr = ad.read_h5ad(f)
    P = tr.obsm["X_pca_transported"]
    genes = list(tr.var_names)
    print(f"{os.path.basename(f)}: {tr.shape}, transported coords {P.shape}")

    luad = sc.read_h5ad(f"{ROOT}/data/CD4_LUAD_data/CD4_raw_data.h5ad")
    col = next((c for c in ("cell_type_fine", "cell_type") if c in luad.obs), None)
    if col is None:
        raise SystemExit("LUAD object has no cell_type column")
    luad = luad[:, [g for g in genes if g in set(luad.var_names)]].copy()
    luad.X = luad.layers["counts"].copy() if "counts" in luad.layers else luad.X.copy()
    sc.pp.normalize_total(luad, target_sum=1e4)
    sc.pp.log1p(luad)
    Xt = luad.X
    Xt = np.asarray(Xt.todense() if sp.issparse(Xt) else Xt, dtype=np.float32)
    Zt = (Xt - Xt.mean(0)) / (Xt.std(0) + 1e-8)
    labels = luad.obs[col].astype(str).values
    print(f"luad {Zt.shape}, labelling on '{col}' ({len(set(labels))} states)")

    nn = NearestNeighbors(n_neighbors=args.k).fit(Zt)
    dist, idx = nn.kneighbors(P)
    votes = labels[idx]
    won, conf = [], []
    for row in votes:
        v, c = np.unique(row, return_counts=True)
        j = c.argmax()
        won.append(v[j]); conf.append(c[j] / len(row))
    out = pd.DataFrame({"state": won, "conf": conf, "dist": dist.mean(1)}, index=tr.obs_names)
    for c in tr.obs.columns:
        out[c] = tr.obs[c].values

    print(f"\ncomposition of the transported cells (k={args.k} vote):")
    comp = out.state.value_counts(normalize=True)
    ref = pd.Series(labels).value_counts(normalize=True)
    print(f"  {'state':22s} {'transported':>12s} {'LUAD actual':>12s} {'diff':>7s}")
    for s in comp.index:
        print(f"  {s[:22]:22s} {comp[s]:>12.3f} {ref.get(s, 0):>12.3f} "
              f"{comp[s]-ref.get(s, 0):>+7.3f}")
    print(f"  composition L1 vs LUAD: {float(np.abs(comp - ref.reindex(comp.index).fillna(0)).sum()):.3f}")
    print(f"  mean vote confidence {out.conf.mean():.3f}; "
          f"cells with conf < 0.5: {int((out.conf < 0.5).sum())} of {len(out)}")

    p = f"{args.run}/transported_{args.which}_{args.condition}_state.csv"
    out.to_csv(p)
    print(f"\nwrote {p}")

    if args.keep:
        m = out.state.str.lower().str.contains(args.keep.lower()).values
        m &= (out.conf >= args.min_conf).values
        if args.max_dist_pct < 100:
            m &= (out.dist <= np.percentile(out.dist, args.max_dist_pct)).values
        print(f"\nsubset '{args.keep}' (conf >= {args.min_conf}, "
              f"dist <= p{args.max_dist_pct:g}): {int(m.sum())} of {len(out)} cells "
              f"({100*m.mean():.1f}%)")
        if m.sum() and args.write_subset:
            sub = tr[m].copy()
            sub.obs["luad_state"] = out.state.values[m]
            sub.obs["luad_state_conf"] = out.conf.values[m]
            q = f"{args.run}/transported_{args.which}_{args.condition}_{args.keep}.h5ad"
            sub.write_h5ad(q)
            print(f"  wrote {q}  {sub.shape}")


if __name__ == "__main__":
    main()
