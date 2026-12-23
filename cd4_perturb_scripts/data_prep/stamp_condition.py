#!/usr/bin/env python
"""Add a categorical `condition` column to an existing h5ad's obs, IN PLACE.

Why this exists: `pie prep` requires ObsConfig.context_col, an obs column naming the PIE
context, and PIE's knockdown filter uses it to split contexts so each is filtered against
its OWN controls. filter_cd4_perturb.py now writes `condition` at merge time, but files
produced before that patch lack it.

Rewriting a 60 GB h5ad to add one column would be absurd, so this edits only the obs group
with h5py: it writes the small categories/codes datasets and updates the dataframe's
`column-order` attribute. X, var and every other obs column are untouched.

Refuses to act if the column already exists, unless --force is given.

  python stamp_condition.py <file.h5ad> --value rest [--column condition]
"""
from __future__ import annotations
import argparse, sys
import h5py, numpy as np


def stamp(path: str, value: str, column: str, force: bool) -> None:
    with h5py.File(path, "r+") as f:
        if "obs" not in f:
            sys.exit(f"{path}: no obs group")
        obs = f["obs"]
        enc = obs.attrs.get("encoding-type")
        if enc != "dataframe":
            sys.exit(f"{path}: obs encoding-type is {enc!r}, expected 'dataframe'")
        if column in obs:
            if not force:
                sys.exit(f"{path}: obs[{column!r}] already exists; pass --force to replace")
            del obs[column]

        # row count comes from the index, which is authoritative
        idx_name = obs.attrs["_index"]
        if isinstance(idx_name, bytes):
            idx_name = idx_name.decode()
        n = obs[idx_name].shape[0]

        g = obs.create_group(column)
        g.attrs["encoding-type"] = "categorical"
        g.attrs["encoding-version"] = "0.2.0"
        g.attrs["ordered"] = np.bool_(False)
        g.create_dataset("categories", data=np.array([value], dtype=h5py.special_dtype(vlen=str)))
        g.create_dataset("codes", data=np.zeros(n, dtype=np.int8))

        order = [c.decode() if isinstance(c, bytes) else str(c)
                 for c in obs.attrs.get("column-order", [])]
        if column not in order:
            order.append(column)
        obs.attrs["column-order"] = np.array(order, dtype=h5py.special_dtype(vlen=str))
        print(f"{path}: obs[{column!r}] = {value!r} over {n:,} rows; "
              f"column-order now {order}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("h5ad")
    ap.add_argument("--value", required=True, help="the context name, e.g. rest")
    ap.add_argument("--column", default="condition")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    stamp(a.h5ad, a.value, a.column, a.force)


if __name__ == "__main__":
    main()
