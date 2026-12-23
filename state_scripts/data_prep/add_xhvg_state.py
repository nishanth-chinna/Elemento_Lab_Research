#!/usr/bin/env python
"""Add obsm["X_hvg"] to the STATE h5ads, matching how Arc trains ST.

Arc's `state tx preprocess_train --num_hvgs 2000` stores an HVG matrix in
obsm["X_hvg"] and trains with data.kwargs.embed_key=X_hvg; X stays the full
normalized matrix and remains the decoder target under output_space=all. Our
h5ads had no obsm at all, so ST was fed all 10,357 genes as input features.

  --stage hvg    pick the HVG set once, from train, shared by all 9 files
  --stage build  copy each h5ad to OUT_DIR and add obsm/X_hvg

Writes a NEW directory; the existing cd4_perturb_wide_cs_sorted files are not touched.
Row order is preserved, so use_consecutive_loading stays valid.
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
# The 40 published readouts (PUB39 + the paper's checkpoint set + ENTPD1) are read from the
# scGPT preprocessing script so the two gene spaces cannot drift apart. They are forced into
# X_hvg: with embed_key=X_hvg these are the INPUT features, and a readout gene absent here
# means the encoder never sees its basal level.
_PREP = ROOT / "scripts/cd4_perturb_scripts/data_prep/preprocess_cd4_perturb.py"


def protected_readouts():
    import re
    src = _PREP.read_text()
    out = []
    for name in ("PUB39_READOUT", "REG8_READOUT"):
        m = re.search(name + r"\s*=\s*\[(.*?)\]", src, re.S)
        if m is None:
            sys.exit(f"FATAL: {name} not found in {_PREP}")
        out += re.findall(r'"([^"]+)"', m.group(1))
    return list(dict.fromkeys(out))
SRC = ROOT / "data/state_data/cd4_perturb_wide_cs_sorted"
CONTEXTS = ["rest", "stim8hr", "stim48hr"]
SPLITS = ["train", "val", "test"]
CHUNK = 50000


def fname(split, ctx):
    return f"cd4_perturb_wide_cs_sorted_{split}_{ctx}.h5ad"


def read_rows(f, lo, hi, ngene):
    """Dense block of rows [lo, hi) from a CSR-encoded X group."""
    X = f["X"]
    ip = X["indptr"][lo : hi + 1]
    a, b = int(ip[0]), int(ip[-1])
    m = sp.csr_matrix(
        (X["data"][a:b], X["indices"][a:b], ip - ip[0]),
        shape=(hi - lo, ngene),
    )
    return m


def stage_hvg(out_path, n_top, per_ctx):
    import scanpy as sc
    import anndata as ad

    rng = np.random.default_rng(0)
    parts = []
    for ctx in CONTEXTS:
        p = SRC / "train" / fname("train", ctx)
        with h5py.File(p, "r") as f:
            n = int(f["X"].attrs["shape"][0])
            g = int(f["X"].attrs["shape"][1])
            genes = np.array([x.decode() for x in f["var/_index"][:]])
            take = min(per_ctx, n)
            # contiguous blocks, not scattered rows: these files are sorted by
            # (cell_type, pert) and random row reads cost ~28x on Lustre
            nblk = 40
            starts = rng.choice(max(1, n - take // nblk), size=nblk, replace=False)
            blocks = [read_rows(f, int(s), int(min(s + take // nblk, n)), g) for s in starts]
        M = sp.vstack(blocks).tocsr()
        a = ad.AnnData(X=M)
        a.var_names = genes
        a.obs["cell_type"] = ctx
        parts.append(a)
        print(f"  {ctx}: sampled {M.shape[0]} cells", flush=True)
    A = ad.concat(parts)
    A.obs["cell_type"] = A.obs["cell_type"].astype("category")
    A.uns["log1p"] = {"base": None}
    prot = protected_readouts()
    absent = [g for g in prot if g not in set(A.var_names)]
    if absent:
        sys.exit(f"FATAL: protected readouts absent from the gene space: {absent}")
    # n_top by variance UNION the readouts -- landing a little over n_top is fine and
    # matches how the scGPT space was built (HVG + perturbed + published, no trimming)
    sc.pp.highly_variable_genes(A, n_top_genes=n_top, flavor="seurat",
                                batch_key="cell_type", subset=False)
    hv_only = A.var_names[A.var["highly_variable"]].tolist()
    already = [g for g in prot if g in set(hv_only)]
    hv = list(dict.fromkeys(hv_only + prot))
    print(f"HVGs by variance: {len(hv_only)}; protected readouts: {len(prot)} "
          f"({len(already)} already HVG); union: {len(hv)} of {A.n_vars}", flush=True)
    missing = [g for g in prot if g not in set(hv)]
    if missing:
        sys.exit(f"FATAL: protected readouts lost from X_hvg: {missing}")
    Path(out_path).write_text("\n".join(hv) + "\n")
    print(f"wrote {out_path}")


def stage_build(hvg_path, out_dir):
    hv = [l.strip() for l in Path(hvg_path).read_text().split("\n") if l.strip()]
    out_dir = Path(out_dir)
    for split in SPLITS:
        (out_dir / split).mkdir(parents=True, exist_ok=True)
        for ctx in CONTEXTS:
            src = SRC / split / fname(split, ctx)
            dst = out_dir / split / fname(split, ctx)
            if dst.exists():
                print(f"skip existing {dst}", flush=True)
                continue
            tmp = dst.with_suffix(".h5ad.tmp")
            with h5py.File(src, "r") as fi, h5py.File(tmp, "w") as fo:
                for k, v in fi.attrs.items():
                    fo.attrs[k] = v
                for key in fi:
                    fi.copy(fi[key], fo, name=key)
                genes = np.array([x.decode() for x in fi["var/_index"][:]])
                gi = {g: i for i, g in enumerate(genes)}
                missing = [g for g in hv if g not in gi]
                if missing:
                    sys.exit(f"FATAL: {len(missing)} HVGs absent from {src}: {missing[:5]}")
                cols = np.array([gi[g] for g in hv])
                n = int(fi["X"].attrs["shape"][0])
                g = int(fi["X"].attrs["shape"][1])
                om = fo.require_group("obsm")
                om.attrs["encoding-type"] = "dict"
                om.attrs["encoding-version"] = "0.1.0"
                d = om.create_dataset("X_hvg", shape=(n, len(hv)), dtype="float32",
                                      chunks=(min(4096, n), len(hv)))
                d.attrs["encoding-type"] = "array"
                d.attrs["encoding-version"] = "0.2.0"
                for i in range(0, n, CHUNK):
                    j = min(i + CHUNK, n)
                    d[i:j] = read_rows(fi, i, j, g)[:, cols].toarray()
                    if (i // CHUNK) % 10 == 0:
                        print(f"    {dst.name} {j}/{n}", flush=True)
            tmp.rename(dst)
            print(f"  wrote {dst}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["hvg", "build"])
    ap.add_argument("--hvg-list", default=str(ROOT / "data/state_data/cd4_perturb_wide_hvg2000.txt"))
    ap.add_argument("--out-dir", default=str(ROOT / "data/state_data/cd4_perturb_wide_cs_hvg"))
    ap.add_argument("--n-top", type=int, default=2000)
    ap.add_argument("--per-ctx", type=int, default=200000)
    a = ap.parse_args()
    if a.stage == "hvg":
        stage_hvg(a.hvg_list, a.n_top, a.per_ctx)
    else:
        stage_build(a.hvg_list, a.out_dir)


if __name__ == "__main__":
    main()
