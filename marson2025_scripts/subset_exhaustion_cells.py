"""Subset the RAW assigned_guide files to cells detecting >=k of the exhaustion panel.

This operates at the START of the pipeline, on D*_<condition>.assigned_guide.h5ad, before
condition splitting and perturbation filtering -- not on the preprocessed output.

Those files are ~2.8M cells x 18,130 genes with ~12.8 BILLION nonzeros each, so nothing is
loaded whole. The scan streams CSR row blocks and counts panel hits with np.isin plus
reduceat; a per-cell Python loop does not finish.

WHAT THE FILTER ACTUALLY SELECTS. "Detects k of these genes" is substantially a
sequencing-depth filter. Measured on D1_Stim48hr:

    k   median n_genes   median counts   % of cells
    0        2,988           5,843          7.3
    2        5,090          15,164         37.8
    4        5,907          21,460          8.3
    6        6,447          28,122          0.07

Spearman(k, n_genes) = +0.364, and a k=6 cell carries 4.8x the counts of a k=0 cell. So
--min-k 6 selects the deepest ~0.1% of cells, not the most exhausted. 4 is the practical
maximum, and --match-depth is there so any downstream difference is not just library size.

SELECTION INDUCES ANTI-CORRELATION. Conditioning on the sum of a gene set makes its members
negatively correlated within the selected cells (Berkson's paradox): mean pairwise
co-expression among the six goes +0.059 (all cells) -> -0.031 (k>=2) -> -0.042 (k>=3). Do
NOT use a subset built this way to study co-regulation among the panel genes.

DETECTION IS CONDITION-DEPENDENT (raw files, 60k cells sampled per file):
    gene      Rest   Stim8hr  Stim48hr          Stim48hr detects the most overall.
    HAVCR2   48.8%    70.6%     74.4%           Rest is unusable for this panel.
    CTLA4     8.6%    54.3%     72.4%           TOX never exceeds 5.9% in any condition.
    PDCD1     2.1%    29.5%     15.5%
    ENTPD1    3.8%     5.9%     22.9%
    TIGIT     3.3%     9.2%     14.2%
    TOX       2.8%     4.0%      5.9%

    python subset_exhaustion_cells.py --condition Stim48hr --min-k 4 --report
    python subset_exhaustion_cells.py --condition Stim48hr --min-k 4 --out sub.h5ad
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
import h5py
import scipy.sparse as sp

PANEL = ["PDCD1", "TIGIT", "CTLA4", "HAVCR2", "ENTPD1", "TOX"]
RAW = "/athena/cayuga_0014/scratch/nic4030/data/marson2025_data"


def panel_cols(h5, panel):
    gn = np.array([x.decode() if isinstance(x, bytes) else str(x)
                   for x in h5["var/gene_name"][:]])
    return {g: int(np.where(gn == g)[0][0]) for g in panel if (gn == g).sum() == 1}, gn


def scan(path, panel, chunk=200_000):
    """Stream the file and return per-cell k and depth. Never loads X."""
    with h5py.File(path, "r") as f:
        col, _ = panel_cols(f, panel)
        want = np.array(sorted(col.values()))
        n = int(f["X"].attrs["shape"][0])
        indptr = f["X/indptr"]
        ind = f["X/indices"]
        k = np.zeros(n, dtype=np.int8)
        hits = np.zeros((n, len(want)), dtype=bool)
        pos_of = {c: i for i, c in enumerate(want)}
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            ip = indptr[s:e + 1]
            blk = ind[ip[0]:ip[-1]]
            off = (ip - ip[0]).astype(np.int64)
            m = np.isin(blk, want)                       # vectorised, no per-cell loop
            # per-cell count of panel hits
            cs = np.concatenate(([0], np.cumsum(m)))
            k[s:e] = (cs[off[1:]] - cs[off[:-1]]).astype(np.int8)
            # which genes, for the per-gene report
            idx = np.where(m)[0]
            if len(idx):
                cell = np.searchsorted(off, idx, side="right") - 1
                for c, gi in zip(blk[idx], cell):
                    hits[s + gi, pos_of[c]] = True
        depth = (f["obs/n_genes_by_counts"][:] if "n_genes_by_counts" in f["obs"]
                 else np.zeros(n))
        lowq = (f["obs/low_quality"][:] if "low_quality" in f["obs"]
                else np.zeros(n, bool))
        inv = {v: g for g, v in col.items()}
        names = [inv[c] for c in want]
    return k, depth, lowq, hits, names


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, choices=["Rest", "Stim8hr", "Stim48hr"])
    ap.add_argument("--raw-dir", default=RAW)
    ap.add_argument("--panel", default=",".join(PANEL))
    ap.add_argument("--min-k", type=int, default=4)
    ap.add_argument("--drop-low-quality", action="store_true", default=True)
    ap.add_argument("--keep-low-quality", dest="drop_low_quality", action="store_false")
    ap.add_argument("--report", action="store_true", help="scan and report only")
    ap.add_argument("--out", default=None, help="h5ad to write (one file, donors concatenated)")
    ap.add_argument("--chunk", type=int, default=200_000)
    a = ap.parse_args()

    panel = [g.strip() for g in a.panel.split(",") if g.strip()]
    if a.min_k > 5:
        print("WARNING: --min-k 6 keeps ~0.1% of cells and selects on sequencing depth.",
              file=sys.stderr)

    files = sorted(glob.glob(os.path.join(a.raw_dir, f"D*_{a.condition}.assigned_guide.h5ad")))
    if not files:
        sys.exit(f"no assigned_guide files for {a.condition} in {a.raw_dir}")
    print(f"{a.condition}: {len(files)} donor files\n")

    per = {}
    for p in files:
        k, depth, lowq, hits, names = scan(p, panel, a.chunk)
        per[p] = dict(k=k, depth=depth, lowq=lowq, hits=hits, names=names)
        keep = k >= a.min_k
        if a.drop_low_quality:
            keep &= ~lowq
        print(f"  {os.path.basename(p):34} {len(k):>9,} cells  "
              f"k>={a.min_k}: {int(keep.sum()):>8,} ({100*keep.mean():5.2f}%)")

    K = np.concatenate([v["k"] for v in per.values()])
    D = np.concatenate([v["depth"] for v in per.values()])
    LQ = np.concatenate([v["lowq"] for v in per.values()])
    H = np.vstack([v["hits"] for v in per.values()])
    names = next(iter(per.values()))["names"]
    from scipy import stats as st
    print(f"\nPOOLED {a.condition}: {len(K):,} cells")
    print("  detection per gene:  " + "  ".join(f"{g} {100*H[:,i].mean():.1f}%"
                                                for i, g in enumerate(names)))
    print(f"\n  {'k':>3}{'cells':>12}{'%':>8}{'median depth':>14}")
    for n in range(len(names) + 1):
        m = K == n
        if m.sum():
            print(f"  {n:>3}{int(m.sum()):12,}{100*m.mean():7.2f}%{np.median(D[m]):14.0f}")
    print(f"\n  Spearman(k, n_genes) = {st.spearmanr(K, D)[0]:+.3f}"
          "   <- how much of this filter is sequencing depth")
    keep = K >= a.min_k
    if a.drop_low_quality:
        keep &= ~LQ
    print(f"\n  --min-k {a.min_k}: {int(keep.sum()):,} cells ({100*keep.mean():.2f}%)"
          + ("  (low_quality dropped)" if a.drop_low_quality else ""))
    if keep.sum():
        print(f"  median depth kept {np.median(D[keep]):.0f} vs dropped {np.median(D[~keep]):.0f}"
              f"  ({np.median(D[keep])/max(np.median(D[~keep]),1):.2f}x)")

    if a.out and not a.report:
        import anndata as ad
        parts = []
        for p, v in per.items():
            sel = v["k"] >= a.min_k
            if a.drop_low_quality:
                sel &= ~v["lowq"]
            if not sel.sum():
                continue
            A = ad.read_h5ad(p, backed="r")
            sub = A[np.where(sel)[0]].to_memory()
            sub.obs["donor"] = os.path.basename(p).split("_")[0]
            sub.obs["exh_k"] = v["k"][sel]
            parts.append(sub)
            print(f"  loaded {sub.n_obs:,} from {os.path.basename(p)}", flush=True)
        out = ad.concat(parts, join="outer", index_unique="-")
        out.write_h5ad(a.out)
        print(f"\nwrote {out.n_obs:,} cells x {out.n_vars:,} genes -> {a.out}")
    elif a.out:
        print(f"\n(--report given; would write to {a.out})")


if __name__ == "__main__":
    main()
