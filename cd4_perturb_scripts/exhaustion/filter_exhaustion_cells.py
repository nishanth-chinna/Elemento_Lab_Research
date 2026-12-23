"""Scan all 12 assigned_guide files and filter cells detecting >=k of the exhaustion panel.

Loops D{1..4}_{Rest,Stim8hr,Stim48hr}.assigned_guide.h5ad -- 12 files, ~34M cells total.
For each file it reports the full k distribution, the number of cells with k>=--min-k, and
the number with all 6 detected, then optionally writes the filtered cells to h5ad.

SCALE. Each file is ~2.8M cells x 18,130 genes with ~12.8 BILLION nonzeros; the CSR index
array alone is ~103 GB. Nothing is loaded whole -- X is streamed in row blocks and panel
hits are found with a boolean lookup table over gene indices, then counted per cell with a
cumulative sum. Expect the run to be disk-bound, not CPU-bound.

CAVEATS, both measured, both the reason the defaults are what they are:

  1. k IS LARGELY SEQUENCING DEPTH. On D1_Stim48hr: median n_genes rises 2,988 -> 6,447 from
     k=0 to k=6, Spearman(k, n_genes) = +0.364, and a k=6 cell carries 4.8x the counts of a
     k=0 cell. k=6 selects the deepest ~0.1% of cells, not the most exhausted ones. --min-k 4
     is the practical maximum; 6 is allowed but warns.

  2. SELECTING ON THE SUM INDUCES ANTI-CORRELATION among the panel genes within the kept
     cells (Berkson's paradox): mean pairwise co-expression goes +0.059 over all cells, to
     -0.031 at k>=2, to -0.042 at k>=3. Never use the output to study co-regulation among
     these six -- it manufactures the opposite of the truth.

    python filter_exhaustion_cells.py --report
    python filter_exhaustion_cells.py --min-k 4 --outdir data/cd4_perturb_data/exh_subset
"""
import os
import argparse, glob, os, sys, time
import numpy as np
import pandas as pd
import h5py

PANEL = ["PDCD1", "TIGIT", "CTLA4", "HAVCR2", "ENTPD1", "TOX"]
RAW = "" + os.environ.get("PROJECT_ROOT", ".") + "/data/cd4_perturb_data"


def scan_file(path, panel, chunk):
    """Stream one file; return per-cell k, depth, low_quality, per-gene cell counts."""
    with h5py.File(path, "r") as f:
        gn = np.array([x.decode() if isinstance(x, bytes) else str(x)
                       for x in f["var/gene_name"][:]])
        col = {g: int(np.where(gn == g)[0][0]) for g in panel if (gn == g).sum() == 1}
        missing = [g for g in panel if g not in col]
        want = np.array(sorted(col.values()))
        nvar = len(gn)
        # boolean lookup beats np.isin by ~10x on ~1e9-element blocks
        lut = np.zeros(nvar, dtype=bool); lut[want] = True
        slot = np.full(nvar, -1, dtype=np.int16)
        for i, c in enumerate(want): slot[c] = i
        n = int(f["X"].attrs["shape"][0])
        indptr, ind = f["X/indptr"], f["X/indices"]
        k = np.zeros(n, dtype=np.int8)
        per_gene = np.zeros(len(want), dtype=np.int64)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            ip = indptr[s:e + 1]
            blk = ind[ip[0]:ip[-1]]
            off = (ip - ip[0]).astype(np.int64)
            m = lut[blk]
            cs = np.concatenate(([0], np.cumsum(m, dtype=np.int64)))
            k[s:e] = (cs[off[1:]] - cs[off[:-1]]).astype(np.int8)
            if m.any():
                per_gene += np.bincount(slot[blk[m]], minlength=len(want))
        depth = (f["obs/n_genes_by_counts"][:] if "n_genes_by_counts" in f["obs"]
                 else np.zeros(n, dtype=np.int32))
        lowq = (f["obs/low_quality"][:] if "low_quality" in f["obs"]
                else np.zeros(n, dtype=bool))
        inv = {v: g for g, v in col.items()}
        names = [inv[c] for c in want]
    return k, depth, lowq, per_gene, names, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=RAW)
    ap.add_argument("--panel", default=",".join(PANEL))
    ap.add_argument("--min-k", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=100_000)
    ap.add_argument("--keep-low-quality", action="store_true")
    ap.add_argument("--report", action="store_true", help="scan and count only, write nothing")
    ap.add_argument("--outdir", default=None, help="write one filtered h5ad per input file")
    ap.add_argument("--summary-csv",
                    default=os.environ.get("PROJECT_ROOT", ".")
                            + "/results/cd4_perturb/analysis/reference/exhaustion/exh_filter_summary.csv")
    a = ap.parse_args()

    panel = [g.strip() for g in a.panel.split(",") if g.strip()]
    if a.min_k > 5:
        print("WARNING: k=6 selects the deepest ~0.1% of cells; see the docstring.",
              file=sys.stderr)
    files = sorted(glob.glob(os.path.join(a.raw_dir, "D*_*.assigned_guide.h5ad")))
    print(f"{len(files)} assigned_guide files, panel = {panel}, min-k = {a.min_k}\n", flush=True)
    if a.outdir:
        os.makedirs(a.outdir, exist_ok=True)

    rows = []
    for p in files:
        t0 = time.time()
        k, depth, lowq, per_gene, names, missing = scan_file(p, panel, a.chunk)
        n = len(k)
        keep = k >= a.min_k
        if not a.keep_low_quality:
            keep &= ~lowq
        all6 = (k == len(names))
        if not a.keep_low_quality:
            all6 = all6 & ~lowq
        base = os.path.basename(p).replace(".assigned_guide.h5ad", "")
        donor, cond = base.split("_", 1)
        rec = dict(file=base, donor=donor, condition=cond, n_cells=n,
                   n_lowq=int(lowq.sum()), min_k=a.min_k,
                   n_keep=int(keep.sum()), pct_keep=100 * keep.mean(),
                   n_all6=int(all6.sum()), pct_all6=100 * all6.mean(),
                   med_depth_keep=float(np.median(depth[keep])) if keep.any() else np.nan,
                   med_depth_drop=float(np.median(depth[~keep])) if (~keep).any() else np.nan,
                   secs=round(time.time() - t0, 1), missing=",".join(missing))
        for i, g in enumerate(names):
            rec[f"pct_{g}"] = 100 * per_gene[i] / n
        for kk in range(len(names) + 1):
            rec[f"k{kk}"] = int((k == kk).sum())
        rows.append(rec)
        print(f"  {base:16} {n:>9,} cells | k>={a.min_k}: {int(keep.sum()):>8,} "
              f"({100*keep.mean():5.2f}%) | all 6: {int(all6.sum()):>7,} "
              f"({100*all6.mean():5.3f}%) | {rec['secs']:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(a.summary_csv, index=False)   # checkpoint each file

        if a.outdir and not a.report and keep.any():
            import anndata as ad
            A = ad.read_h5ad(p, backed="r")
            sub = A[np.where(keep)[0]].to_memory()
            sub.obs["exh_k"] = k[keep]
            sub.obs["donor"] = donor
            sub.obs["culture_condition"] = cond
            op = os.path.join(a.outdir, f"{base}.exh_k{a.min_k}.h5ad")
            sub.write_h5ad(op)
            print(f"      -> {sub.n_obs:,} cells written to {op}", flush=True)

    d = pd.DataFrame(rows)
    print(f"\n{'='*92}\nTOTAL: {d.n_cells.sum():,} cells scanned")
    print(f"  k>={a.min_k}: {d.n_keep.sum():,} ({100*d.n_keep.sum()/d.n_cells.sum():.2f}%)")
    print(f"  all 6    : {d.n_all6.sum():,} ({100*d.n_all6.sum()/d.n_cells.sum():.3f}%)")
    print(f"\nby condition:")
    g = d.groupby("condition").agg(cells=("n_cells","sum"), keep=("n_keep","sum"),
                                   all6=("n_all6","sum"))
    g["pct_keep"] = 100*g.keep/g.cells; g["pct_all6"] = 100*g.all6/g.cells
    print(g.to_string())
    print(f"\nsummary -> {a.summary_csv}")


if __name__ == "__main__":
    main()
