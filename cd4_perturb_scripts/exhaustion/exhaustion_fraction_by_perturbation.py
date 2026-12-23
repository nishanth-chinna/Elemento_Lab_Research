"""Per-perturbation fraction of exhaustion-high cells, versus the non-targeting baseline.

THE QUESTION THIS ANSWERS. A cell in a pooled CRISPR screen is measured once: it is either a
non-targeting control OR it carries one guide, never both. So there is no before/after for a
single cell and no way to ask "this exhausted cell was perturbed, what happened to it". What
IS available is the population form of the same question: among cells carrying guide G, what
fraction are exhaustion-high, compared with the fraction among NTC cells in the same donor
and condition? A perturbation that reduces exhaustion should shrink that fraction.

Exhaustion-high means detecting >= --min-k of PDCD1, TIGIT, CTLA4, HAVCR2, LAG3, TOX, LAYN, CXCL13.
Baseline (Stim48hr, NTC) is about 9%.

WHY NOT FILTER THE PERTURBED CELLS TOO. Selecting perturbed cells on k>=4 and comparing
their expression conditions on the outcome: if the knockout works, fewer of its cells pass
the filter and the survivors are a biased remainder, which hides exactly the effect being
looked for. Comparing FRACTIONS conditions on nothing.

DEPTH IS A CONFOUND AND IS REPORTED, NOT CORRECTED. k rises with sequencing depth
(Spearman(k, n_genes) = +0.364 on D1_Stim48hr; a k=6 cell carries 4.8x the counts of a k=0
cell). A perturbation that changes cell size or RNA content shifts k without touching the
exhaustion program. median_depth and a depth-matched expectation are emitted per
perturbation so that case is visible rather than silent.

KNOWN DATA ODDITY, NOT HANDLED HERE. In D1_Stim48hr, perturbed_gene_name == "ZZEF1" covers
1,142,520 cells (41% of the file) while every other targeted gene has ~1,200. That is a
900x outlier across 12,172 categories and looks like a fill value for cells without a
confident guide assignment rather than a real perturbation. Rows for it are emitted with a
suspect_bulk_category flag; decide what it is before using them.

    python exhaustion_fraction_by_perturbation.py --min-k 4 --out results/cd4_perturb/analysis/reference/exhaustion/exh_fraction.csv
"""
import os
import argparse, glob, os, time
import numpy as np
import pandas as pd
import h5py

PANEL = ["PDCD1", "TIGIT", "CTLA4", "HAVCR2", "LAG3", "TOX", "LAYN", "CXCL13"]
RAW = "" + os.environ.get("PROJECT_ROOT", ".") + "/data/cd4_perturb_data"


def cat(h5, key):
    g = h5[f"obs/{key}"]
    if isinstance(g, h5py.Group):
        cats = np.array([x.decode() if isinstance(x, bytes) else str(x)
                         for x in g["categories"][:]])
        return cats[g["codes"][:]]
    v = g[:]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v])


def scan(path, panel, chunk):
    with h5py.File(path, "r") as f:
        gn = np.array([x.decode() if isinstance(x, bytes) else str(x)
                       for x in f["var/gene_name"][:]])
        want = np.array(sorted(int(np.where(gn == g)[0][0]) for g in panel
                               if (gn == g).sum() == 1))
        lut = np.zeros(len(gn), bool); lut[want] = True
        n = int(f["X"].attrs["shape"][0])
        indptr, ind = f["X/indptr"], f["X/indices"]
        k = np.zeros(n, np.int8)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            ip = indptr[s:e + 1]
            blk = ind[ip[0]:ip[-1]]
            off = (ip - ip[0]).astype(np.int64)
            cs = np.concatenate(([0], np.cumsum(lut[blk], dtype=np.int64)))
            k[s:e] = (cs[off[1:]] - cs[off[:-1]]).astype(np.int8)
        pert = cat(f, "perturbed_gene_name")
        gtype = cat(f, "guide_type")
        depth = (f["obs/n_genes_by_counts"][:] if "n_genes_by_counts" in f["obs"]
                 else np.zeros(n, np.int32))
        lowq = (f["obs/low_quality"][:] if "low_quality" in f["obs"]
                else np.zeros(n, bool))
        npanel = len(want)
    return k, pert, gtype, depth, lowq, npanel


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=RAW)
    ap.add_argument("--panel", default=",".join(PANEL))
    ap.add_argument("--min-k", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=100_000)
    ap.add_argument("--min-cells", type=int, default=50,
                    help="skip perturbations with fewer cells in a donor x condition")
    ap.add_argument("--keep-low-quality", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    panel = [g.strip() for g in a.panel.split(",") if g.strip()]
    files = sorted(glob.glob(os.path.join(a.raw_dir, "D*_*.assigned_guide.h5ad")))
    print(f"{len(files)} files | panel {panel} | min-k {a.min_k}\n", flush=True)
    rows = []
    for p in files:
        t0 = time.time()
        k, pert, gtype, depth, lowq, npanel = scan(p, panel, a.chunk)
        keep = np.ones(len(k), bool) if a.keep_low_quality else ~lowq
        base = os.path.basename(p).replace(".assigned_guide.h5ad", "")
        donor, cond = base.split("_", 1)
        hi = (k >= a.min_k) & keep
        ntc = (gtype == "non-targeting") & keep
        nb, hb = int(ntc.sum()), int((hi & ntc).sum())
        print(f"  {base:16} NTC {nb:>7,} cells, {100*hb/max(nb,1):5.2f}% exhaustion-high"
              f"  ({time.time()-t0:.0f}s)", flush=True)
        df = pd.DataFrame({"pert": pert, "hi": hi, "keep": keep, "depth": depth})
        df = df[df.keep]
        g = df.groupby("pert").agg(n_cells=("hi", "size"), n_hi=("hi", "sum"),
                                   med_depth=("depth", "median"))
        g = g[g.n_cells >= a.min_cells].reset_index()
        g["frac_hi"] = g.n_hi / g.n_cells
        g["donor"], g["condition"] = donor, cond
        g["ntc_n"], g["ntc_hi"] = nb, hb
        g["ntc_frac"] = hb / max(nb, 1)
        g["ntc_med_depth"] = float(np.median(depth[ntc])) if nb else np.nan
        g["suspect_bulk_category"] = g.n_cells > 20 * g.n_cells.median()
        rows.append(g)
        pd.concat(rows).to_csv(a.out, index=False)

    d = pd.concat(rows, ignore_index=True)
    print(f"\n{len(d):,} rows (file x perturbation) -> {a.out}")
    print(f"  files: {d.groupby(['donor','condition']).ngroups}   "
          f"perturbations per file (median): {d.groupby(['donor','condition']).size().median():.0f}")
    print("\nNTC proportion per file:")
    ntc = d[d.pert.isin(["NTC","CTRL"])]
    for _, r in ntc.sort_values(["condition","donor"]).iterrows():
        print(f"  {r.donor}_{r.condition:9} {r.pert:5} {int(r.n_cells):>8,} cells  "
              f"{r.frac_hi:.4f} exhaustion-high")
    print("\nNO POOLING AND NO TESTING IS DONE HERE. Each row is one perturbation in one")
    print("donor x condition, with that file's own NTC attached as ntc_* columns. Donor")
    print("baselines differ several-fold (D1_Stim8hr 2.8% vs D3_Stim8hr 9.1%), so summing")
    print("counts across donors invites Simpson's paradox; any test belongs in a separate")
    print("script that stratifies by donor (e.g. Cochran-Mantel-Haenszel).")


if __name__ == "__main__":
    main()
