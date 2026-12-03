#!/usr/bin/env python
"""Rank screen perturbations by their effect on the AUCell exhaustion score.

Stim8hr + Stim48hr only. Rest is excluded by default and should stay excluded: over 90%
of its control cells score exactly 0 on core6, so there is no distribution to move and its
donor scatter collapses onto the axes.

Each perturbation is measured up to 8 times (4 donors x 2 conditions). Within every
donor x condition the raw effect (pert mean - NTC mean of that same file) is turned into a
robust z against the other ACTIVE perturbations in that same file, using median/MAD rather
than mean/SD so a handful of large movers cannot set the scale. That keeps donor depth and
condition differences out of the comparison -- they are large here, up to 2.3x between
donors within one condition.

Combining: mean z across measurements, scaled by sqrt(n_measurements) (Stouffer). A
perturbation seen in 8 files is believed more than one seen in 2.

NEGATIVE = exhaustion reduced = the favourable direction.

The n_DE gate is not optional. Ungated, every signature -- including the activation
positive control -- sits at ~+0.02 across-donor reproducibility, because 60% of
perturbations are transcriptionally inert and dilute everything. See
ungated-correlations-are-dilution. Even gated, a 4-donor mean has Spearman-Brown
reliability ~0.43, so this ranking is evidence about the TOP AND BOTTOM OF THE LIST, not
about any individual perturbation.
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, binomtest

ROOT = "/athena/cayuga_0014/scratch/nic4030"
DROP = ("ZZEF1",)
KEEP_COND = ("Stim8hr", "Stim48hr")


def load(d, de_h5ad, sig, min_de, min_cells, conds):
    import h5py
    fs = [f for f in sorted(glob.glob(os.path.join(d, "aucell_D*_*.csv")))
          if "_cells_" not in f]
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df["eff"] = df[f"{sig}_mean"] - df[f"ntc_{sig}_mean"]
    with h5py.File(de_h5ad, "r") as f:
        def col(n):
            g = f[f"obs/{n}"]
            if isinstance(g, h5py.Group):
                c = np.array([x.decode() if isinstance(x, bytes) else str(x)
                              for x in g["categories"][:]])
                return c[g["codes"][:]]
            return g[:]
        # PER-CONDITION gate. Taking the max across conditions leaks: IFNGR1 has n_DE
        # 110 at Stim8hr and 3 at Stim48hr, so a max-gate carried it into the 48hr
        # ranking where it is inert, it placed 2nd there on noise, and the pooled average
        # then reported it as the top hit of the screen. 800 perturbations disagree
        # between the two conditions on this gate, so the leak is not a corner case.
        act = (pd.DataFrame(dict(pert=col("target_contrast_gene_name"),
                                 cond=col("culture_condition"),
                                 n_de=col("n_total_de_genes")))
                 .groupby(["pert", "cond"]).n_de.max())
    df["n_de"] = pd.MultiIndex.from_arrays([df.pert, df.condition]).map(act)
    n0 = len(df)
    df = df[df.condition.isin(conds) & ~df.pert.isin(DROP) &
            (df.n_cells >= min_cells) & (df.n_de >= min_de) &
            (df.gtype_is_ntc if "gtype_is_ntc" in df else True)]
    df = df[df.pert != "NTC"]
    print(f"{n0:,} rows -> {len(df):,} after conditions={list(conds)}, "
          f"n_DE>={min_de}, >={min_cells} cells, ZZEF1/NTC dropped "
          f"({df.pert.nunique():,} perturbations)")
    return df


def rank(df, raw=True):
    """Aggregate each perturbation's effect across donors.

    raw=True (default) ranks on the MEAN RAW EFFECT -- pert mean AUCell minus the NTC mean
    of the same file -- in the units of the score itself.

    raw=False restores the earlier robust-z scoring, which divided the effect by its MAD
    across perturbations within each donor x condition. That denominator COLLAPSES for a
    sparse panel: clean3 and clean5 have NTC means of 0.0020 and 0.0013, a MAD of exactly
    0 in D1/Stim8hr, and max |z| of 1590 and 1040 against 22.7 for core6, which turned
    divide-by-near-zero noise into their top hits (KRT72, TBX22, HOXB2 -- keratin and HOX
    genes in T cells). Only use raw=False for a panel that passes the scale diagnostic.

    The raw mean carries its own caveat: donors differ ~2.3x in baseline (NTC core4 0.0130
    to 0.0293 across files), so it weights high-baseline donors more. sd_eff and n_donors
    are reported so that is visible rather than hidden.
    """
    if raw:
        out = (df.groupby("pert")
                 .agg(n_meas=("eff", "size"), n_donors=("donor", "nunique"),
                      n_cells_med=("n_cells", "median"), n_de=("n_de", "first"),
                      mean_eff=("eff", "mean"), sd_eff=("eff", "std"))
                 .reset_index())
        out["score"] = out.mean_eff
        return out.sort_values("score").reset_index(drop=True)
    return _rank_z(df)


def _rank_z(df):
    # robust z within each donor x condition, against the other active perturbations
    z = []
    for (dn, cn), g in df.groupby(["donor", "condition"]):
        v = g.eff.to_numpy()
        med = np.median(v)
        mad = np.median(np.abs(v - med)) * 1.4826
        z.append(pd.Series((v - med) / mad if mad > 0 else np.zeros(len(v)), index=g.index))
    df = df.assign(z=pd.concat(z))
    out = (df.groupby("pert")
             .agg(n_meas=("z", "size"), n_donors=("donor", "nunique"),
                  n_cells_med=("n_cells", "median"), n_de=("n_de", "first"),
                  mean_z=("z", "mean"), sd_z=("z", "std"), mean_eff=("eff", "mean"))
             .reset_index())
    out["score"] = out.mean_z * np.sqrt(out.n_meas)
    return out.sort_values("score").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=f"{ROOT}/results/aucell")
    ap.add_argument("--de-stats", default=f"{ROOT}/data/marson2025_data/GWCD4i.DE_stats.h5ad")
    ap.add_argument("--sig", default="core6")
    ap.add_argument("--min-de", type=int, default=100)
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--min-meas", type=int, default=4,
                    help="require this many donor x condition measurements")
    ap.add_argument("--conditions", nargs="+", default=list(KEEP_COND))
    ap.add_argument("--out", default=None)
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()

    df = load(a.dir, a.de_stats, a.sig, a.min_de, a.min_cells, a.conditions)
    r = rank(df)
    r = r[r.n_meas >= a.min_meas].reset_index(drop=True)
    print(f"{len(r):,} perturbations with >={a.min_meas} measurements\n")

    cols = ["pert", "n_meas", "n_donors", "n_cells_med", "n_de", "mean_eff", "mean_z", "score"]
    print(f"=== most exhaustion-REDUCING ({a.sig}, negative = favourable) ===")
    print(r.head(a.top)[cols].to_string(index=False,
          formatters={"mean_eff": "{:+.4f}".format, "mean_z": "{:+.2f}".format,
                      "score": "{:+.2f}".format}))
    print(f"\n=== most exhaustion-INCREASING ===")
    print(r.tail(a.top)[cols].iloc[::-1].to_string(index=False,
          formatters={"mean_eff": "{:+.4f}".format, "mean_z": "{:+.2f}".format,
                      "score": "{:+.2f}".format}))

    # do the literature candidates sit on the favourable side of the background?
    try:
        sys.path.insert(0, f"{ROOT}/scripts/marson2025_scripts/analysis")
        import exhaustion_biology as E
        cand = sorted(set(E.genes("CD4")) | set(E.genes("CD8")))
    except Exception as e:
        print(f"\n(could not load exhaustion_biology: {e})")
        cand = []
    if cand:
        inn = r[r.pert.isin(cand)]
        out = r[~r.pert.isin(cand)]
        print(f"\n=== literature candidates vs background ===")
        print(f"{len(inn)} of {len(cand)} candidates measurable here; "
              f"{len(out):,} background perturbations")
        if len(inn) >= 5:
            u, p = mannwhitneyu(inn.score, out.score, alternative="less")
            auc = u / (len(inn) * len(out))
            neg = int((inn.score < 0).sum())
            b = binomtest(neg, len(inn), 0.5, alternative="greater")
            print(f"  AUC (candidate more negative than background) = {auc:.3f}  p={p:.3g}")
            print(f"  sign test: {neg}/{len(inn)} favourable  p={b.pvalue:.3g}")
            print(f"  median score: candidates {inn.score.median():+.3f}  "
                  f"background {out.score.median():+.3f}")
            print(f"\n  candidates, most favourable first:")
            print(inn.head(15)[cols].to_string(index=False,
                  formatters={"mean_eff": "{:+.4f}".format, "mean_z": "{:+.2f}".format,
                              "score": "{:+.2f}".format}))
    if a.out:
        r.to_csv(a.out, index=False)
        print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
