#!/usr/bin/env python
"""Derive an activation control panel FROM THE SCREEN, with every step exposed.

WHY: the previous activation panel (IL2RA, CD69, MYC, TNFRSF4, IL2, LTA, CD38) was
hand-picked by this project as canonical markers and never checked against the data. Only
3 of its 7 members are robustly induced at both timepoints -- MYC is +0.80 log2 at 48hr,
CD38 +1.44, CD69 +1.94, and IL2 falls from a stimulated baseMean of 578 at 8hr to 44 at
48hr. Those are immediate-early genes that have decayed, so the panel measured "recently
stimulated", not "activated".

================================ THE PIPELINE ================================

STEP 1. SOURCE. data/marson2025_data/GWCD4i.DE_stats.h5ad, layer `baseMean`,
        33,983 rows x 10,282 genes. Each row is one perturbation x one culture condition
        (Rest 11,287, Stim8hr 11,415, Stim48hr 11,281).

STEP 2. WHAT baseMean IS, and why a median over rows reads the CONTROL level.
        Checked, not assumed: within a condition, a gene's baseMean varies across
        perturbations with a median CV of 0.0067 (90th pct 0.0101). It is effectively one
        number per gene per condition, so the median across perturbations is that number.
        CAVEAT: it is a control-ANCHORED value, not a direct measurement of NTC cells. A
        stricter derivation would read NTC cells from the raw h5ad per donor; this does
        not, and so carries no donor-level replication (see LIMITATIONS).

STEP 3. INDUCTION. log2((Stim + 0.1) / (Rest + 0.1)) per gene, separately for Stim8hr and
        Stim48hr. The 0.1 pseudocount destabilises genes with a near-zero Rest level,
        which STEP 4c exists to control.

STEP 4. FILTERS, all four required:
        a) induced >= MIN_LFC (default 2.0) at BOTH timepoints -- not just early
        b) stimulated baseMean >= MIN_STIM (default 50) at BOTH, so the gene is actually
           scorable in the screen rather than a ratio between two small numbers
        c) Rest baseMean >= MIN_REST (default 5), a stable denominator. Without it the
           ranking promoted FLT1 and HRH2 off Rest levels of 1.3 and 2.4
        d) present in NO comparison panel, so the control is independent of everything it
           will be compared against. The activation panels themselves are NOT in the
           exclusion set: including them makes the derivation self-referential, and on the
           first run of this script it silently returned a different 15 genes because
           activation_v2 had already been installed and excluded its own members.

STEP 5. RANK by WORST-CASE induction, min(log2FC_8hr, log2FC_48hr), and take the top N
        (default 15). Ranking on the worst case rather than the mean is what keeps
        immediate-early genes out: a gene has to hold up at both timepoints.

=============================== LIMITATIONS ===============================

These are real and the panel should not be used as though they are absent:

  * NO STATISTICAL TEST. Every quantity is a point estimate. baseMean is pooled across
    donors, so there is no variance, no confidence interval and no p-value anywhere in
    this derivation. Genes are selected by hard thresholds on point estimates.
  * NO DONOR REPLICATION. A gene induced in one donor and flat in three would pass.
    Fixing this needs NTC cells read per donor from the raw h5ad.
  * THE THRESHOLDS ARE CHOICES. 2.0, 50, 5 and 15 are mine; they are exposed as flags so
    the sensitivity can be checked, but they are not derived from anything.
  * NOT VALIDATED EXTERNALLY. No published activation signature was used. The members
    being recognisable activation biology is an observation, not a test.
  * IT CANNOT VALIDATE AN ACTIVATION THRESHOLD. It is drawn from the top of the same
    induction distribution that any such threshold cuts, so using it that way is
    circular. Its legitimate uses are (1) a positive control that the scoring machinery
    detects a set which demonstrably responds, and (2) a reference axis for reading
    whether a perturbation that lowered exhaustion also flattened activation.

    python derive_activation_control.py --n 15 --show-sensitivity
"""
import argparse, sys
import numpy as np, pandas as pd, h5py

ROOT = "/athena/cayuga_0014/scratch/nic4030"
OLD = ["IL2RA", "CD69", "MYC", "TNFRSF4", "IL2", "LTA", "CD38"]


def load(de_h5ad):
    with h5py.File(de_h5ad, "r") as f:
        def oc(n):
            g = f[f"obs/{n}"]
            if isinstance(g, h5py.Group):
                c = np.array([x.decode() if isinstance(x, bytes) else str(x)
                              for x in g["categories"][:]])
                return c[g["codes"][:]]
            return g[:]
        var = np.array([x.decode() if isinstance(x, bytes) else str(x)
                        for x in f["var/gene_name"][:]])
        cond = oc("culture_condition")
        B, cv = {}, None
        for c in ("Rest", "Stim8hr", "Stim48hr"):
            rows = np.where(cond == c)[0]
            M = f["layers/baseMean"][rows, :]
            B[c] = np.median(M, axis=0)
            if c == "Stim8hr":                      # STEP 2 check
                cv = np.nanstd(M, axis=0) / (np.nanmean(M, axis=0) + 1e-9)
    return pd.DataFrame(B, index=var), cv


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--de-stats", default=f"{ROOT}/data/marson2025_data/GWCD4i.DE_stats.h5ad")
    ap.add_argument("--min-lfc", type=float, default=2.0)
    ap.add_argument("--min-stim", type=float, default=50.0)
    ap.add_argument("--min-rest", type=float, default=5.0)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--show-sensitivity", action="store_true")
    ap.add_argument("--out", default=f"{ROOT}/results/aucell/activation_control_derivation.csv")
    a = ap.parse_args()
    sys.path.insert(0, f"{ROOT}/scripts/marson2025_scripts")
    import aucell_exhaustion as A
    # Exclude the panels this control will be COMPARED AGAINST -- but NOT the activation
    # panels themselves. Including them makes the derivation self-referential: once
    # activation_v2 is installed in DEFAULT_SIGS, re-running would exclude its own members
    # and return a different 15 genes each time. That happened on the first run here.
    SELF = {"activation", "activation_v2"}
    panel_genes = {g for k, v in A.DEFAULT_SIGS.items() if k not in SELF for g in v}
    print(f"          excluding {len(panel_genes)} genes from "
          f"{len(A.DEFAULT_SIGS)-len(SELF)} comparison panels "
          f"(activation panels themselves are NOT excluded -- that would be "
          f"self-referential)")

    g, cv = load(a.de_stats)
    print(f"STEP 1-2  {len(g):,} genes; baseMean CV across perturbations within Stim8hr: "
          f"median {np.nanmedian(cv):.4f} -> control-anchored, median is valid")
    g["l8"] = np.log2((g.Stim8hr + .1) / (g.Rest + .1))
    g["l48"] = np.log2((g.Stim48hr + .1) / (g.Rest + .1))
    g["worst"] = g[["l8", "l48"]].min(axis=1)

    f_a = (g.l8 >= a.min_lfc) & (g.l48 >= a.min_lfc)
    f_b = g[["Stim8hr", "Stim48hr"]].min(axis=1) >= a.min_stim
    f_c = g.Rest >= a.min_rest
    f_d = ~g.index.isin(panel_genes)
    print(f"STEP 4a   induced >= {a.min_lfc} at both      : {int(f_a.sum()):>6,}")
    print(f"STEP 4b   + stim baseMean >= {a.min_stim:g}       : {int((f_a&f_b).sum()):>6,}")
    print(f"STEP 4c   + rest baseMean >= {a.min_rest:g}        : {int((f_a&f_b&f_c).sum()):>6,}")
    print(f"STEP 4d   + not in any other panel  : {int((f_a&f_b&f_c&f_d).sum()):>6,}")
    elig = g[f_a & f_b & f_c & f_d].sort_values("worst", ascending=False)
    top = elig.head(a.n)
    print(f"\nSTEP 5    top {a.n} by worst-case induction:\n")
    print(top[["Rest", "Stim8hr", "Stim48hr", "l8", "l48", "worst"]].round(2).to_string())
    print("\n    \"activation_v2\": " + str(list(top.index)) + ",")

    o = g.loc[[x for x in OLD if x in g.index]]
    print(f"\nthe OLD hand-picked panel against the same criteria:")
    o = o.assign(passes=(o.l8 >= a.min_lfc) & (o.l48 >= a.min_lfc)
                 & (o[["Stim8hr", "Stim48hr"]].min(axis=1) >= a.min_stim)
                 & (o.Rest >= a.min_rest))
    print(o[["Rest", "Stim8hr", "Stim48hr", "l8", "l48", "worst", "passes"]]
          .sort_values("worst", ascending=False).round(2).to_string())
    print(f"  {int(o.passes.sum())}/{len(o)} pass. median worst-case: old {o.worst.median():+.2f}, "
          f"new {top.worst.median():+.2f}")

    if a.show_sensitivity:
        print(f"\nSENSITIVITY -- how much does the panel depend on the thresholds?")
        base = set(top.index)
        for lab, kw in (("min_lfc 1.5", dict(min_lfc=1.5)), ("min_lfc 2.5", dict(min_lfc=2.5)),
                        ("min_stim 25", dict(min_stim=25)), ("min_stim 100", dict(min_stim=100)),
                        ("min_rest 2", dict(min_rest=2)), ("min_rest 10", dict(min_rest=10)),
                        ("n 10", dict(n=10)), ("n 25", dict(n=25))):
            p = dict(min_lfc=a.min_lfc, min_stim=a.min_stim, min_rest=a.min_rest, n=a.n)
            p.update(kw)
            e = g[(g.l8 >= p["min_lfc"]) & (g.l48 >= p["min_lfc"])
                  & (g[["Stim8hr", "Stim48hr"]].min(axis=1) >= p["min_stim"])
                  & (g.Rest >= p["min_rest"]) & f_d].sort_values("worst", ascending=False)
            s = set(e.head(p["n"]).index)
            print(f"  {lab:14} overlap with default {len(base & s):>2}/{len(base)}"
                  f"   added {sorted(s - base) or '-'}   dropped {sorted(base - s) or '-'}")
    g.assign(eligible=f_a & f_b & f_c & f_d,
             selected=g.index.isin(top.index)).to_csv(a.out)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
