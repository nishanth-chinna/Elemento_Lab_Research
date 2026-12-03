#!/usr/bin/env python
"""Which gene GROUPS sit in the favourable tail -- found from annotation, not hand-picked.

The complexes reported so far (SAGA, Mediator, TCR signalosome, INO80) were chosen by eye
after looking at the ranking, which cannot tell you whether some other group ranks just as
high. This sweeps every GO term instead.

For each GO term with enough measured members, two Mann-Whitney tests against all other
perturbations:

  score   -- does the group sit in the exhaustion-REDUCING tail at all?
  margin  -- is that drop SPECIFIC (core6 falling further than cyto and mem_eff), or is
             the group just shutting transcription down?

A group only matters if it passes BOTH. SAGA passes both; Mediator passes the first and
fails the second, which is why ranking alone was misleading.

Cellular-component terms (aspect C) are the ones that correspond to protein complexes;
biological-process terms (P) are reported separately and are broader and more redundant.
GO is highly nested, so parent and child terms repeat the same genes -- read the gene
lists, not the term count.
"""
import argparse, gzip, os, sys
from collections import defaultdict
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

ROOT = "/athena/cayuga_0014/scratch/nic4030"


def load_gaf(path, aspects=("C", "P")):
    terms = defaultdict(set)
    aspect_of = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("!"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            sym, go, qual, asp = p[2], p[4], p[3], p[8]
            if asp not in aspects or "NOT" in qual:
                continue
            terms[go].add(sym)
            aspect_of[go] = asp
    return terms, aspect_of


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gaf", default=f"{ROOT}/data/go_annotations/goa_human.gaf.gz")
    ap.add_argument("--spec", default=f"{ROOT}/results/aucell_panels/specificity.csv")
    ap.add_argument("--dir", default=f"{ROOT}/results/aucell")
    ap.add_argument("--de-stats", default=f"{ROOT}/data/marson2025_data/GWCD4i.DE_stats.h5ad")
    ap.add_argument("--min-genes", type=int, default=4)
    ap.add_argument("--max-genes", type=int, default=60)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", default=f"{ROOT}/results/aucell/group_enrichment.csv")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import aucell_rank_perturbations as R

    d = R.load(a.dir, a.de_stats, "core6", 100, 50, ("Stim8hr", "Stim48hr"))
    r = R.rank(d); r = r[r.n_meas >= 4].set_index("pert")
    sp = pd.read_csv(a.spec, index_col=0)
    r["margin"] = sp.margin
    r = r.dropna(subset=["margin"])
    print(f"{len(r):,} perturbations with a score and a specificity margin")

    terms, aspect = load_gaf(a.gaf)
    print(f"{len(terms):,} GO terms loaded")

    rows = []
    idx = set(r.index)
    for go, genes in terms.items():
        g = genes & idx
        if not (a.min_genes <= len(g) <= a.max_genes):
            continue
        ins = r.loc[sorted(g)]
        out = r.loc[sorted(idx - g)]
        us, ps = mannwhitneyu(ins.score, out.score, alternative="less")
        um, pm = mannwhitneyu(ins.margin, out.margin, alternative="less")
        rows.append(dict(go=go, aspect=aspect[go], n=len(g),
                         auc_score=us / (len(ins) * len(out)), p_score=ps,
                         auc_margin=um / (len(ins) * len(out)), p_margin=pm,
                         med_score=ins.score.median(), med_margin=ins.margin.median(),
                         genes=",".join(sorted(g))))
    t = pd.DataFrame(rows)
    # Benjamini-Hochberg across the terms actually tested
    for c in ("p_score", "p_margin"):
        o = t[c].rank(method="first")
        t[c.replace("p_", "q_")] = (t[c] * len(t) / o).clip(upper=1)
    t = t.sort_values("p_margin")
    t.to_csv(a.out, index=False)

    both = t[(t.q_score < .05) & (t.q_margin < .05)]
    print(f"\n{len(both)} GO terms pass BOTH gates (q<0.05 on score AND margin)\n")
    for asp, lab in (("C", "COMPLEXES / cellular component"),
                     ("P", "biological process")):
        s = both[both.aspect == asp].head(a.top)
        print(f"=== {lab} ===")
        if not len(s):
            print("  (none)")
        for _, x in s.iterrows():
            print(f"  {x.go}  n={x.n:<3} med_score {x.med_score:+.2f}  "
                  f"med_margin {x.med_margin:+.2f}  q_margin {x.q_margin:.1e}")
            print(f"      {x.genes}")
        print()
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
