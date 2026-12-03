#!/usr/bin/env python
"""Triage the top-ranked perturbations into what could plausibly be exhaustion reversal.

A rank alone does not say a hit is useful. Three different things sit in the favourable
tail and only one of them is interesting:

  BASAL     general transcription / translation / protein-quality machinery. These lower
            the exhaustion signature because they lower transcription. Not a therapeutic
            hypothesis, and mostly essential genes.
  TCR       the TCR signalosome. These really do lower the exhaustion score, but they do
            it by switching the T cell off -- PLCG1 drops the activation score by 18 and
            the Treg panel by 26. The cell is not reinvigorated, it is deaf.
  IMMUNE    a regulator with a T-cell-specific mechanism that is not simply "less
            transcription": checkpoints on signalling, epigenetic silencers, metabolic
            reprogramming, cytokine-signalling brakes.
  OTHER     housekeeping, metabolic and uncharacterised genes with no T-cell rationale.

CLASS ASSIGNMENTS BELOW ARE MY OWN READING, NOT CITATIONS. This project's standing rule is
that direction comes from the literature, not from the screen, so treat IMMUNE as a
shortlist to go and verify, not as an answer. The screen cannot settle direction here
anyway: PDCD1/CTLA4/HAVCR2 are transcriptionally inert in vitro and never appear.
"""
import argparse, os, sys
import numpy as np, pandas as pd

ROOT = "/athena/cayuga_0014/scratch/nic4030"

BASAL = {  # general transcription, translation, protein quality control, splicing
    "TADA2B","SGF29","SUPT20H","SUPT7L","TADA1","TAF6L","TAF13","TAF11","MED12","MED24",
    "MED13","WDR82","SIN3B","PHF12","CBX5","ZNF148","ZBTB39","GCN1","DOHH","UBA5",
    "UBE2V2","UBR4","UBR1","UCHL5","STIP1","CLUH","PRPF39",
    "HNRNPD","QRSL1","MAU2","NAA40","OAZ3","PDCL","SCYL3","ALG13","DTWD1","NFRKB",
    "FBXL15","RNFT1","GIGYF2","UBXN6","WAC","SEC63","TAOK2",
}
TCR = {"PLCG1","CD247","LAT","VAV1","CARMIL2","LCP2","ZAP70","ITK","LCK"}
# The UFMylation pathway was originally filed under BASAL as protein-quality machinery.
# That was wrong: the unbiased GO sweep (aucell_group_enrichment.py) makes GO:0071569 the
# single most specific group in the ranking, q_margin 1.5e-03, with ALL SIX measured
# members negative on both score and margin. Unlike SAGA it does not drag the controls
# down -- cytotoxicity, memory and activation all RISE (activation +3 to +5). Exhaustion
# falling while effector signatures rise is the profile a reversal hypothesis predicts,
# so it belongs on the shortlist, not in the housekeeping bin. No established T-cell
# exhaustion literature is known to me, which makes it a lead to check, not a conclusion.
UFM = {
    "UFM1":     "UFMylation: the modifier itself",
    "UFC1":     "UFMylation E2",
    "UFL1":     "UFMylation E3 ligase",
    "UBA5":     "UFMylation E1",
    "DDRGK1":   "UFMylation E3 cofactor / substrate",
    "CDK5RAP3": "UFMylation substrate adaptor",
}

IMMUNE = {  # a T-cell mechanism that is not "less transcription"
    "PTEN":    "PI3K brake; loss enhances T-cell effector function (immunotherapy target)",
    "AHR":     "kynurenine-AhR axis, an established driver of tumour T-cell dysfunction",
    "SETDB1":  "H3K9 methyltransferase; silencing programme tied to exhaustion",
    "EP300":   "p300 acetyltransferase; in the literature candidate list",
    "SOCS5":   "SOCS-family brake on cytokine signalling",
    "NCOR1":   "nuclear-receptor corepressor; here exhaustion down WITH cytotoxicity up",
    "TRAF3":   "negative regulator of NF-kB signalling",
    "NFKB2":   "non-canonical NF-kB",
    "RIPK1":   "inflammatory / death signalling node",
    "FOSL2":   "AP-1 family; AP-1 balance is central to CAR-T exhaustion reversal",
    "CSNK2A1": "casein kinase 2; studied in T-cell differentiation",
    "GLS":     "glutaminase; glutamine reprogramming in exhaustion",
    "HK2":     "hexokinase 2; glycolytic reprogramming in exhaustion",
    "GATA3":   "Th2 master TF, but here activation also falls sharply",
    "IL21":    "cytokine supporting CD8/Tfh function; in the candidate list",
    "MYC":     "growth/proliferation; in the candidate list but heavily confounded",
    "IL7R":    "memory/survival receptor; in the candidate list",
    "SMARCC1": "BAF chromatin remodeller; BAF/ARID1A implicated in exhaustion",
    "IRF2BP1": "transcriptional corepressor of IRF2",
}


def klass(g):
    if g in UFM:
        return "UFM"
    if g in TCR:
        return "TCR"
    if g in IMMUNE:
        return "IMMUNE"
    if g in BASAL:
        return "BASAL"
    return "OTHER"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=f"{ROOT}/results/aucell")
    ap.add_argument("--spec", default=f"{ROOT}/results/aucell_panels/specificity.csv")
    ap.add_argument("--de-stats", default=f"{ROOT}/data/marson2025_data/GWCD4i.DE_stats.h5ad")
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--min-meas", type=int, default=4)
    ap.add_argument("--out", default=f"{ROOT}/results/aucell/top_hits_classified.csv")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import aucell_rank_perturbations as R

    d = R.load(a.dir, a.de_stats, "core6", 100, 50, ("Stim8hr", "Stim48hr"))
    r = R.rank(d)
    r = r[r.n_meas >= a.min_meas].head(a.top).reset_index(drop=True)
    if os.path.exists(a.spec):
        sp = pd.read_csv(a.spec, index_col=0)
        for c in ("margin", "cyto", "mem_eff", "activation"):
            r[c] = r.pert.map(sp[c])
    r["class"] = r.pert.map(klass)
    r["specific"] = r.margin < 0
    notes = dict(IMMUNE); notes.update(UFM)
    r["note"] = r.pert.map(notes)

    print(f"\ntop {len(r)} exhaustion-reducing perturbations, by class:")
    g = (r.groupby("class")
           .agg(n=("pert", "size"), specific=("specific", "sum"),
                n8=("n_meas", lambda s: (s == 8).sum()), median_score=("score", "median"))
           .reindex(["UFM", "IMMUNE", "TCR", "BASAL", "OTHER"]).dropna(how="all"))
    print(g.round(2).to_string())
    print(f"\n  (specific = margin < 0, i.e. core6 fell further than cyto and mem_eff;"
          f" margin unavailable for {r.margin.isna().sum()})")

    sl = r[r["class"].isin(("IMMUNE", "UFM")) & (r.margin < 0)].sort_values("score")
    print(f"\n=== SHORTLIST: immune mechanism AND passes specificity ({len(sl)}) ===")
    for _, x in sl.iterrows():
        print(f"  {x.pert:9} score {x.score:+.2f}  margin {x.margin:+.2f}  "
              f"n={int(x.n_meas)}  {x.note}")
    drop = r[r["class"].isin(("IMMUNE", "UFM")) & ~(r.margin < 0)]
    if len(drop):
        print(f"\n  immune-mechanism genes that FAIL specificity or lack a margin:")
        for _, x in drop.iterrows():
            m = "no margin" if pd.isna(x.margin) else f"margin {x.margin:+.2f}"
            print(f"    {x.pert:9} score {x.score:+.2f}  {m}  n={int(x.n_meas)}")
    r.to_csv(a.out, index=False)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
