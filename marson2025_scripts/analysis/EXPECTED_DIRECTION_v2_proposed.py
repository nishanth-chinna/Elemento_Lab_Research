"""
PROPOSED restratification of the CD4 expected directions. NOT IN USE -- review first.

Problem it addresses: 46 of the 58 scored genes sit at +/-2.0 and only 12 carry an
intermediate weight, so the "confidence-weighted" correlation is effectively a binary
contrast. Worse, direction is perfectly confounded with functional class (every UNF is
`required`; every FAV is brake/checkpoint/chromatin/exhaustion_tf), so the rho mostly
tests whether the model separates TCR-signalling genes from brakes -- it cannot test
ranking WITHIN either side, which is the finer claim worth making.

What changed: the single +/-2.0 block is split by EVIDENCE TYPE, which is a criterion
independent of anything this project measured:

  |3|  in vivo evidence that the knockout changes anti-tumour T-cell function
       (adoptive transfer / CAR-T / tumour models), or the gene is indispensable for
       TCR signal initiation (no signal at all without it).
  |2|  strong human in vitro or screen evidence, or a clinically validated axis, but
       without the in vivo knockout result.
  |1|  suggestive or indirect evidence; mechanism plausible, effect not established.
  |0.5| contested, or minimal evidence either way.

HONESTY CAVEAT, read before using this: these tiers were written AFTER the rankings were
seen. They are not blind. The direction labels are unchanged from the frozen version -- only
the magnitudes move, and only within a direction -- so the sign test and the AUC are
unaffected by construction. But any rho computed with these weights is no longer a clean
out-of-sample number, and it should be reported as a sensitivity analysis against the frozen
weights, never as the headline. If a blind version is wanted, someone who has not seen the
scores should assign the tiers from the criteria above.

Compare the two with:
    python compare_weight_schemes.py
"""

# gene -> (direction, class, tier)   tier maps to |weight| 3 / 2 / 1 / 0.5
EXPECTED_DIRECTION_V2 = {
    # ---- FAVOURABLE, |3|: in vivo knockout evidence in tumour / adoptive-transfer models
    "CBLB":    ("FAV", "brake", 3),
    "SOCS1":   ("FAV", "brake", 3),
    "PTPN2":   ("FAV", "brake", 3),
    "RASA2":   ("FAV", "brake", 3),
    "TNFAIP3": ("FAV", "brake", 3),
    "ZC3H12A": ("FAV", "brake", 3),
    "TOX":     ("FAV", "exhaustion_tf", 3),
    "TET2":    ("FAV", "chromatin", 3),

    # ---- FAVOURABLE, |2|: strong human in vitro / screen evidence, or clinical axis
    "PDCD1":   ("FAV", "checkpoint", 2),
    "CTLA4":   ("FAV", "checkpoint", 2),
    "LAG3":    ("FAV", "checkpoint", 2),
    "HAVCR2":  ("FAV", "checkpoint", 2),
    "TIGIT":   ("FAV", "checkpoint", 2),
    "NR4A1":   ("FAV", "exhaustion_tf", 2),
    "NR4A2":   ("FAV", "exhaustion_tf", 2),
    "NR4A3":   ("FAV", "exhaustion_tf", 2),
    "DGKA":    ("FAV", "brake", 2),
    "DGKZ":    ("FAV", "brake", 2),
    "PTPN22":  ("FAV", "brake", 2),
    "UBASH3A": ("FAV", "brake", 2),
    "CUL5":    ("FAV", "brake", 2),
    "ELOB":    ("FAV", "brake", 2),

    # ---- FAVOURABLE, |1|: suggestive / indirect
    "MEF2D":   ("FAV", "brake", 1),
    "ENTPD1":  ("FAV", "checkpoint", 1),
    "FLI1":    ("FAV", "chromatin", 1),
    "MED12":   ("FAV", "chromatin", 1),
    "RNF20":   ("FAV", "chromatin", 1),
    "SUV39H1": ("FAV", "chromatin", 1),
    "TMEM222": ("FAV", "chromatin", 1),

    # ---- FAVOURABLE, |0.5|: contested
    "ARID1A":  ("FAV", "chromatin", 0.5),
    "TOX2":    ("FAV", "exhaustion_tf", 0.5),
    "CD5":     ("FAV", "brake", 0.5),

    # ---- UNFAVOURABLE, |3|: TCR signal initiation, nothing happens without them
    "CD247":   ("UNF", "required", 3),
    "LCK":     ("UNF", "required", 3),
    "ZAP70":   ("UNF", "required", 3),
    "LAT":     ("UNF", "required", 3),
    "LCP2":    ("UNF", "required", 3),
    "PLCG1":   ("UNF", "required", 3),
    "ITK":     ("UNF", "required", 3),
    "VAV1":    ("UNF", "required", 3),
    "GRAP2":   ("UNF", "required", 3),

    # ---- UNFAVOURABLE, |2|: NF-kB module, costimulation, cytokine signalling, lineage TFs
    "CARD11":  ("UNF", "required", 2),
    "BCL10":   ("UNF", "required", 2),
    "MALT1":   ("UNF", "required", 2),
    "RELA":    ("UNF", "required", 2),
    "CD28":    ("UNF", "required", 2),
    "ICOS":    ("UNF", "required", 2),
    "IL2RB":   ("UNF", "required", 2),
    "IL2RG":   ("UNF", "required", 2),
    "JAK1":    ("UNF", "required", 2),
    "JAK3":    ("UNF", "required", 2),
    "STAT5B":  ("UNF", "required", 2),
    "RHOH":    ("UNF", "required", 2),
    "MYB":     ("UNF", "required", 2),
    "TBX21":   ("UNF", "required", 2),
    "TCF7":    ("UNF", "required", 2),

    # ---- UNFAVOURABLE, |1|
    "BATF":    ("UNF", "required", 1),
    "BCL6":    ("UNF", "required", 1),
}

TIER_TO_WEIGHT = {3: 3.0, 2: 2.0, 1: 1.0, 0.5: 0.5}


def weights():
    """gene -> signed weight."""
    return {g: TIER_TO_WEIGHT[t] * (1.0 if d == "FAV" else -1.0)
            for g, (d, _, t) in EXPECTED_DIRECTION_V2.items()}
