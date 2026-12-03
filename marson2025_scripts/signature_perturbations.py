"""Curated perturbation targets grouped by the signature each is expected to move.

Used by filter_marson2025_v2.py as the deliberate "priority" arm, alongside the existing
stratified-random background. The current 240-perturbation datasets were drawn at RANDOM
within effect-size tiers, so only ~6 of the 62 rho candidates are in them and the other 52
are scored with no ground truth. These lists exist to fix that.

Each gene is a KNOCKOUT target. Membership says which signature the KO is expected to move,
not that the gene is in that signature's readout panel -- though panel members are included
deliberately, so leave-one-out self-knockout gives a positive control with a known answer.

`direction` records the prior expectation for T-cell function, matching the EXPECTED_DIRECTION
weights used by the ranking:
  FAV    knockout expected to IMPROVE effector/memory function. The real discovery candidates.
  UNF    knockout expected to IMPAIR it.
  MARKER the gene is itself in the 41-gene readout panel.

MARKERs are POSITIVE CONTROLS, NOT DISCOVERY CANDIDATES. Leave-one-out removes a gene from
its own panel but cannot remove co-regulation among the other 14 panel members, so the panel
moves partly for trivial reasons. Useful as a sanity check (if PDCD1 KO does not lower the
panel, something is broken); never count one toward a regulator result. 21 of these genes are
MARKERs.

WHY THE TCR ARM EXISTS: the exhaustion arm is 24 FAV / 0 UNF, so within exhaustion every gene
carries the same expected sign and direction prediction is undefined. The TCR arm supplies 13
of the 20 UNF genes in the whole dataset. But note direction is then CONFOUNDED with arm, so a
pooled direction metric really measures "exhaustion gene vs TCR gene" -- report per arm.

GATES (applied in filter_marson2025_v2.py, not here). Background arm keeps v1's strict
baseMean>10 / pct_knockdown>75. The priority arm uses baseMean>25 / pct_knockdown>55, which
recovers 11 genes that miss 75% modestly while being highly expressed -- a 60% knockdown of a
gene at baseMean 389 is still a real perturbation: SOCS1 61%/389, CBLB 68%/194, CD247 68%/168,
GRAP2 60%/128, DGKA 69%/112, ELOB 74.6%/107, FLI1 73%/64, CUL5 74.5%/50, TNFAIP3 59%/46,
RELA 71%/31, SUV39H1 56%/27. CUL5 and ELOB miss the strict gate by a tenth of a percent.

PERMANENTLY UNTESTABLE IN THIS SCREEN -- listed here anyway so the absence is explicit rather
than silent, and so nobody re-adds them expecting them to appear:
  no on-target KD at all : TOX, TOX2, TIGIT, PRDM1, JAK1, JAK3, IL2RG, TCEB2
  not expressed          : NR4A1 (baseMean 0.8), DGKZ (9.5)
  knockdown too weak     : ARID1A 40%, IRF4 46%, ZC3H12A 48%, BCL6 49%, ITK 31%, SUV39H1 56%
  broken guide           : RHOH (pct_kd -59%, expression went UP)
TOX is the loss that matters: the exhaustion master TF cannot be tested at any threshold, so
"exhaustion reversal via TOX" is not answerable from this data.
"""

EXHAUSTION = {
    # checkpoints / surface markers (panel members: self-KO positive controls)
    "PDCD1": "MARKER", "CTLA4": "MARKER", "LAG3": "MARKER", "HAVCR2": "MARKER",
    "TIGIT": "MARKER", "ENTPD1": "MARKER", "BTLA": "MARKER", "CD200R1": "MARKER",
    "VSIR": "MARKER", "CD38": "MARKER", "CD101": "MARKER",
    # exhaustion transcription factors
    "TOX": "FAV", "TOX2": "FAV", "NR4A1": "FAV", "NR4A2": "FAV", "NR4A3": "FAV",
    "PRDM1": "FAV", "BATF": "FAV", "IRF4": "UNF", "EOMES": "FAV",
    "ID2": "FAV", "MAF": "FAV", "EGR2": "FAV", "EGR3": "FAV", "VHL": "FAV",
    # negative regulators of TCR signalling -- KO expected FAVOURABLE
    "PTPN2": "FAV", "PTPN11": "FAV", "PTPN6": "FAV", "CBLB": "FAV", "SOCS1": "FAV",
    "SOCS3": "FAV", "CISH": "FAV", "ZC3H12A": "FAV", "TNFAIP3": "FAV", "RASA2": "FAV",
    "TCEB2": "FAV", "ELOB": "FAV", "CUL5": "FAV", "RNF125": "FAV", "UBASH3A": "FAV",
    "DGKA": "FAV", "DGKZ": "FAV", "SLA": "FAV", "SLA2": "FAV", "TMEM222": "FAV",
    # chromatin / epigenetic regulators of exhaustion
    "ARID1A": "FAV", "SMARCB1": "FAV", "DNMT3A": "FAV", "TET2": "FAV",
    "SUV39H1": "FAV", "EZH2": "FAV", "KDM6B": "FAV", "BRD9": "FAV",
    "MED12": "FAV", "RNF20": "FAV", "FLI1": "FAV",
}

MEM_EFF_STEMNESS = {
    # memory / stemness transcription factors -- KO expected UNFAVOURABLE
    "TCF7": "UNF", "LEF1": "UNF", "FOXO1": "UNF", "BACH2": "UNF", "MYB": "UNF",
    "ID3": "UNF", "BCL6": "UNF", "KLF2": "UNF", "SATB1": "UNF", "FOXP1": "UNF",
    # markers (panel members)
    "SELL": "MARKER", "IL7R": "MARKER", "CCR7": "MARKER", "CXCR3": "MARKER",
    "CD40LG": "MARKER", "TBX21": "MARKER",
    # IL-2 / STAT5 axis -- required for memory
    "IL2RA": "UNF", "IL2RB": "UNF", "IL2RG": "UNF", "JAK1": "UNF", "JAK3": "UNF",
    "STAT5A": "UNF", "STAT5B": "UNF",
}

CYTOTOXICITY = {
    "PRF1": "MARKER", "GZMA": "MARKER", "GZMB": "MARKER", "GZMK": "MARKER",
    "GNLY": "MARKER", "NKG7": "MARKER", "IFNG": "MARKER", "TNF": "MARKER",
    "CCL3": "MARKER", "CCL4": "MARKER",
    "RUNX3": "UNF", "ZEB2": "UNF", "STAT4": "UNF", "IL12RB1": "UNF", "IL12RB2": "UNF",
}

TREG = {
    "FOXP3": "MARKER", "IKZF2": "MARKER", "TNFRSF18": "MARKER", "LRRC32": "MARKER",
    "STUB1": "FAV", "USP22": "FAV", "CBFB": "UNF", "RUNX1": "UNF",
}

TCR_SIGNALLING = {
    # required for activation -- KO expected UNFAVOURABLE (negative-direction controls)
    "ZAP70": "UNF", "LAT": "UNF", "LCK": "UNF", "PLCG1": "UNF", "VAV1": "UNF",
    "ITK": "UNF", "CARD11": "UNF", "BCL10": "UNF", "MALT1": "UNF", "RELA": "UNF",
    "CD28": "UNF", "ICOS": "UNF", "CD247": "UNF", "LCP2": "UNF", "GRAP2": "UNF",
    "RHOH": "UNF", "CD5": "FAV", "MEF2D": "UNF", "PRKCQ": "UNF", "SH2D1A": "UNF",
}

# Functional subgroups WITHIN the exhaustion arm. 13 of its 30 genes are negative
# regulators of TCR signalling, so a random split puts pathway relatives on both sides and
# held-out performance is then partly predictable from a neighbour rather than learned.
# The split generator stratifies within these, and holds one subgroup out whole so a
# novel-mechanism result can be read separately from a near-generalisation one.
EXHAUSTION_SUBGROUPS = {
    "neg_regulators": ["CBLB", "CISH", "CUL5", "DGKA", "ELOB", "PTPN2", "PTPN6", "PTPN11",
                       "RASA2", "RNF125", "SLA2", "SLA", "SOCS1", "SOCS3", "UBASH3A",
                       "TCEB2", "TMEM222", "ZC3H12A", "TNFAIP3", "DGKZ"],
    "transcription_factors": ["BATF", "EGR2", "EGR3", "FLI1", "ID2", "MAF", "NR4A1",
                              "NR4A2", "NR4A3", "PRDM1", "IRF4", "EOMES", "TOX", "TOX2"],
    "chromatin": ["ARID1A", "BRD9", "DNMT3A", "EZH2", "KDM6B", "MED12", "RNF20",
                  "SMARCB1", "SUV39H1", "TET2"],
    "checkpoints": ["PDCD1", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "ENTPD1", "BTLA",
                    "CD200R1", "VSIR", "CD38", "CD101"],
    "other": ["VHL"],
}

def exhaustion_subgroup(gene):
    """Which functional subgroup an exhaustion-arm gene belongs to ('unassigned' if none)."""
    for name, members in EXHAUSTION_SUBGROUPS.items():
        if gene in members:
            return name
    return "unassigned"

SIGNATURE_SETS = {
    "exhaustion":  EXHAUSTION,
    "mem_eff":     MEM_EFF_STEMNESS,
    "cytotoxicity": CYTOTOXICITY,
    "treg":        TREG,
    "tcr":         TCR_SIGNALLING,
}

def all_priority_genes():
    """Flat dict gene -> (signature, direction); first signature wins on overlap."""
    out = {}
    for sig, d in SIGNATURE_SETS.items():
        for g, direction in d.items():
            out.setdefault(g, (sig, direction))
    return out

if __name__ == "__main__":
    a = all_priority_genes()
    print(f"{len(a)} unique priority genes across {len(SIGNATURE_SETS)} signatures")
    for sig, d in SIGNATURE_SETS.items():
        print(f"  {sig:14s} {len(d):3d} genes")
