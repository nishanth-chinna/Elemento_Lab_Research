"""
PROPOSED expected directions for genes in the `external` split -- FOR REVIEW, NOT YET IN USE.

Why this exists
---------------
The scored candidate list is 59 genes, which gives ~33% power to detect a true rho of 0.20
and inflates any significant result by ~1.7x. Annotating externals raises n where it counts.
Simulation: genes labelled 0 add nothing (rho dilutes exactly as fast as the significance
threshold drops); only genes with a real non-zero direction buy power. +42 non-zero genes
takes power to roughly 55-60% and inflation down to ~1.3x.

Convention (identical to EXPECTED_DIRECTION in evaluate_runs.py)
---------------------------------------------------------------
    FAV = knocking this gene out should push cells TOWARD memory/effector
          (the gene is a brake, checkpoint, or negative regulator)
    UNF = knocking it out should push TOWARD exhaustion / away from effector
          (the gene is required for effector or memory function)
    AMB = defensible arguments both ways; reported but never scored

Blinding
--------
Drafted from the gene list alone. No run's predicted scores were consulted, so these labels
are not fitted to the results. THIS MUST STAY TRUE -- if you revise a direction after seeing
how a gene ranked, the correlation becomes circular and is worth less than the underpowered
version it replaced. Freeze this file before scoring anything with it.

Coverage
--------
The three conditions draw disjoint external samples (0 genes common to all three), so each
condition will pick up whichever of these it happens to contain. This is a per-condition
analysis; the three results cannot be pooled into one n.

Recommended use
---------------
Score with the high+med tier first (42 genes). The `low` tier is speculative -- a wrong
label lowers the true effect size and partly cancels the gain from larger n, so treat
low-tier inclusion as a sensitivity analysis rather than the primary result.
"""

# --------------------------------------------------------------------- high + med (n=42)
# The primary tier. Every entry here has a well-established, direction-specific role in
# T-cell activation, effector function, or inhibitory signalling.
EXTERNAL_HIGH_MED = {
    # --- brakes / checkpoints: KO expected FAVOURABLE -------------------------------
    "ADORA2A":  ("FAV", "checkpoint", "high"),  # adenosine A2A receptor; dominant cAMP-mediated
                                                # immunosuppressive axis in tumours
    "PIK3IP1":  ("FAV", "brake",      "high"),  # binds p110, dampens PI3K downstream of TCR
    "PTPN7":    ("FAV", "brake",      "high"),  # HePTP; hematopoietic phosphatase, inactivates ERK
    "SLA":      ("FAV", "brake",      "high"),  # Src-like adaptor; drives TCR-zeta/ZAP70 downmodulation
    "IGSF11":   ("FAV", "checkpoint", "med"),   # VSIG3, VISTA ligand
    "CD276":    ("FAV", "checkpoint", "med"),   # B7-H3, inhibitory B7 family
    "RASAL3":   ("FAV", "brake",      "med"),   # T-cell RasGAP; same family as RASA2 (existing candidate)
    "DGKG":     ("FAV", "brake",      "med"),   # diacylglycerol kinase; terminates DAG after TCR
    "DGKI":     ("FAV", "brake",      "med"),   # as DGKG; DGKA/DGKZ are existing candidates
    "DUSP14":   ("FAV", "brake",      "med"),   # MAPK phosphatase, negative feedback on TCR-ERK
    "EGLN1":    ("FAV", "brake",      "med"),   # PHD2; degrades HIF1A, KO stabilises glycolytic effector
    "JDP2":     ("FAV", "brake",      "med"),   # AP-1 repressor, antagonises BATF/JUN
    "MXD4":     ("FAV", "brake",      "med"),   # MAX dimerisation protein, antagonises MYC
    "BTG1":     ("FAV", "brake",      "med"),   # antiproliferative, restrains clonal expansion
    "CDKN2A":   ("FAV", "brake",      "med"),   # p16INK4a cell-cycle brake
    "EIF4EBP1": ("FAV", "brake",      "med"),   # 4E-BP1; represses cap-dependent translation
    "LGALS3":   ("FAV", "brake",      "med"),   # galectin-3; lattice formation restrains TCR
    "PTGDR":    ("FAV", "brake",      "med"),   # PGD2 receptor, cAMP-linked inhibitory signalling
    "USP18":    ("FAV", "brake",      "med"),   # negative regulator of type-I IFN signalling

    # --- required for effector / memory function: KO expected UNFAVOURABLE ----------
    "PPP3CA":   ("UNF", "required",   "high"),  # calcineurin catalytic subunit; NFAT activation
    "TRAC":     ("UNF", "required",   "high"),  # TCR alpha constant region
    "IL2":      ("UNF", "required",   "high"),  # the central T-cell growth/effector cytokine
    "IL12A":    ("UNF", "required",   "high"),  # IL-12 p35; Th1 / IFNG programme
    "SH2D2A":   ("UNF", "required",   "high"),  # TSAd; T-cell specific adapter, LCK regulation
    "ITGB2":    ("UNF", "required",   "high"),  # CD18/LFA-1; immune synapse and adhesion
    "PTK2B":    ("UNF", "required",   "med"),   # PYK2; TCR and integrin signalling
    "KSR1":     ("UNF", "required",   "med"),   # scaffold required for RAF-MEK-ERK
    "ITPR3":    ("UNF", "required",   "med"),   # IP3 receptor; store release after TCR
    "KCNN4":    ("UNF", "required",   "med"),   # KCa3.1; sustains calcium influx during activation
    "JAK2":     ("UNF", "required",   "med"),   # cytokine receptor signalling
    "IFNGR2":   ("UNF", "required",   "med"),   # IFN-gamma receptor chain
    "IL18R1":   ("UNF", "required",   "med"),   # IL-18 receptor; drives IFNG
    "AKT1":     ("UNF", "required",   "med"),   # PI3K-AKT effector differentiation
    "KLRK1":    ("UNF", "required",   "med"),   # NKG2D activating receptor
    "ICAM1":    ("UNF", "required",   "med"),   # adhesion, synapse stability
    "BIN2":     ("UNF", "required",   "med"),   # T-cell motility and synapse formation
    "ARHGEF6":  ("UNF", "required",   "med"),   # alphaPIX; Rac GEF downstream of TCR
    "GIMAP8":   ("UNF", "required",   "med"),   # GTPase of immunity-associated protein; T-cell survival
    "SLC16A1":  ("UNF", "required",   "med"),   # MCT1 lactate transport; glycolytic effector
    "PFKP":     ("UNF", "required",   "med"),   # phosphofructokinase; glycolytic commitment
    "SEMA4A":   ("UNF", "required",   "med"),   # semaphorin 4A; sustains Th1 differentiation
    "BIRC3":    ("UNF", "required",   "med"),   # cIAP2; non-canonical NF-kB survival signalling
}

# --------------------------------------------------------------------- low tier (n=41)
# Directionally plausible but individually weaker. Use as a sensitivity analysis.
EXTERNAL_LOW = {
    "RASAL1":   ("FAV", "brake",     "low"),
    "RASAL2":   ("FAV", "brake",     "low"),
    "EGLN3":    ("FAV", "brake",     "low"),
    "LGALS8":   ("FAV", "brake",     "low"),
    "TP53":     ("FAV", "brake",     "low"),
    "IL1R2":    ("FAV", "brake",     "low"),   # decoy IL-1 receptor
    "IL1RN":    ("FAV", "brake",     "low"),   # IL-1 receptor antagonist
    "PPP2R3B":  ("FAV", "brake",     "low"),
    "PPP6R1":   ("FAV", "brake",     "low"),
    "ITPKA":    ("FAV", "brake",     "low"),   # terminates IP3 signal
    "ARHGAP24": ("FAV", "brake",     "low"),
    "TIAL1":    ("FAV", "brake",     "low"),   # represses cytokine mRNA translation
    "PTPRK":    ("FAV", "brake",     "low"),
    "SIGLEC6":  ("FAV", "checkpoint","low"),
    "MILR1":    ("FAV", "checkpoint","low"),   # Allergin-1, ITIM-bearing
    "VSIG1":    ("FAV", "checkpoint","low"),
    "GATAD2A":  ("FAV", "chromatin", "low"),   # NuRD
    "CHD3":     ("FAV", "chromatin", "low"),   # NuRD
    "SAP30":    ("FAV", "chromatin", "low"),   # Sin3 corepressor
    "CBX4":     ("FAV", "chromatin", "low"),   # PRC1
    "BMI1":     ("FAV", "chromatin", "low"),   # PRC1
    "PCGF2":    ("FAV", "chromatin", "low"),   # PRC1
    "PHF1":     ("FAV", "chromatin", "low"),   # PRC2 accessory
    "PHF19":    ("FAV", "chromatin", "low"),   # PRC2 accessory
    "EPOP":     ("FAV", "chromatin", "low"),
    "CDYL2":    ("FAV", "chromatin", "low"),
    "PIK3AP1":  ("UNF", "required",  "low"),
    "TRIM8":    ("UNF", "required",  "low"),
    "VASP":     ("UNF", "required",  "low"),
    "ENAH":     ("UNF", "required",  "low"),
    "DBN1":     ("UNF", "required",  "low"),
    "KHDRBS1":  ("UNF", "required",  "low"),   # Sam68
    "PRMT1":    ("UNF", "required",  "low"),
    "SECTM1":   ("UNF", "required",  "low"),   # CD7 ligand
    "JAML":     ("UNF", "required",  "low"),
    "CALHM6":   ("UNF", "required",  "low"),
    "PHGDH":    ("UNF", "required",  "low"),
    "SYTL2":    ("UNF", "required",  "low"),
    "SYTL4":    ("UNF", "required",  "low"),
    "ATF4":     ("UNF", "required",  "low"),
    "PIM3":     ("UNF", "required",  "low"),
}

# --------------------------------------------------------------------- ambiguous (n=15)
# Real literature support in BOTH directions. Reported, never scored -- same treatment as
# FOXP3/IRF4/PRDM1 in the existing table.
EXTERNAL_AMB = {
    "EZH2":     ("AMB", "chromatin",  ""),  # required for Th1, yet inhibition boosts antitumour
    "MTOR":     ("AMB", "required",   ""),  # drives effector, but inhibition promotes memory
    "PPARG":    ("AMB", "lineage_tf", ""),
    "RORA":     ("AMB", "lineage_tf", ""),
    "RORC":     ("AMB", "lineage_tf", ""),  # already AMB-equivalent in the main table
    "NFKBIZ":   ("AMB", "required",   ""),
    "RELB":     ("AMB", "required",   ""),
    "CD83":     ("AMB", "checkpoint", ""),
    "CD74":     ("AMB", "required",   ""),
    "EBI3":     ("AMB", "checkpoint", ""),  # shared by IL-27 (pro) and IL-35 (suppressive)
    "PVR":      ("AMB", "checkpoint", ""),  # ligand for inhibitory TIGIT and activating DNAM-1
    "KLRB1":    ("AMB", "checkpoint", ""),
    "TFCP2L1":  ("AMB", "lineage_tf", ""),
    "PARD3":    ("AMB", "required",   ""),
    "IL23R":    ("AMB", "required",   ""),
}

# Genes already inside a signature panel are deliberately excluded, since leave-one-out
# already governs how they are handled: BTLA, CD200, CTSW, CXCR3, DUSP4, GNLY, GZMA,
# IKZF2, IL21, LEF1.
#
# Cell-cycle and DNA-replication genes (PCNA, RAD51, BRCA1/2, CCNA2, CCNB2, BUB1, CDC6,
# MCM10, POLA1, RPA1/3 ...) are deliberately left unlabelled. Knocking them out impairs
# proliferation generally, which is a different axis from memory/effector-versus-exhaustion;
# labelling them would inject signal that has nothing to do with the phenotype being scored.
