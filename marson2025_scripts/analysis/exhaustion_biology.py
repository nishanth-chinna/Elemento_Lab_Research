"""T cell exhaustion biology: what is established, for CD8 and for CD4 separately.

Scope is the BIOLOGY of the exhausted state -- how it is defined, what drives it, what marks
it. Not CRISPR screens of anti-tumour function; those mostly measure infiltration or
expansion and are a different question.

WHY THE SPLIT. This project's data is CD4 and the target is CD4 TILs in LUAD. The field is
overwhelmingly CD8, and the CD4 program is NOT a relabelled copy -- Crawford 2014 found a
distinct inhibitory-receptor repertoire and a distinct TF bias, and a 2026 review argues TOX
itself inverts between the lineages. Entries are kept apart so cross-lineage imports stay
visible as assumptions.

verified: `read` = fetched and read the paper. `summary` = from a search result or citing
review, not checked against the primary. genes = genes the finding implicates; empty means
the finding is about structure or definitions rather than specific genes.
"""
from typing import NamedTuple


class Finding(NamedTuple):
    topic: str        # subsets | transcription | epigenetics | metabolism | markers | scope
    claim: str
    source: str
    link: str
    verified: str
    genes: tuple


# =======================================================================================
# SOURCES. Every paper the findings below rest on. `key` matches Finding.source exactly;
# __main__ asserts the two stay in sync, so a finding can never cite something not listed
# here. `kind`: primary = reports its own experiments; review = secondary.
# =======================================================================================
class Source(NamedTuple):
    key: str
    citation: str
    kind: str         # primary | review
    link: str
    verified: str     # read | summary
    assay: str        # what the study measured: exhaustion | expansion | infiltration
                      # | effector | immunosuppression | persistence | validation | meta
    lineage: str      # CD4 | CD8 | CAR-T | TCR-T | TIL | bulk human | both


SOURCES = [
    Source("Crawford 2014, Immunity 40:289",
           "Crawford A, Angelosanto JM, Kao C, Doering TA, Odorizzi PM, Barnett BE, "
           "Wherry EJ. Molecular and transcriptional basis of CD4+ T cell dysfunction "
           "during chronic infection. Immunity 2014;40(2):289-302. PMID 24530057.",
           "primary", "https://pmc.ncbi.nlm.nih.gov/articles/PMC3990591/", "read", "exhaustion", "CD4"),
    Source("Balanca 2021, JCI Insight 6:e142513",
           "Balanca CC, Salvioni A, Scarlata CM, et al. PD-1 blockade restores helper "
           "activity of tumor-infiltrating, exhausted PD-1hiCD39+ CD4 T cells. JCI "
           "Insight 2021;6(2):e142513.",
           "primary", "https://insight.jci.org/articles/view/142513", "read", "exhaustion", "CD4"),
    Source("Multiomic profiling of chronically activated CD4 T cells, 2024",
           "Multiomic profiling of chronically activated CD4+ T cells identifies "
           "drivers of exhaustion and metabolic reprogramming. 2024. PMC11703073.",
           "primary", "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11703073/", "read", "exhaustion", "CD4"),
    Source("Front Immunol 2026;17:1957165 (reviewing Naizir 2026)",
           "Front Immunol 2026;17:1957165 -- review arguing TOX has a dual role, "
           "effector-promoting in CD4 and exhaustion-driving in CD8. Its mechanistic "
           "evidence for the CD4 side is a single study, Naizir et al. 2026, which I "
           "have NOT read.",
           "review", "https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2026.1957165/full", "read", "exhaustion", "CD4"),
    Source("Baessler & Vignali 2024, Annu Rev Immunol 42:179",
           "Baessler A, Vignali DAA. T cell exhaustion. Annu Rev Immunol "
           "2024;42:179-206.",
           "review", "https://www.annualreviews.org/doi/pdf/10.1146/annurev-immunol-090222-110914", "summary", "meta", "both"),
    Source("CD4+ T cell dysfunction in cancer, 2025, J Exp Med 222:e20241417",
           "CD4+ T cell dysfunction in cancer. J Exp Med 2025;222(9):e20241417. Fetch "
           "blocked (403).",
           "review", "https://rupress.org/jem/article/222/9/e20241417/278181/", "summary", "meta", "CD4"),
    Source("Immunity 2026, S1074-7613(26)00231-1",
           "Stem-like precursors of exhausted Th cells upheld by a Tox-Myb-Eomes "
           "transcriptional hierarchy propagate Th cell responses in chronic "
           "infection. Immunity 2026. Fetch blocked (403); too recent for PMC.",
           "primary", "https://www.cell.com/immunity/fulltext/S1074-7613(26)00231-1", "summary", "exhaustion", "CD4"),
    Source("Cell Reports 2024, S2211-1247(24)00125-6",
           "Stem-like progenitor and terminally differentiated TFH-like CD4+ T cell "
           "exhaustion in the tumor microenvironment. Cell Reports 2024. Fetch "
           "blocked.",
           "primary", "https://www.cell.com/cell-reports/fulltext/S2211-1247(24)00125-6", "summary", "exhaustion", "CD4"),
    Source("2024, PMC11167179",
           "Molecular and transcriptional basis of bidirectional CD4+ T cell "
           "exhaustion in oropharyngeal squamous cell carcinoma. 2024. PMC11167179.",
           "primary", "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11167179/", "summary", "exhaustion", "CD4"),
    Source("2025, OncoImmunology 14:2521392",
           "Cancer cells accelerate exhaustion of persistently activated mouse CD4+ T "
           "cells. OncoImmunology 2025;14:2521392.",
           "primary", "https://www.tandfonline.com/doi/full/10.1080/2162402X.2025.2521392", "summary", "exhaustion", "CD4"),
    Source("Beltra 2020, Immunity 52:825",
           "Beltra JC, Manne S, Abdel-Hakeem MS, Kurachi M, Giles JR, Chen Z, et al. "
           "Developmental relationships of four exhausted CD8+ T cell subsets reveals "
           "underlying transcriptional and epigenetic landscape control mechanisms. "
           "Immunity 2020;52(5):825-841.e8. PMID 32396847.",
           "primary", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8360766/", "read", "exhaustion", "CD8"),
    Source("Hudson 2019, Immunity 51:1043",
           "Hudson WH, Gensheimer J, Hashimoto M, et al. Proliferating transitory T "
           "cells with an effector-like transcriptional signature emerge from PD-1+ "
           "stem-like CD8+ T cells during chronic infection. Immunity "
           "2019;51(6):1043-1058.e4.",
           "primary", "https://pmc.ncbi.nlm.nih.gov/articles/PMC6920571/", "read", "exhaustion", "CD8"),
    Source("Seo 2019, PNAS 116:12410",
           "Seo H, Chen J, Gonzalez-Avalos E, et al. TOX and TOX2 transcription "
           "factors cooperate with NR4A transcription factors to impose CD8+ T cell "
           "exhaustion. PNAS 2019;116(25):12410-12415.",
           "primary", "https://www.pnas.org/doi/10.1073/pnas.1905675116", "read", "exhaustion", "CD8"),
    Source("Khan 2019, Nature 571:211; Chen 2019, Nature 567:530",
           "TWO papers. Khan O, Giles JR, McDonald S, et al. TOX transcriptionally and "
           "epigenetically programs CD8+ T cell exhaustion. Nature 2019;571:211-218. "
           "AND Chen J, Lopez-Moyado IF, Seo H, et al. NR4A transcription factors "
           "limit CAR T cell function in solid tumours. Nature 2019;567:530-534.",
           "primary", "https://doi.org/10.1038/s41586-019-0985-x", "summary", "exhaustion", "CD8/CAR-T"),
    Source("Ghoneim 2017, Cell 170:142",
           "Ghoneim HE, Fan Y, Moustaki A, et al. De novo epigenetic programs inhibit "
           "PD-1 blockade-mediated T cell rejuvenation. Cell 2017;170(1):142-157.",
           "primary", "https://pmc.ncbi.nlm.nih.gov/articles/PMC10352049/", "summary", "exhaustion", "CD8"),
    Source("Belk 2022, Cancer Cell 40:768",
           "Belk JA, Yao W, Ly N, Freitas KA, Chen YT, Shi Q, et al. Genome-wide "
           "CRISPR screens of T cell exhaustion identify chromatin remodeling factors "
           "that limit T cell persistence. Cancer Cell 2022;40(7):768-786.e7.",
           "primary", "https://doi.org/10.1016/j.ccell.2022.06.001", "summary", "exhaustion", "CD8"),
    Source("Scharping 2021, Nat Immunol 22:205; Peralta 2024, Nat Immunol 25:2297",
           "TWO papers. Scharping NE, Rivadeneira DB, Menk AV, et al. Mitochondrial "
           "stress induced by continuous stimulation under hypoxia rapidly drives T "
           "cell exhaustion. Nat Immunol 2021;22:205-215. AND Peralta RM, Xie B, "
           "Lontos K, et al. Dysfunction of exhausted T cells is enforced by "
           "MCT11-mediated lactate metabolism. Nat Immunol 2024;25:2297-2307.",
           "primary", "https://doi.org/10.1038/s41590-024-01999-3", "summary", "exhaustion", "CD8"),
    Source("Front Immunol 2026;17:1841281",
           "Front Immunol 2026;17:1841281 -- review of exhaustion transcriptional "
           "control.",
           "review", "https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2026.1841281/full", "summary", "meta", "CD8"),
    Source("Front Immunol 2026;17:1913598",
           "Front Immunol 2026;17:1913598 -- review of epigenetic regulation of CD8 "
           "exhaustion.",
           "review", "https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2026.1913598/full", "summary", "meta", "CD8"),
    Source("Freitas 2022, Science 378:eabn5647",
           "Freitas KA, Belk JA, Sotillo E, Quinn PJ, Ramello MC, Malipatlolla M, et "
           "al. Enhanced T cell effector activity by targeting the Mediator kinase "
           "module. Science 2022;378:eabn5647.",
           "primary", "https://doi.org/10.1126/science.abn5647", "summary", "exhaustion", "CD8/CAR-T"),
    Source("Tay 2024, Cell Rep Med 5:101804",
           "Tay T, Bommakanti G, Jaensch E, Gorthi A, Reddy IK, Hu Y, et al. "
           "Degradation of IKZF1 prevents epigenetic progression of T cell exhaustion "
           "in an antigen-specific assay. Cell Rep Med 2024;5:101804.",
           "primary", "https://doi.org/10.1016/j.xcrm.2024.101804", "summary", "exhaustion", "bulk human"),
    Source("Trefny 2023, Nat Commun 14:86",
           "Trefny MP, Kirchhammer N, Maur P, Natoli M, Schmid D, Germann M, et al. "
           "Deletion of SNX9 alleviates CD8 T cell exhaustion for effective cellular "
           "cancer immunotherapy. Nat Commun 2023;14:86.",
           "primary", "https://doi.org/10.1038/s41467-022-35583-w", "summary", "exhaustion", "TCR-T"),
    Source("Zhou 2023, Nature 624:154",
           "Zhou P, Shi H, Huang H, Sun X, Yuan S, Chapman NM, et al. Single-cell "
           "CRISPR screens in vivo map T cell fate regulomes in cancer. Nature "
           "2023;624:154-63. Perturb-seq; ETS1 restricts Tpex->Tex, RBPJ restrains "
           "terminal Tex, IKAROS loss traps cells in Tpex.",
           "primary", "https://doi.org/10.1038/s41586-023-06733-x", "summary", "exhaustion", "CD8"),
    Source("Fumagalli 2026, Mol Ther",
           "Fumagalli M, An D, Simula L, Combe C, Aziez L, Simoni Y, et al. An in vivo "
           "CRISPR screen unveils promising target genes to improve CAR-T cell "
           "efficacy in a solid tumor model. Mol Ther 2026.",
           "primary", "https://doi.org/10.1016/j.ymthe.2026.04.009", "summary", "exhaustion", "CAR-T"),
    Source("Jain 2024, Cancer Discov 14:142",
           "Jain N, Zhao Z, Koche RP, Antelope C, Gozlan Y, Montalbano A, et al. "
           "Disruption of SUV39H1-mediated H3K9 methylation sustains CAR T-cell function. "
           "Cancer Discov 2024;14(1):142-157. Companion paper same issue: Lopez-Cobo S, "
           "et al. SUV39H1 ablation enhances long-term CAR T function in solid tumors. "
           "Cancer Discov 2024;14(1):120-141.",
           "primary", "https://doi.org/10.1158/2159-8290.CD-22-1319", "summary",
           "exhaustion", "CD8/CAR-T"),
    Source("Xu 2025, J Exp Med 222:e20241133",
           "Xu J, Jia Z, Zhao X, Wang L, Jin G, Li Z, et al. BCOR and ZC3H12A suppress "
           "a core stemness program in exhausted CD8+ T cells. J Exp Med "
           "2025;222:e20241133.",
           "primary", "https://doi.org/10.1084/jem.20241133", "summary", "exhaustion", "CD8"),
    Source("LaFleur 2019, Nat Immunol 20:1335",
           "LaFleur MW, Nguyen TH, Coxe MA, Miller BC, Yates KB, Gillis JE, et al. "
           "PTPN2 regulates the generation of exhausted CD8+ T cell subpopulations and "
           "restrains tumor immunity. Nat Immunol 2019;20:1335-47.",
           "primary", "https://doi.org/10.1038/s41590-019-0480-4", "summary", "exhaustion", "CD8"),
    Source("Chen 2021, Cell 184:1262",
           "Chen Z, Arai E, Khan O, Zhang Z, Ngiow SF, He Y, et al. In vivo CD8+ T "
           "cell CRISPR screening reveals control by Fli1 in infection and cancer. "
           "Cell 2021;184:1262-1280.e22.",
           "primary", "https://doi.org/10.1016/j.cell.2021.02.019", "summary", "exhaustion", "CD8"),
    Source("Wu 2023, Nat Immunol 24:1318",
           "Wu VH, Yung BS, Faraji F, Saddawi-Konefka R, Wang Z, Wenzel AT, et al. The "
           "GPCR-Gas-PKA signaling axis promotes T cell dysfunction and cancer "
           "immunotherapy failure. Nat Immunol 2023;24(8):1318-30.",
           "primary", "https://doi.org/10.1038/s41590-023-01529-7", "summary", "exhaustion", "CD8"),
    Source("Chen 2019b, Immunity 51:840",
           "Chen Z, Ji Z, Ngiow SF, Manne S, Cai Z, Huang AC, et al. TCF-1-centered "
           "transcriptional network drives an effector versus exhausted CD8 T cell- "
           "fate decision. Immunity 2019;51(5):840-855.e5.",
           "primary", "https://doi.org/10.1016/j.immuni.2019.09.013", "summary", "exhaustion", "CD8"),
    Source("Beltra 2023, Immunity 56:2699",
           "Beltra J-C, Abdel-Hakeem MS, Manne S, Zhang Z, Huang H, Kurachi M, et al. "
           "Stat5 opposes the transcription factor Tox and rewires exhausted CD8+ T "
           "cells toward durable effector-like states during chronic antigen exposure. "
           "Immunity 2023;56:2699-2718.e11.",
           "primary", "https://doi.org/10.1016/j.immuni.2023.11.005", "summary", "exhaustion", "CD8"),
    Source("Hashimoto 2022, Nature 610:173",
           "Hashimoto M, Araki K, Cardenas MA, Li P, Jadhav RR, Kissick HT, et al. "
           "PD-1 combination therapy with IL-2 modifies CD8+ T cell exhaustion "
           "program. Nature 2022;610:173-81.",
           "primary", "https://doi.org/10.1038/s41586-022-05257-0", "summary", "exhaustion", "CD8"),
    Source("Giles 2022, Nat Immunol 23:1600",
           "Giles JR, Ngiow SF, Manne S, Baxter AE, Khan O, Wang P, et al. Shared and "
           "distinct biological circuits in effector, memory and exhausted CD8+ T "
           "cells revealed by temporal single-cell transcriptomics and epigenetics. "
           "Nat Immunol 2022;23(11):1600-13.",
           "primary", "https://doi.org/10.1038/s41590-022-01338-4", "summary", "exhaustion", "CD8"),
    Source("Daniel 2022, Nat Immunol 23:1614",
           "Daniel B, Yost KE, Hsiung S, Sandor K, Xia Y, Qi Y, et al. Divergent "
           "clonal differentiation trajectories of T cell exhaustion. Nat Immunol "
           "2022;23(11):1614-27.",
           "primary", "https://doi.org/10.1038/s41590-022-01337-5", "summary", "exhaustion", "CD8"),
    Source("Fagerberg 2025, Science 387:eadn2337",
           "Fagerberg E, Attanasio J, Dien C, Singh J, Kessler EA, Abdullah L, et al. "
           "KLF2 maintains lineage fidelity and suppresses CD8 T cell exhaustion "
           "during acute LCMV infection. Science 2025;387:eadn2337. KLF2 loss is "
           "UNFAVOURABLE.",
           "primary", "https://doi.org/10.1126/science.adn2337", "summary", "exhaustion", "CD8"),
    Source("Zheng 2021, Blood 138:122",
           "Zheng W, Wei J, Zebley C, Jones LL, Dhungana Y, Wang Y-D, et al. Regnase-1 "
           "suppresses TCF-1+ precursor exhausted T cell formation to limit CAR T cell "
           "responses against ALL. Blood 2021;138(2):122-35.",
           "primary", "https://doi.org/10.1182/blood.2020009309", "summary", "exhaustion", "CAR-T"),
    Source("Wang 2024, J Exp Med 221:e20232368",
           "Wang L, Jin G, Zhou Q, Liu Y, Zhao X, Li Z, et al. Induction of immortal- "
           "like and functional CAR T cells by defined factors. J Exp Med "
           "2024;221:e20232368. BCOR+Regnase-1 dual edit.",
           "primary", "https://doi.org/10.1084/jem.20232368", "summary", "persistence", "CAR-T"),
    Source("Shifrut 2018, Cell 175:1958",
           "Shifrut E, Carnevale J, Tobin V, Roth TL, Woo JM, Bui CT, et al. Genome- "
           "wide CRISPR screens in primary human T cells reveal key regulators of "
           "immune function. Cell 2018;175(7):1958-1971.e15.",
           "primary", "https://doi.org/10.1016/j.cell.2018.10.024", "summary", "expansion", "CD8"),
    Source("Sutra Del Galy 2021, Sci Immunol 6:eabe8219",
           "Sutra Del Galy A, Menegatti S, Fuentealba J, Lucibello F, Perrin L, Helft "
           "J, et al. In vivo genome-wide CRISPR screens identify SOCS1 as intrinsic "
           "checkpoint of CD4+ TH1 cell response. Sci Immunol 2021;6(66):eabe8219. THE "
           "ONLY CD4 SCREEN in Wong Table 1.",
           "primary", "https://doi.org/10.1126/sciimmunol.abe8219", "summary", "expansion", "CD4"),
    Source("Schlabach 2023, J Clin Invest 133:e163096",
           "Schlabach MR, Lin S, Collester ZR, Wrocklage C, Shenker S, Calnan C, et "
           "al. Rational design of a SOCS1-edited tumor-infiltrating lymphocyte "
           "therapy using CRISPR/Cas9 screens. J Clin Invest 2023;133:e163096.",
           "primary", "https://doi.org/10.1172/jci163096", "summary", "expansion/infiltration", "TIL/CD8"),
    Source("Knudsen 2025, Nature 646:953",
           "Knudsen NH, Escobar G, Korell F, Kienka T, Nobrega C, Anderson S, et al. "
           "In vivo CRISPR screens identify modifiers of CAR T cell function in "
           "myeloma. Nature 2025;646(8086):953-62.",
           "primary", "https://doi.org/10.1038/s41586-025-09489-8", "summary", "expansion", "CAR-T"),
    Source("Zhao 2021, Cell Rep 37:110083",
           "Zhao H, Liu Y, Wang L, Jin G, Zhao X, Xu J, et al. Genome-wide fitness "
           "gene identification reveals Roquin as a potent suppressor of CD8 T cell "
           "expansion and anti-tumor immunity. Cell Rep 2021;37:110083.",
           "primary", "https://doi.org/10.1016/j.celrep.2021.110083", "summary", "expansion", "CD8"),
    Source("Datlinger 2025, Nature 646:963",
           "Datlinger P, Pankevich EV, Arnold CD, Pranckevicius N, Lin J, Romanovskaia "
           "D, et al. Systematic discovery of CRISPR-boosted CAR T cell "
           "immunotherapies. Nature 2025;646:963-72.",
           "primary", "https://doi.org/10.1038/s41586-025-09507-9", "summary", "infiltration", "CAR-T"),
    Source("Liu 2025, bioRxiv",
           "Liu Q, Chen PA, Urs E, Zhang S, Arce MM, Wang CH, et al. In vivo genome- "
           "wide CRISPR screens in human T cells to enhance T cell therapy for solid "
           "tumors. bioRxiv 2025.09.23.678127. PREPRINT.",
           "primary", "https://doi.org/10.1101/2025.09.23.678127", "summary", "infiltration/effector", "bulk human"),
    Source("Ye 2019, Nat Biotechnol 37:1302",
           "Ye L, Park JJ, Dong MB, Yang Q, Chow RD, Peng L, et al. In vivo CRISPR "
           "screening in CD8 T cells with AAV-Sleeping Beauty hybrid vectors "
           "identifies membrane targets for improving immunotherapy for glioblastoma. "
           "Nat Biotechnol 2019;37(11):1302-13.",
           "primary", "https://doi.org/10.1038/s41587-019-0246-4", "summary", "infiltration", "CD8"),
    Source("Wei 2019, Nature 576:471",
           "Wei J, Long L, Zheng W, Dhungana Y, Lim SA, Guy C, et al. Targeting "
           "REGNASE-1 programs long-lived effector T cells for cancer therapy. Nature "
           "2019;576(7787):471-6.",
           "primary", "https://doi.org/10.1038/s41586-019-1821-z", "summary", "infiltration", "CD8"),
    Source("Milling 2024, J Exp Med 221:e20230699",
           "Milling LE, Markson SC, Tjokrosurjo Q, Derosia NM, Streeter ISL, Hickok "
           "GH, et al. Framework for in vivo T cell screens. J Exp Med "
           "2024;221:e20230699.",
           "primary", "https://doi.org/10.1084/jem.20230699", "summary", "infiltration", "CD8"),
    Source("LaFleur 2025, Nat Immunol 26:1476",
           "LaFleur MW, Milling LE, Prathima P, Li V, Lemmen AM, Streeter ISL, et al. "
           "A STUB1-CHIC2 complex inhibits CD8+ T cells to restrain tumor immunity. "
           "Nat Immunol 2025;26(9):1476-87.",
           "primary", "https://doi.org/10.1038/s41590-025-02231-6", "summary", "infiltration", "CD8"),
    Source("Mercier 2026, bioRxiv",
           "Mercier IL, Monteiro D, Halpin-Veszeleiova K, Wong K, Dodson A, Martinez "
           "GJ, et al. Dual-inactivation of Regnase-1 and SOCS1 rewires exhausted CD8+ "
           "T cell fate to enhance anti-tumor functionality. bioRxiv 2026. PREPRINT.",
           "primary", "https://doi.org/10.64898/2026.01.21.700812", "summary", "infiltration", "CD8"),
    Source("Carnevale 2022, Nature 609:174",
           "Carnevale J, Shifrut E, Kale N, Nyberg WA, Blaeschke F, Chen YY, et al. "
           "RASA2 ablation in T cells boosts antigen sensitivity and long-term "
           "function. Nature 2022;609:174-82.",
           "primary", "https://doi.org/10.1038/s41586-022-05126-w", "summary", "immunosuppression", "CD8"),
    Source("Wang 2021, Cancer Discov 11:1192",
           "Wang D, Prager BC, Gimple RC, Aguilar B, Alizadeh D, Tang H, et al. CRISPR "
           "screening of CAR T cells and cancer stem cells reveals critical "
           "dependencies for cell-based therapies. Cancer Discov 2021;11:1192-211.",
           "primary", "https://doi.org/10.1158/2159-8290.cd-20-1243", "summary", "effector", "CAR-T"),
    Source("Dong 2019, Cell 178:1189",
           "Dong MB, Wang G, Chow RD, Ye L, Zhu L, Dai X, et al. Systematic "
           "immunotherapy target discovery using genome-scale in vivo CRISPR screens "
           "in CD8 T cells. Cell 2019;178:1189-1204.e23.",
           "primary", "https://doi.org/10.1016/j.cell.2019.07.044", "summary", "effector", "CD8"),
    Source("Zhou 2014, Nature 506:52",
           "Zhou P, Shaffer DR, Arias DAA, Nakazaki Y, Pos W, Torres AJ, et al. In "
           "vivo discovery of immunotherapy targets in the tumour microenvironment. "
           "Nature 2014;506(7486):52-7. shRNA, pre-CRISPR.",
           "primary", "https://doi.org/10.1038/nature12988", "summary", "infiltration", "CD8"),
    Source("Giordano 2014, PNAS 111:11115",
           "Giordano M, Roncagalli R, Bourdely P, Chasson L, Buferne M, Yamasaki S, et "
           "al. TNFAIP3 (A20) imposes a brake on antitumor activity of CD8 T cells. "
           "PNAS 2014;111:11115-20.",
           "primary", "https://doi.org/10.1073/pnas.1406259111", "summary", "validation", "CD8"),
    Source("Yoshikawa 2022, Blood 139:2156",
           "Yoshikawa T, Wu Z, Inoue S, Kasuya H, Matsushita H, Takahashi Y, et al. "
           "Genetic ablation of PRDM1 in antitumor T cells enhances therapeutic "
           "efficacy of adoptive immunotherapy. Blood 2022;139:2156-72.",
           "primary", "https://doi.org/10.1182/blood.2021012714", "summary", "validation", "CD8"),
    Source("Loeser 2007, J Exp Med 204:879",
           "Loeser S, Loser K, Bijker MS, Rangachari M, van der Burg SH, Wada T, et "
           "al. Spontaneous tumor rejection by cbl-b-deficient CD8+ T cells. J Exp Med "
           "2007;204:879-91.",
           "primary", "https://doi.org/10.1084/jem.20061699", "summary", "validation", "CD8"),
    Source("Tabbekh 2011, J Immunol 187:102",
           "Tabbekh M, Franciszkiewicz K, Haouas H, Lecluse Y, Benihoud K, Raman C, et "
           "al. Rescue of TILs from activation-induced cell death enhances the "
           "antitumor CTL response in CD5-deficient mice. J Immunol 2011;187:102-9.",
           "primary", "https://doi.org/10.4049/jimmunol.1100438", "summary", "validation", "CD8"),
    Source("Agarwal 2023, Immunity 56:2388",
           "Agarwal S, Aznar MA, Rech AJ, Good CR, Kuramitsu S, Da T, et al. Deletion "
           "of the inhibitory co-receptor CTLA-4 enhances and invigorates chimeric "
           "antigen receptor T cells. Immunity 2023;56:2388-407.e9.",
           "primary", "https://doi.org/10.1016/j.immuni.2023.09.001", "summary", "validation", "CAR-T"),
    Source("Riese 2013, Cancer Res 73:3566",
           "Riese MJ, Wang LCS, Moon EK, Joshi RP, Ranganathan A, June CH, et al. "
           "Enhanced effector responses in activated CD8+ T cells deficient in "
           "diacylglycerol kinases. Cancer Res 2013;73:3566-77.",
           "primary", "https://doi.org/10.1158/0008-5472.CAN-12-3874", "summary", "validation", "CD8"),
    Source("Si 2020, Cancer Cell 38:551",
           "Si J, Shi X, Sun S, Zou B, Li Y, An D, et al. HPK1 mediates T cell "
           "dysfunction and is a druggable target for T cell-based immunotherapies. "
           "Cancer Cell 2020;38:551-66.e11.",
           "primary", "https://doi.org/10.1016/j.ccell.2020.08.001", "summary", "validation", "CD8"),
    Source("Ko 2021, EMBO J 40:e104532",
           "Ko CJ, Zhang L, Jie Z, Zhu L, Zhou X, Xie X, et al. The E3 ubiquitin "
           "ligase Peli1 regulates the metabolic actions of mTORC1 to suppress "
           "antitumor T cell responses. EMBO J 2021;40:e104532.",
           "primary", "https://doi.org/10.15252/embj.2020104532", "summary", "validation", "CD8"),
    Source("Lacher 2024, Nature 629:417",
           "Lacher SB, Dorr J, de Almeida GP, Honninger J, Bayerl F, Hirschberger A, "
           "et al. PGE2 limits effector expansion of tumour-infiltrating stem-like "
           "CD8+ T cells. Nature 2024;629:417-25.",
           "primary", "https://doi.org/10.1038/s41586-024-07254-x", "summary", "validation", "CD8"),
    Source("Wiede 2022, Cancer Discov 12:752",
           "Wiede F, Lu KH, Du X, Zeissig MN, Xu R, Goh PK, et al. PTP1B is an "
           "intracellular checkpoint that limits T cell and CAR T cell antitumor "
           "immunity. Cancer Discov 2022;12:752-73.",
           "primary", "https://doi.org/10.1158/2159-8290.CD-21-0694", "summary", "validation", "CD8"),
    Source("Tang 2020, JCI Insight 5:e133977",
           "Tang N, Cheng C, Zhang X, Qiao M, Li N, Mu W, et al. TGF-b inhibition via "
           "CRISPR promotes the long-term efficacy of CAR T cells against solid "
           "tumors. JCI Insight 2020;5:e133977.",
           "primary", "https://doi.org/10.1172/jci.insight.133977", "summary", "validation", "CAR-T"),
    Source("Sun 2025, J Immunother Cancer 13:e010735",
           "Sun F, Ma F, Wang T, Zhou Y, Xu D, Mo H, et al. STS2 (UBASH3A) deficiency "
           "revives CD8+ T cells from exhaustion and augments checkpoint blockade "
           "efficacy. J Immunother Cancer 2025;13:e010735.",
           "primary", "https://doi.org/10.1136/jitc-2024-010735", "summary", "validation", "CD8"),
    Source("Mai 2023, PNAS 120:e2218632120",
           "Mai D, Johnson O, Reff J, Fan T-J, Scholler J, Sheppard NC, et al. "
           "Combined disruption of Regnase-1 and Roquin-1 enhances antitumor activity "
           "of engineered human T cells. PNAS 2023;120:e2218632120.",
           "primary", "https://doi.org/10.1073/pnas.2218632120", "summary", "validation", "CAR-T"),
    Source("Du 2025, Sci Transl Med 17:eadk0627",
           "Du X, Goh PK, Ma C, Coughlan E, Greatorex S, Porter LH, et al. Targeting "
           "PTPN2 enhances human CAR T cell efficacy and the development of long-term "
           "memory in mouse xenograft models. Sci Transl Med 2025;17:eadk0627.",
           "primary", "https://doi.org/10.1126/scitranslmed.adk0627", "summary", "validation", "CAR-T"),
    Source("Johnston 2014, Cancer Cell 26:923",
           "Johnston RJ, Comps-Agrar L, Hackney J, Yu X, Huseni M, Yang Y, et al. The "
           "immunoreceptor TIGIT regulates antitumor and antiviral CD8+ T cell "
           "effector function. Cancer Cell 2014;26(6):923-37. ANTIBODY BLOCKADE, not "
           "knockout.",
           "primary", "https://doi.org/10.1016/j.ccell.2014.10.018", "summary", "validation", "CD8"),
    Source("Wong 2026, Front Immunol 17:1839064",
           "Wong K, Calnan C, Benson MJ. CRISPR-screen informed engineered T cell "
           "therapies. Front Immunol 2026;17:1839064. Source of Table 1 (23 screens) "
           "and Figure 1. Authors are KSQ Therapeutics employees.",
           "review", "https://doi.org/10.3389/fimmu.2026.1839064", "read", "meta", "both"),
]

SOURCE_BY_KEY = {s.key: s for s in SOURCES}


# =======================================================================================
# CD8
# =======================================================================================
CD8 = [
    Finding("subsets",
            "FOUR Tex subsets by Ly108(SLAMF6)/CD69, in a one-way trajectory. Texprog1 "
            "(Ly108+CD69+) quiescent, TCF1-high, lymphoid, TCF7/IL7R/CXCR5/CD28. Texprog2 "
            "(Ly108+CD69-) cycling, partly blood-accessible, MKI67. Texint (Ly108-CD69-) "
            "TCF1-negative, T-bet-high, effector-like: CX3CR1, KLRG1, GZMB, PRF1. Texterm "
            "(Ly108-CD69+) PDCD1/LAG3/TIGIT/CD244/ENTPD1/CD38/NR4A2 high, TOX and EOMES "
            "high, TBX21 low, RUNX3+. prog1<->prog2, prog2->int->term; Ly108- never "
            "reverts. PD-L1 blockade expands Texprog2 ~17x and Texint ~10x, prog1 and term "
            "only ~2x.",
            "Beltra 2020, Immunity 52:825", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8360766/",
            "read", ("SLAMF6", "CD69", "TCF7", "IL7R", "CXCR5", "CD28", "MKI67", "TBX21",
                     "CX3CR1", "KLRG1", "GZMB", "PRF1", "PDCD1", "LAG3", "TIGIT", "CD244",
                     "ENTPD1", "CD38", "NR4A2", "TOX", "EOMES", "RUNX3")),
    Finding("transcription",
            "The control point is a TCF1-Tbet-TOX axis. TCF1 is required for the "
            "progenitors; T-bet drives Texprog2->Texint and stabilises it; TOX ANTAGONISES "
            "T-bet, is predicted to bind the TBX21 locus, and is anti-correlated with it. "
            "Tox+/- heterozygosity raises T-bet and shifts cells to Texint. TOX is lowest in "
            "Texint and highest in Texterm. NR4A2, IRF1 and NFATC1 motifs are enriched in "
            "Texterm chromatin.",
            "Beltra 2020, Immunity 52:825", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8360766/",
            "read", ("TCF7", "TBX21", "TOX", "EOMES", "NR4A2", "IRF1", "NFATC1")),
    Finding("subsets",
            "A SEPARATE and older three-subset framework on CD101/TIM-3, not interchangeable "
            "with Beltra's. Stem-like (PD-1+CD101-TIM3-, CXCR5+, SLAMF6+; TCF7, BCL6, EOMES "
            "highest) -> transitory (CD101-TIM3+, CX3CR1+KLRG1+; TBX21 highest, ZEB2, KLF2, "
            "S1PR1, GZMB, PRF1, MKI67) -> exhausted (CD101+TIM3+, CD160, CD244, LAG3, "
            "CD200R, TIGIT; RUNX3, STAT3, IRF1, HIC1, NR4A2; TCF7/KLF2/TBX21 down). "
            "Irreversible. PD-1 blockade expands the stem-like and accelerates its "
            "conversion to transitory.",
            "Hudson 2019, Immunity 51:1043", "https://pmc.ncbi.nlm.nih.gov/articles/PMC6920571/",
            "read", ("CD101", "HAVCR2", "CXCR5", "SLAMF6", "TCF7", "BCL6", "EOMES", "CX3CR1",
                     "KLRG1", "TBX21", "ZEB2", "KLF2", "S1PR1", "GZMB", "PRF1", "CD160",
                     "CD244", "LAG3", "TIGIT", "RUNX3", "STAT3", "IRF1", "HIC1", "NR4A2")),
    Finding("transcription",
            "NFAT acting without its AP-1 partner induces TOX, TOX2 and the NR4A family in "
            "exhausted TILs; they cooperate to impose exhaustion. TOX/TOX2 double-KO CAR T "
            "cells outperform WT and either single KO.",
            "Seo 2019, PNAS 116:12410", "https://www.pnas.org/doi/10.1073/pnas.1905675116",
            "read", ("TOX", "TOX2", "NR4A1", "NR4A2", "NR4A3", "NFATC1")),
    Finding("transcription",
            "TOX is necessary and sufficient for exhausted T cell development; TOX-deficient "
            "cells still form effector and memory cells but not exhausted ones. CAR T cells "
            "lacking all three NR4A members control tumours far better than WT.",
            "Khan 2019, Nature 571:211; Chen 2019, Nature 567:530",
            "https://doi.org/10.1038/s41586-019-0985-x", "summary",
            ("TOX", "NR4A1", "NR4A2", "NR4A3")),
    Finding("transcription",
            "BATF, IRF4 and BLIMP-1 reinforce the dysfunctional state and push toward "
            "terminal exhaustion.",
            "Front Immunol 2026;17:1841281",
            "https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2026.1841281/full",
            "summary", ("BATF", "IRF4", "PRDM1")),
    Finding("epigenetics",
            "TOX acts as a pioneer-like epigenetic regulator, recruiting the HBO1 (KAT7) "
            "acetylation complex; reported to be boosted by EOMES.",
            "Front Immunol 2026;17:1913598",
            "https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2026.1913598/full",
            "summary", ("TOX", "KAT7", "EOMES")),
    Finding("epigenetics",
            "DNMT3A de novo methylation silences effector and stemness loci (TCF7, IFNG, "
            "MYC); deleting it preserves a progenitor-like state and delays terminal "
            "exhaustion.",
            "Ghoneim 2017, Cell 170:142", "https://pmc.ncbi.nlm.nih.gov/articles/PMC10352049/",
            "summary", ("DNMT3A", "TCF7", "IFNG", "MYC")),
    Finding("epigenetics",
            "Chromatin remodellers limit persistence: BAF (ARID1A, SMARCD2, SMARCC1) and "
            "INO80 (ACTR5) come out of genome-wide exhaustion screens; ARID1A loss limits "
            "acquisition of exhaustion-associated chromatin accessibility.",
            "Belk 2022, Cancer Cell 40:768", "https://doi.org/10.1016/j.ccell.2022.06.001",
            "summary", ("ARID1A", "SMARCD2", "SMARCC1", "ACTR5", "SMARCB1")),
    Finding("metabolism",
            "Continuous stimulation under hypoxia drives mitochondrial stress that rapidly "
            "produces exhaustion; dysfunction is enforced by MCT11-mediated lactate "
            "metabolism.",
            "Scharping 2021, Nat Immunol 22:205; Peralta 2024, Nat Immunol 25:2297",
            "https://doi.org/10.1038/s41590-024-01999-3", "summary", ("SLC16A11",)),
]

# =======================================================================================
# CD4
# =======================================================================================
CD4 = [
    Finding("scope",
            "Whether CD4 has a program parallel to CD8 exhaustion is posed as an OPEN "
            "QUESTION by the field's main review, which notes TOX is expressed well beyond "
            "exhaustion so does not by itself define the state.",
            "Baessler & Vignali 2024, Annu Rev Immunol 42:179",
            "https://www.annualreviews.org/doi/pdf/10.1146/annurev-immunol-090222-110914",
            "summary", ("TOX",)),
    Finding("transcription",
            "FOUNDATIONAL. Chronically stimulated virus-specific CD4 cells are dysfunctional "
            "early and persistently: less IFNG, TNF and IL2, poor co-production, gaining "
            "IL21 and in a subset IL10. Their profile is DISTINCT from effector, memory and "
            "exhausted CD8. They lose the Th1 signature but do NOT clearly convert to Th2, "
            "Th17, Tfh or iTreg. Type I IFN-responsive genes stay high and STAT1 signalling "
            "is desensitised. The population is heterogeneous by PRDM1, BCL6 and EOMES.",
            "Crawford 2014, Immunity 40:289", "https://pmc.ncbi.nlm.nih.gov/articles/PMC3990591/",
            "read", ("IFNG", "TNF", "IL2", "IL21", "IL10", "STAT1", "PRDM1", "BCL6", "EOMES")),
    Finding("transcription",
            "CD4-biased TFs: IKZF2 (HELIOS) is the most strongly biased TF relative to memory "
            "CD4, with PRDM1, EOMES, KLF4 and BCL6. SHARED with exhausted CD8: BATF, TBX21, "
            "PRDM1, EOMES. TCF7 is downregulated in exhausted CD8 but NOT in CD4. SOCS1 and "
            "SOCS3 are upregulated in chronically stimulated CD4.",
            "Crawford 2014, Immunity 40:289", "https://pmc.ncbi.nlm.nih.gov/articles/PMC3990591/",
            "read", ("IKZF2", "PRDM1", "EOMES", "KLF4", "BCL6", "BATF", "TBX21", "TCF7",
                     "SOCS1", "SOCS3")),
    Finding("markers",
            "The inhibitory-receptor repertoire SPLITS BY LINEAGE. CD4-biased INHIBITORY "
            "receptors: CTLA4, CD200, BTLA, plus sustained PDCD1 -- high in CD4 'even when "
            "PD-1 expression by exhausted CD8 T cells in the same mice declined'. "
            "CD8-biased: CD244 (2B4), HAVCR2 (TIM-3), LILRB4; LAG3 'mutual, though slightly "
            "CD8+ biased'. TNFRSF4 (OX40) and ICOS are also CD4-biased but the paper classes "
            "them as COSTIMULATORY (Fig 5B-D), NOT inhibitory -- an earlier version of this "
            "entry listed them among the inhibitory receptors, which was wrong. "
            "Re-verified against the PMC author manuscript 2026-11-19: the CD8 bias for "
            "Havcr2 and Lilrb4 and the CD4 bias for Cd200 are TRANSCRIPT-only (Fig 4A-B), "
            "while CTLA-4, 2B4, LAG-3 and BTLA are confirmed at protein too (Fig 4C-G). "
            "Transcript is the level scRNA measures, so this applies directly. Mouse LCMV; "
            "Balanca 2021 reaches a compatible conclusion in human tumours. This is the "
            "clearest single reason not to score CD4 cells on a CD8 marker panel.",
            "Crawford 2014, Immunity 40:289", "https://pmc.ncbi.nlm.nih.gov/articles/PMC3990591/",
            "read", ("CTLA4", "CD200", "BTLA", "PDCD1", "TNFRSF4", "ICOS", "CD244",
                     "HAVCR2", "LILRB4", "LAG3")),
    Finding("markers",
            "In human HNSCC, cervical and ovarian tumours, terminal CD4 exhaustion is marked "
            "by PD-1hi CD39+ (ENTPD1), NOT by TIM-3 -- it was instated regardless of TIM-3. "
            "TOX is highest in PD-1hiCD39+ CD4 Tconv. In CD8, CD39 and TIM-3 are always "
            "co-expressed; in CD4, CD39 occurs alone or with TIM-3. Quadruple-positive "
            "(PD-1/TIGIT/CTLA-4/TIM-3) cells are 3.28% of CD4 TILs vs 20.69% of CD8. CD4 "
            "TILs lack CD103 and CD49a, express CD69 and CXCR6 with S1PR1 down, and do not "
            "express NT5E (CD73). PD-1 blockade restored their helper activity.",
            "Balanca 2021, JCI Insight 6:e142513", "https://insight.jci.org/articles/view/142513",
            "read", ("ENTPD1", "PDCD1", "TOX", "HAVCR2", "CTLA4", "TIGIT", "LAG3", "CXCL13",
                     "SOX4", "CXCR6", "S1PR1", "CD69", "NT5E", "TCF7")),
    Finding("transcription",
            "CONTRADICTS importing TOX from CD8: TOX is argued to be required for CD4 Th1 "
            "differentiation and IFN-G production, and for IFN-G-producing TFH1 cells, in a "
            "T-bet-INDEPENDENT manner -- i.e. effector-promoting in CD4 while "
            "exhaustion-driving in CD8. The mechanistic evidence is a SINGLE study (Naizir "
            "2026); the human support is correlative, TOX enriched in CXCL13+ CD4 cells and "
            "higher in anti-PD-1 responders, with no causal test.",
            "Front Immunol 2026;17:1957165 (reviewing Naizir 2026)",
            "https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2026.1957165/full",
            "read", ("TOX", "TBX21", "IFNG", "CXCL13")),
    Finding("epigenetics",
            "In chronically activated human CD4 cells, the histone acetyltransferase p300 "
            "(EP300) is the main network driver; inhibiting it with A-485 lowers PD-1 and "
            "TIM-3. Implicates KAT2B, class I HDACs, PRC2 (EZH2, SUZ12) and non-canonical "
            "NF-kB (RELB). Newly highlighted TFs: MAF, ZEB2, NFIL3, XBP1, alongside TOX, "
            "EOMES, PRDM1, BATF, NFATC1, NR4A1/3, IRF4, ID2. Newer surface receptors: CD276, "
            "FLT1, SIGLEC10, SLAMF7, CD244.",
            "Multiomic profiling of chronically activated CD4 T cells, 2024",
            "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11703073/", "read",
            ("EP300", "KAT2B", "EZH2", "SUZ12", "RELB", "MAF", "ZEB2", "NFIL3", "XBP1",
             "TOX", "EOMES", "PRDM1", "BATF", "NFATC1", "NR4A1", "NR4A3", "IRF4", "ID2",
             "CD276", "FLT1", "SIGLEC10", "SLAMF7", "CD244")),
    Finding("metabolism",
            "CD4 exhaustion metabolic remodelling is described as DISTINCT from CD8: reduced "
            "glycolysis and OXPHOS, increased peroxisomal fatty-acid oxidation and carnitine "
            "shuttling, increased C20 prostanoid biosynthesis and selenoamino-acid "
            "metabolism, reduced phosphatidylinositol-phosphate and hyaluronan metabolism "
            "(a possible explanation for IL-2 hyporesponsiveness). Day-12 CD4 cells "
            "nonetheless resemble the TERMINAL CD8 Tex signature.",
            "Multiomic profiling of chronically activated CD4 T cells, 2024",
            "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11703073/", "read", ()),
    Finding("subsets",
            "A CD4 analogue of Tpex: stem-like precursors of exhausted Th cells are upheld "
            "by a TOX-MYB-EOMES transcriptional hierarchy and propagate Th responses in "
            "chronic infection.",
            "Immunity 2026, S1074-7613(26)00231-1",
            "https://www.cell.com/immunity/fulltext/S1074-7613(26)00231-1", "summary",
            ("TOX", "MYB", "EOMES")),
    Finding("subsets",
            "Tumour CD4 exhaustion described as stem-like progenitor plus terminally "
            "differentiated TFH-like states; exhausted CD8 recruit Tfh via CXCL13 and "
            "TFH-like cytotoxic CD4 increase after PD-1 blockade. NOTE this Th1->TFH-like "
            "framing is in tension with Crawford 2014, which found no clear Tfh conversion; "
            "the field appears to have moved, and the discrepancy is unresolved here.",
            "Cell Reports 2024, S2211-1247(24)00125-6",
            "https://www.cell.com/cell-reports/fulltext/S2211-1247(24)00125-6", "summary",
            ("CXCL13",)),
    Finding("scope",
            "Review: most exhaustion findings are limited to CD8 and it is unknown whether "
            "they carry over; proposes the tumour CD4 shift from Th1 toward Tfh-like comes "
            "either from preferential recruitment of Tfh-like precursors or from induction "
            "of a Tfh program in chronically stimulated Th1 cells.",
            "CD4+ T cell dysfunction in cancer, 2025, J Exp Med 222:e20241417",
            "https://rupress.org/jem/article/222/9/e20241417/278181/", "summary", ()),
    Finding("markers",
            "In oropharyngeal SCC, CD4 exhaustion-linked receptor patterns differ greatly "
            "from CD8, implying distinct mechanisms.",
            "2024, PMC11167179", "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11167179/",
            "summary", ()),
    Finding("markers",
            "Mouse: cancer cells accelerate exhaustion of persistently activated CD4 cells, "
            "and PD-1 may NOT be the principal mediator of CD4 exhaustion.",
            "2025, OncoImmunology 14:2521392",
            "https://www.tandfonline.com/doi/full/10.1080/2162402X.2025.2521392",
            "summary", ("PDCD1",)),
]


# =======================================================================================
# CANDIDATE TABLE -- one row per gene, derived from the findings above so it cannot drift.
# Columns: gene, lineage, topics, n_findings, verified, sources
#   lineage   CD4 | CD8 | both
#   topics    every topic the gene appears under, "|"-joined
#   verified  read     at least one READ source implicates it
#             summary  only unverified sources
# =======================================================================================
COLUMNS = ("gene", "lineage", "topics", "n_findings", "verified", "sources")


def _build():
    acc = {}
    for lineage, src in (("CD4", CD4), ("CD8", CD8)):
        for f in src:
            for g in f.genes:
                e = acc.setdefault(g, {"lin": set(), "top": set(), "n": 0,
                                       "read": False, "src": []})
                e["lin"].add(lineage); e["top"].add(f.topic); e["n"] += 1
                e["read"] |= (f.verified == "read")
                tag = f.source.split(",")[0]
                if tag not in e["src"]:
                    e["src"].append(tag)
    rows = []
    for g, e in acc.items():
        lin = "both" if len(e["lin"]) == 2 else next(iter(e["lin"]))
        rows.append([g, lin, "|".join(sorted(e["top"])), e["n"],
                     "read" if e["read"] else "summary", "; ".join(e["src"])])
    # most-supported first, then CD4 before CD8 before both, then alphabetical
    return sorted(rows, key=lambda r: (-r[3], {"CD4": 0, "CD8": 1, "both": 2}[r[1]], r[0]))


CANDIDATES = _build()


def candidates(lineage=None, topic=None, verified_only=False):
    """Filtered view of CANDIDATES. lineage 'CD4' also returns 'both' rows."""
    out = []
    for r in CANDIDATES:
        if lineage and r[1] not in (lineage, "both"):
            continue
        if topic and topic not in r[2].split("|"):
            continue
        if verified_only and r[4] != "read":
            continue
        out.append(r)
    return out


def genes(lineage, topic=None, verified_only=False):
    src = {"CD4": CD4, "CD8": CD8}[lineage]
    return sorted({g for f in src if topic in (None, f.topic)
                   and (not verified_only or f.verified == "read") for g in f.genes})


if __name__ == "__main__":
    import collections
    for lab, src in (("CD8", CD8), ("CD4", CD4)):
        nr = sum(1 for f in src if f.verified == "read")
        print(f"\n{'='*78}\n{lab}: {len(src)} findings ({nr} read, {len(src)-nr} unverified), "
              f"{len(genes(lab))} genes\n{'='*78}")
        for t, n in collections.Counter(f.topic for f in src).most_common():
            print(f"  {t:15} {n:2}  {', '.join(genes(lab, t)) or '(conceptual)'}")
    print(f"\n{'='*100}\nCANDIDATE TABLE -- {len(CANDIDATES)} genes\n{'='*100}")
    print(f"  {'gene':10}{'lineage':9}{'n':>3}  {'ver':8}{'topics':30}sources")
    print("  " + "-" * 98)
    for g, lin, top, n, ver, src in CANDIDATES:
        print(f"  {g:10}{lin:9}{n:3}  {ver:8}{top[:29]:30}{src[:40]}")
    used = {f.source for f in CD4 + CD8}
    assert used <= set(SOURCE_BY_KEY), f"findings cite unlisted sources: {used - set(SOURCE_BY_KEY)}"
    # SOURCES is a BIBLIOGRAPHY and may list studies no finding cites yet; the reverse
    # is an error.
    print(f"\n{'='*100}\nSOURCES -- {len(SOURCES)} entries, all cross-checked against the findings"
          f"\n{'='*100}")
    for lab, kind in (("PRIMARY", "primary"), ("REVIEW", "review")):
        rows = [x for x in SOURCES if x.kind == kind]
        print(f"\n  {lab} ({len(rows)}):")
        for x in rows:
            n = sum(1 for f in CD4 + CD8 if f.source == x.key)
            print(f"    [{x.verified:7}] {n} finding(s)  {x.citation[:88]}")
    nr = sum(1 for x in SOURCES if x.verified == 'read')
    print(f"\n  read: {nr}/{len(SOURCES)}   primary: "
          f"{sum(1 for x in SOURCES if x.kind=='primary')}/{len(SOURCES)}")
    print(f"\n  CD4 (incl. both): {len(candidates('CD4'))}   "
          f"CD8 (incl. both): {len(candidates('CD8'))}   "
          f"both: {sum(1 for r in CANDIDATES if r[1]=='both')}   "
          f"read-backed: {sum(1 for r in CANDIDATES if r[4]=='read')}")
