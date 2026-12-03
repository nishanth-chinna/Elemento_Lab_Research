"""AUCell scores for exhaustion signatures over the raw assigned_guide files.

WHY AUCELL AND NOT THE BINARY COUNT. The k>=4 detection filter reduced each perturbation's
~145 cells to ~10 threshold-crossing events, and the resulting per-perturbation ranking did
not reproduce between donors (Spearman +0.02 across 6 donor pairs, and raising the per-file
cell minimum from 50 to 300 did not help: 0.020 -> 0.023, with only 103 perturbations
reaching 500 cells at all). AUCell gives every cell a continuous score, so a perturbation is
summarised from all ~145 cells rather than ~10 events. It is also rank-based within each
cell, which removes the two other problems measured here: panel genes detected in only
3-15% of cells, and a k-vs-depth correlation of +0.364.

THE ALGORITHM. Per cell, genes are ranked by expression, descending. For a signature of n
genes, the recovery curve R(t) counts signature genes with rank <= t. The score is

    AUC = sum_{t=1..maxRank} R(t) / (maxRank * n)
        = sum over signature genes with rank <= maxRank of (maxRank - rank + 1)
          / (maxRank * n)

which lies in [0, 1]; 0 means no signature gene reaches maxRank. maxRank defaults to 5% of
detected genes, as in the R implementation. Ties -- and counts data is mostly ties at 1 --
are broken at the midpoint of the tied block rather than randomly, so the score is
deterministic and reproducible across runs.

Cells with fewer nonzero genes than maxRank are scored against their own nnz, since genes
at zero cannot enter the top ranks.

SIGNATURES. --sigs takes name=GENE1,GENE2,... repeated. Defaults cover the three asked for:
  core4  PDCD1,TIGIT,CTLA4,HAVCR2            the four with workable detection at Stim48hr
  core6  + ENTPD1,TOX                        TOX is 5.5% detected, ENTPD1 22%
  full8  + LAG3,CXCL13                       CXCL13 is never perturbed, readout only

    python aucell_exhaustion.py --file D1_Stim48hr --limit 50000      # time it first
    python aucell_exhaustion.py --all --out results/aucell_exh.csv
"""
import argparse, glob, os, sys, time
import numpy as np
import pandas as pd
import h5py

RAW = "/athena/cayuga_0014/scratch/nic4030/data/marson2025_data"
DEFAULT_SIGS = {
    "core4": ["PDCD1", "TIGIT", "CTLA4", "HAVCR2"],
    "core6": ["PDCD1", "TIGIT", "CTLA4", "HAVCR2", "ENTPD1", "TOX"],
    "full8": ["PDCD1", "TIGIT", "CTLA4", "HAVCR2", "ENTPD1", "TOX", "LAG3", "CXCL13"],
    # ACTIVATION CONTROL, DERIVED FROM THIS DATA rather than recalled from the literature.
    # The previous version (IL2RA, CD69, MYC, TNFRSF4, IL2, LTA, CD38) was hand-picked by
    # this project as canonical markers and never checked against the screen. It does not
    # hold up: only 3 of its 7 members are robustly induced at BOTH timepoints. MYC is
    # +0.80 at 48hr, CD38 +1.44, CD69 +1.94, and IL2 falls from baseMean 578 at 8hr to 44
    # at 48hr -- these are immediate-early genes that have already decayed, so the panel
    # was measuring "recently stimulated" rather than "activated".
    #
    # activation_v2 is selected by criteria instead: induced >=2 log2 over Rest at BOTH
    # timepoints, stimulated baseMean >=50 at both (so it is scorable), Rest baseMean >=5
    # (so the ratio has a stable denominator -- ranking on fold-change alone promoted
    # FLT1 and HRH2 off Rest baselines of 1.3 and 2.4), and present in NO other panel, so
    # the control is independent of everything it is compared against. 62 genes qualify;
    # the top 15 by WORST-CASE induction across the two timepoints are taken, which is
    # what excludes the early-response genes the old panel was full of.
    # Median worst-case induction: old panel +2.72, activation_v2 +3.87.
    #
    # NOTE it CANNOT be used to validate an activation threshold -- it is by construction
    # drawn from the top of the same induction distribution, so that would be circular.
    # Its jobs are (1) a positive control that the scoring machinery detects a set that
    # demonstrably responds, and (2) a reference axis for reading whether a perturbation
    # that lowers exhaustion also flattened activation.
    "activation_v2": ["IL13", "G0S2", "DUSP6", "CSF2", "BCL2A1", "TNFRSF9", "NAMPT",
                      "ZBTB32", "POU2AF1", "PHLDA1", "MYOF", "VDR", "IL3", "SLC7A5",
                      "SPRY1"],
    # kept so earlier results stay reproducible; prefer activation_v2
    "activation": ["IL2RA", "CD69", "MYC", "TNFRSF4", "IL2", "LTA", "CD38"],

    # ACTIVATION-FILTERED EXHAUSTION PANELS, one per condition.
    # Start from the union of the curated exhaustion panels (45 genes, 39 measurable in
    # the screen) and remove every gene whose control baseMean rises past the 90th
    # PERCENTILE of the genome-wide Stim/Rest response for that condition (+1.54 at both).
    # Rationale: in an acute stim screen the checkpoint genes ARE activation genes --
    # PDCD1 is induced +4.25 log2 and CTLA4 +4.10, against IL2RA +4.54 -- so a panel
    # containing them scores stimulation, not exhaustion. See
    # analysis/plot_activation_induction.py and figure F6.
    #
    # The two lists differ by exactly two genes, both kept at 8hr and dropped at 48hr:
    #   ENTPD1  +0.50 at 8hr but +4.13 at 48hr -- the largest between-condition swing of
    #           any candidate gene, so it is clean early and compromised late
    #   RGS1    +1.49 at 8hr, +2.20 at 48hr -- a borderline crosser
    # 19 genes are shared, so one panel could serve both at the cost of those two.
    #
    # LEAVE-ONE-OUT still matters: ID2 is an active perturbation (n_DE 74 at 8hr, 499 at
    # 48hr) and is a member of both panels, so without LOO an ID2 knockdown would score as
    # exhaustion reduction by lowering its own transcript.
    #
    # Both are scored on every file. The condition-matched one is the readout; the
    # mismatched one is a cross-check on how much the two-gene difference matters.
    "exh_noact_8hr": ["ALOX5AP", "BTLA", "COTL1", "CREG1", "CXCR6", "ENTPD1", "FKBP5",
                      "HAVCR2", "ID2", "IL6ST", "ITM2A", "NAP1L4", "NR3C1", "PTPN13",
                      "RGS1", "RGS2", "SMCO4", "TMEM243", "TNFSF8", "TOX", "YWHAQ"],
    "exh_noact_48hr": ["ALOX5AP", "BTLA", "COTL1", "CREG1", "CXCR6", "FKBP5", "HAVCR2",
                       "ID2", "IL6ST", "ITM2A", "NAP1L4", "NR3C1", "PTPN13", "RGS2",
                       "SMCO4", "TMEM243", "TNFSF8", "TOX", "YWHAQ"],
    # Specificity panels, same gene lists the earlier z-score analysis used
    # (evaluate_runs.py SIGS), so the two are directly comparable. A perturbation that
    # lowers core6 by shutting transcription down globally lowers these too; one that is
    # genuinely exhaustion-specific does not.
    "cyto":    ["PRF1", "GNLY", "NKG7", "GZMB", "GZMA", "GZMH", "CST7", "CTSW", "IFNG"],
    "mem_eff": ["IL7R", "CXCR3", "TBX21", "IFNG", "TNF", "CCL3", "CCL4", "GZMK", "CD40LG"],
    # NB treg shares CTLA4 and TIGIT with core6, so a treg/core6 correlation is partly
    # built in; cyto and mem_eff are disjoint from core6 and are the clean controls.
    "treg":    ["FOXP3", "IL2RA", "CTLA4", "IKZF2", "TNFRSF18", "TIGIT"],
    # Requested panel: full8 with LAYN in place of ENTPD1.
    # Detection in this data (300k cells, D1_Stim48hr / D2_Stim8hr): LAG3 86/65%,
    # HAVCR2 77/69%, CTLA4 72/64%, PDCD1 19/28%, TIGIT 11/11%, LAYN 3.1/6.3%,
    # TOX 2.0/4.1%, CXCL13 0.04/0.10%.
    # CXCL13 is effectively absent. AUCell divides by nSig, so a gene that never enters
    # the top ranks still shrinks every cell's score by 1/8 -- it is a constant dilution,
    # not a neutral passenger. exh7 is the same panel without it, scored in the same pass
    # so the cost of keeping CXCL13 can be read directly.
    # exh8e is the panel actually wanted: CXCL13 swapped out for ENTPD1 (CD39), which is
    # detected in 24%/10% of cells against CXCL13's 0.04%/0.10%, and which is a functional
    # effector of suppression (ATP -> AMP -> adenosine) rather than a passive surface
    # correlate. CAVEAT for CD4: CD39 is also a Treg marker, and so are CTLA4, TIGIT and
    # LAYN -- four of these eight. Check exh8e against the treg panel before trusting it
    # as an exhaustion readout.
    "exh8e": ["LAG3", "PDCD1", "CTLA4", "HAVCR2", "TIGIT", "TOX", "LAYN", "ENTPD1"],
    # The three genes that track the exhaustion panel MORE than they track the treg or
    # cyto panels, with LAG3/HAVCR2/CTLA4 removed: LAG3 is undifferentiated, HAVCR2 reads
    # as cytotoxicity (r_cyto 0.325 vs r_panel 0.162) and CTLA4 clusters with IL2RA/FOXP3.
    # Low detection is NOT the reason these three were chosen -- exhausted cells are a
    # minority, so a gene detected in few cells may simply be marking that minority.
    "clean3": ["PDCD1", "ENTPD1", "TIGIT"],   # KEPT ONLY AS THE NEGATIVE CONTROL.
    # clean3 is UNUSABLE and the new panels below are designed around why. Its NTC mean is
    # 0.0020, and AUCell is bounded below by 0, so the largest possible reduction is 0.0020
    # while increases reach +0.07 -- a 34x asymmetry. The median perturbation scores -39%
    # and every top hit is exactly -100%, meaning no cell of that perturbation ranked any
    # of the three genes in its top 5%. At ~145 cells and 11-24% detection that happens by
    # sampling, so the ranking lists unlucky perturbations, not biology.
    #
    # The signature mass comes almost entirely from CTLA4/HAVCR2/LAG3 (core4 NTC ~0.020,
    # core6 0.0129, remove those three and it collapses to 0.0020). So a usable CD4 panel
    # needs at least one well-detected anchor, while avoiding BOTH CD8-biased anchors
    # (HAVCR2 and LAG3; Crawford 2014 verified) dominating it. Detection in this data,
    # D1_Stim48hr/D2_Stim8hr: LAG3 86/65, HAVCR2 77/69, CTLA4 72/64, CD200 30/39,
    # ENTPD1 24/10, CXCR6 22/26, PDCD1 19/28, BTLA 16/19, TIGIT 11/11, LAYN 3/6, TOX 2/4.
    #
    # CTLA4 is the only CD4-BIASED gene that is also well detected, so it anchors the
    # CD4 panels -- accepting that it tracks the Treg block (r_treg 0.293 vs r_panel 0.173)
    # and clusters with IL2RA/FOXP3, which is a real cost to weigh against the floor.
    "cd4_lit6":  ["CTLA4", "PDCD1", "CD200", "BTLA", "ENTPD1", "TIGIT"],
    # the Crawford CD4-biased inhibitory receptors plus Balanca's CD39; TNFRSF4 and ICOS
    # are excluded because Crawford classes them as COSTIMULATORY and TNFRSF4 is already
    # in the activation panel.
    "cd4_wide9": ["CTLA4", "PDCD1", "CD200", "BTLA", "ENTPD1", "TIGIT", "CXCR6", "LAYN",
                  "TOX"],
    # detection-balanced: every member between 10% and 40%, so no gene dominates the score
    # the way LAG3/HAVCR2/CTLA4 do, and no member is sparse enough to drag it to the floor.
    # This is the panel that tests whether a composite can work WITHOUT a 70%+ anchor.
    "mid6":      ["PDCD1", "ENTPD1", "CXCR6", "CD200", "BTLA", "TIGIT"],
    # the published CD4 terminal-exhaustion definition: PD-1 hi CD39+ (Balanca 2021,
    # which found TIM-3 explicitly NOT required in CD4), plus TOX.
    "balanca3":  ["PDCD1", "ENTPD1", "TOX"],
    # canonical checkpoints only, as the deliberately CD8-style comparator
    "checkpoint5": ["PDCD1", "CTLA4", "TIGIT", "HAVCR2", "LAG3"],
    # DROP-ONE SERIES. core6 with each member removed in turn, to measure what every gene
    # actually contributes instead of arguing about it. The immediate question is HAVCR2
    # -- Balanca 2021 found human CD4 terminal exhaustion is PD-1hi CD39+ and explicitly
    # NOT TIM-3, and in this data HAVCR2 rises under every TCR-signalosome knockout while
    # the other checkpoints fall -- but HAVCR2 is also 77% detected, so removing it costs
    # detection mass, and the floor is what has already killed clean3/clean5/balanca3.
    # Reading these: compare each panel's NTC mean (floor headroom), its floor-hit rate,
    # and whether SAGA / Mediator / UFMylation survive. A gene worth keeping either adds
    # headroom or sharpens a group; one worth dropping does neither.
    "c6_noHAVCR2": ["PDCD1", "TIGIT", "CTLA4", "ENTPD1", "TOX"],
    "c6_noCTLA4":  ["PDCD1", "TIGIT", "HAVCR2", "ENTPD1", "TOX"],
    "c6_noPDCD1":  ["TIGIT", "CTLA4", "HAVCR2", "ENTPD1", "TOX"],
    "c6_noTIGIT":  ["PDCD1", "CTLA4", "HAVCR2", "ENTPD1", "TOX"],
    "c6_noENTPD1": ["PDCD1", "TIGIT", "CTLA4", "HAVCR2", "TOX"],
    "c6_noTOX":    ["PDCD1", "TIGIT", "CTLA4", "HAVCR2", "ENTPD1"],

    # luad20 / luad40 / luad20_det were DELETED on 2026-11-20. They were derived in that
    # session from derive_luad_exhaustion_markers.py plus a depth correction, and were
    # superseded twice before ever being scored: first by the Treg finding (their ranking
    # put TIGIT 2nd and CTLA4 8th, and both are MORE Treg than exhausted in the LUAD data
    # -- requiring specificity against Tregs sends them to 4,438th and 4,246th of 4,542),
    # then by the published cd4_exh_pub39 below. No results depended on them; they are
    # recorded here only so the same derivation is not attempted again without the Treg
    # control. See [[cd4-state-markers-luad]].

    # PUBLISHED CD4 EXHAUSTION SIGNATURE -- the one to prefer.
    # Source: "Acquisition of discrete immune suppressive barriers contributes to the
    # initiation and progression of preinvasive to invasive human lung cancer",
    # PMC11722343, supplementary table T4, CD4 exhaustion score. Derived from the same
    # LUAD cohort this project transfers into, so it needs no bespoke justification.
    #
    # Checked independently against the state classification in luad_state_markers.py
    # (Exh/Pre-exh vs Treg vs naive, depth-corrected):
    #   29 of 39 genes classify EXH-SPECIFIC, 9 shared, 1 neither (TNFSF8, which does not
    #   separate Exh from naive here: exh_vs_naive -0.010).
    #   ZERO Treg-specific genes -- it correctly omits LAYN and TNFRSF9, both of which I
    #   had wrongly included in earlier panels (LAYN: 6.0% of Exh vs 20.6% of Tregs).
    #   17 of 39 fall in the top 40 of my independent Treg-excluded ranking, out of 4,542
    #   candidates -- two unrelated derivations converging on the same genes.
    #
    # It also fixes the failure mode that dominated every small panel: CTLA4 drove core6
    # single-handedly (dropping it moved the ranking by rho 0.51 and revealed Mediator at
    # p 5.7 where core6 showed 0.46). Here CTLA4 is 1 of 39 and cannot dominate, so the
    # Treg-shared members are diluted rather than steering the score.
    #
    # IN MARSON THIS IS EFFECTIVELY A 34-GENE PANEL. Five members are absent from the
    # screen's gene list entirely -- BHLHE40-AS1, LIMS1, LINC00892, LRMP, MYO7A -- and
    # CXCL13 (0.04%) and PTPN13 (0.71%) are too sparse to contribute. CXCL13 is the
    # signature's best gene in LUAD (94% of Exh cells, the largest level shift of any
    # gene) and contributes nothing in the screen; that is a property of the screen, not
    # a flaw in the signature. Median Marson detection across the panel is 64%, far above
    # anything hand-built here, so there is no floor risk.
    "cd4_exh_pub39": ["CXCL13", "PDCD1", "ALOX5AP", "FKBP5", "RBPJ", "NR3C1", "ID2",
                      "ITM2A", "CCL4", "LRMP", "RNF19A", "MTHFD2", "IFNG", "YWHAQ",
                      "BHLHE40-AS1", "SMCO4", "RGS2", "RGS1", "IL6ST", "TOX", "BTLA",
                      "CD200", "ZBED2", "TNFSF8", "CTLA4", "LINC00892", "SNX9", "COTL1",
                      "ITPR1", "DUSP4", "MYO7A", "NAP1L4", "IL21", "LIMS1", "CREG1",
                      "SRGN", "DTHD1", "PTPN13", "TMEM243"],
    # the same three plus the two low-detection, non-confounded markers
    "clean5": ["PDCD1", "ENTPD1", "TIGIT", "LAYN", "TOX"],
    # kept for comparison: the originally requested panel, and it minus the dead gene
    "exh8": ["LAG3", "PDCD1", "CTLA4", "HAVCR2", "TIGIT", "TOX", "LAYN", "CXCL13"],
    "exh7": ["LAG3", "PDCD1", "CTLA4", "HAVCR2", "TIGIT", "TOX", "LAYN"],
}


def cat(h5, key):
    g = h5[f"obs/{key}"]
    if isinstance(g, h5py.Group):
        cats = np.array([x.decode() if isinstance(x, bytes) else str(x)
                         for x in g["categories"][:]])
        return cats[g["codes"][:]]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g[:]])


def block_ranks(data, indptr, max_rank_frac, vmax=255, nnz_step=16_000_000):
    """Per-cell rank machinery for one row block, computed ONCE for all signatures.

    For integer counts the rank of a gene with value v is (count of genes with value > v)
    plus the midpoint of its tied block, so a per-cell cumulative histogram of values
    yields every rank without a per-cell sort. Values above `vmax` are clipped together:
    they are top-ranked either way, so the clip cannot move a signature gene across the
    maxRank boundary.

    This used to live inside the per-signature function, which meant rebuilding the whole
    histogram once per signature -- four times the work and four times the large temporary
    allocations, which dominated the runtime (I/O for a 20k-cell block is ~17s, the
    redundant kernel passes were ~190s). The flattened (cell, value) key for the histogram
    has to be int64, so it is built in slices of `nnz_step` to keep that temporary at a
    few hundred MB instead of ~800MB.
    """
    ncell = len(indptr) - 1
    nnz = np.diff(indptr).astype(np.int64)
    if ncell == 0 or len(data) == 0:
        return None
    cell_of = np.repeat(np.arange(ncell, dtype=np.int32), nnz)
    v = np.minimum(np.rint(data), vmax).astype(np.uint8)
    H = np.zeros((ncell, vmax + 1), dtype=np.int32)
    flat = H.reshape(-1)
    for s in range(0, len(v), nnz_step):
        e = min(s + nnz_step, len(v))
        key = cell_of[s:e].astype(np.int64)
        key *= (vmax + 1)
        key += v[s:e]
        flat += np.bincount(key, minlength=ncell * (vmax + 1)).astype(np.int32)
    # genes with value <= x, then strictly greater than x; contiguous, no reversed cumsum
    n_gt = nnz[:, None] - np.cumsum(H, axis=1, dtype=np.int64)
    max_rank = np.maximum(1, np.rint(max_rank_frac * nnz)).astype(np.int64)
    return dict(ncell=ncell, nnz=nnz, cell_of=cell_of, v=v,
                H=H, n_gt=n_gt, max_rank=max_rank)


def sig_auc(prep, indices, sig_cols, nvar):
    """AUCell score per cell for one signature, from the shared rank machinery.

    The signature mask is taken with a lookup table in ONE pass over `indices`; testing
    `indices == col` per gene instead costs a full scan per signature member, which on a
    20k-cell block is ~92M comparisons times the signature size.
    """
    ncell = prep["ncell"]
    nsig = len(sig_cols)
    out = np.zeros(ncell, dtype=np.float32)
    if nsig == 0:
        return out
    lut = np.zeros(nvar, dtype=bool)
    lut[np.asarray(sig_cols, dtype=np.int64)] = True
    m = lut[indices]                                   # single pass
    if not m.any():
        return out
    c = prep["cell_of"][m].astype(np.int64)
    val = prep["v"][m].astype(np.int64)
    rank = prep["n_gt"][c, val] + (prep["H"][c, val] + 1) / 2.0   # midpoint of tied block
    mr = prep["max_rank"][c]
    within = rank <= mr
    if within.any():
        acc = np.bincount(c[within], weights=(mr[within] - rank[within] + 1.0),
                          minlength=ncell)
        out[:] = (acc / (prep["max_rank"] * nsig)).astype(np.float32)
    return out


def score_file(path, sigs, max_rank_frac, chunk, limit=None, loo=True):
    """Score every cell on every signature, with LEAVE-ONE-OUT by default.

    loo=True: a cell whose perturbed gene is itself a member of the signature is scored
    with that gene REMOVED from the signature (and the denominator reduced accordingly).

    Without this the panel scores its own knockdown and the ranking is circular. It is not
    hypothetical here: LAG3 knockout ranked 6th on the 48hr exh8e list at -67.4% of the
    signature, on a panel that contains LAG3. core6 happens to be immune because its own
    member genes are transcriptionally inert as perturbations and never clear the activity
    gate, but any panel carrying LAG3, CTLA4 or HAVCR2 is exposed.

    Cost is small: the per-cell rank machinery (block_ranks) is shared, so a leave-one-out
    variant is one extra sig_auc pass over the same block per affected gene.
    """
    with h5py.File(path, "r") as f:
        gn = np.array([x.decode() if isinstance(x, bytes) else str(x)
                       for x in f["var/gene_name"][:]])
        cols = {}
        for name, genes in sigs.items():
            c = [int(np.where(gn == g)[0][0]) for g in genes if (gn == g).sum() == 1]
            missing = [g for g in genes if (gn == g).sum() != 1]
            cols[name] = (c, missing)
        n = int(f["X"].attrs["shape"][0])
        if limit:
            n = min(n, limit)
        pert_all = cat(f, "perturbed_gene_name")[:n]
        # which signature members are themselves perturbed somewhere in this file
        name_of_col = {int(np.where(gn == g)[0][0]): g
                       for g in {x for v in sigs.values() for x in v}
                       if (gn == g).sum() == 1}
        loo_targets = {name: [c for c in cs if name_of_col.get(c) in set(pert_all)]
                       for name, (cs, _) in cols.items()} if loo else {}
        n_loo = {k: 0 for k in sigs}

        indptr, ind, dat = f["X/indptr"], f["X/indices"], f["X/data"]
        res = {k: np.zeros(n, np.float32) for k in sigs}
        nnz_all = np.zeros(n, np.int32)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            ip = indptr[s:e + 1]
            blk_i = ind[ip[0]:ip[-1]]
            blk_d = dat[ip[0]:ip[-1]]
            off = (ip - ip[0]).astype(np.int64)
            nnz_all[s:e] = np.diff(off)
            prep = block_ranks(blk_d, off, max_rank_frac)
            if prep is None:
                continue
            pblk = pert_all[s:e]
            for name, (c, _) in cols.items():
                if not c:
                    continue
                res[name][s:e] = sig_auc(prep, blk_i, c, len(gn))
                for col in loo_targets.get(name, []):
                    g = name_of_col[col]
                    m = (pblk == g)
                    if not m.any():
                        continue
                    reduced = [x for x in c if x != col]
                    if not reduced:          # nothing left to score against
                        res[name][s:e][m] = np.nan
                        continue
                    alt = sig_auc(prep, blk_i, reduced, len(gn))
                    res[name][s:e] = np.where(m, alt, res[name][s:e])
                    n_loo[name] += int(m.sum())
            del prep
        obs = dict(pert=pert_all,
                   gtype=cat(f, "guide_type")[:n])
        if "n_genes_by_counts" in f["obs"]:
            obs["n_genes"] = f["obs/n_genes_by_counts"][:n]
        if "low_quality" in f["obs"]:
            obs["low_quality"] = f["obs/low_quality"][:n]
    if loo and any(n_loo.values()):
        hits = ", ".join(f"{k}:{v:,}" for k, v in n_loo.items() if v)
        print(f"      leave-one-out applied to cells -> {hits}", flush=True)
    return res, obs, nnz_all, {k: v[1] for k, v in cols.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=RAW)
    ap.add_argument("--file", default=None, help="one basename, e.g. D1_Stim48hr")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--sigs", action="append", default=None,
                    help="name=G1,G2,... ; repeatable. Default: core4, core6, full8, activation")
    ap.add_argument("--only", default=None,
                    help="comma-separated names from DEFAULT_SIGS to score, instead of "
                         "all of them. Each signature costs a full pass over the block's "
                         "gene indices -- the per-cell rank machinery is shared but the "
                         "masking is not -- so scoring 26 panels takes ~1h45 per file "
                         "against ~10 min for a handful. Use this when only one panel is "
                         "new; the others are already on disk from an earlier run and "
                         "join on (pert, donor, condition).")
    ap.add_argument("--max-rank-frac", type=float, default=0.05)
    ap.add_argument("--chunk", type=int, default=20_000)
    ap.add_argument("--limit", type=int, default=None, help="first N cells only, for timing")
    ap.add_argument("--no-loo", action="store_true",
                    help="disable leave-one-out (scores a panel on its own knockdown)")
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--out", default=None, help="per-perturbation summary CSV")
    ap.add_argument("--cells-out", default=None, help="optional per-cell scores (large)")
    a = ap.parse_args()

    sigs = dict(DEFAULT_SIGS)
    if a.only:
        want = [x.strip() for x in a.only.split(",") if x.strip()]
        missing = [w for w in want if w not in sigs]
        if missing:
            sys.exit(f"--only: unknown signature(s) {missing}; "
                     f"available: {sorted(sigs)}")
        sigs = {k: sigs[k] for k in want}
    if a.sigs:
        sigs = {}
        for s in a.sigs:
            k, v = s.split("=", 1)
            sigs[k] = [g.strip() for g in v.split(",") if g.strip()]

    if a.all:
        files = sorted(glob.glob(os.path.join(a.raw_dir, "D*_*.assigned_guide.h5ad")))
    elif a.file:
        files = [os.path.join(a.raw_dir, f"{a.file}.assigned_guide.h5ad")]
    else:
        sys.exit("give --file or --all")

    rows, cells = [], []
    for p in files:
        t0 = time.time()
        res, obs, nnz, missing = score_file(p, sigs, a.max_rank_frac, a.chunk, a.limit,
                                            loo=not a.no_loo)
        base = os.path.basename(p).replace(".assigned_guide.h5ad", "")
        donor, cond = base.split("_", 1)
        n = len(nnz)
        keep = ~obs.get("low_quality", np.zeros(n, bool))
        df = pd.DataFrame({k: v for k, v in res.items()})
        df["pert"] = obs["pert"]; df["gtype"] = obs["gtype"]
        df["n_genes"] = obs.get("n_genes", nnz); df["keep"] = keep
        df = df[df.keep]
        ntc = df[df.gtype == "non-targeting"]
        msg = "  ".join(f"{k} NTC mean {ntc[k].mean():.4f}" for k in sigs if k in df)
        print(f"  {base:16} {n:>9,} cells  {msg}  ({time.time()-t0:.0f}s)", flush=True)
        for k, v in missing.items():
            if v:
                print(f"      {k}: genes not in var -> {v}", flush=True)
        g = df.groupby("pert").agg(n_cells=("n_genes", "size"),
                                   med_n_genes=("n_genes", "median"),
                                   **{f"{k}_mean": (k, "mean") for k in sigs if k in df},
                                   **{f"{k}_med": (k, "median") for k in sigs if k in df})
        g = g[g.n_cells >= a.min_cells].reset_index()
        g["donor"], g["condition"] = donor, cond
        for k in sigs:
            if k in df:
                g[f"ntc_{k}_mean"] = ntc[k].mean()
        g["ntc_n"] = len(ntc)
        rows.append(g)
        if a.cells_out:
            d2 = df.copy(); d2["donor"], d2["condition"] = donor, cond
            cells.append(d2)
        if a.out:
            pd.concat(rows).to_csv(a.out, index=False)

    if a.out:
        print(f"\nper-perturbation -> {a.out}  ({sum(len(r) for r in rows):,} rows)")
    if a.cells_out and cells:
        pd.concat(cells).to_csv(a.cells_out, index=False)
        print(f"per-cell -> {a.cells_out}")


if __name__ == "__main__":
    main()
