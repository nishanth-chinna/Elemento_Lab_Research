# Next steps — CD4 (marson2025) + CD8 (GSE119450)

Updated 2026-09-18. Supersedes the 2026-09-09 and 2026-08-26 versions.

## Where things stand

- **CD4: 36 runs complete and fully analysed** (30 fine-tuned + 6 pretrained).
- **CD8: 36 runs complete** (30 fine-tuned + 6 pretrained; the predict grid finished after
  the two import bugs in "Fixed" below). Candidate rankings analysed; see C for what is
  still owed on the full grid.
- **OT: working configuration found** (see D); acceptance criterion still being replaced.

### The headline result, and the measurement behind it

Individual runs range from +0.345 to -0.299 on candidate ranking, but that spread is almost
entirely run-specific noise:

    between-run agreement on predicted rankings   +0.073  (LUAD, 630 pairs)
                                                  +0.053  (in-screen)
    => ~90% of any single run's ranking is run-specific
    => single-run reliability 0.07 caps correlation with ANY target at ~sqrt(0.07) = 0.26

    ensemble of all 36 runs vs EXPECTED_DIRECTION  +0.089   p = 0.50
    ensemble reliability (Spearman-Brown)           0.74

Averaging removes the noise (sd 0.157 -> 0) and the shared component across ALL 36
configurations is ~0. The best run's +0.345 is close to the expected maximum of 36 draws
around +0.089 with sd 0.157 (0.089 + 2*0.157 = 0.40).

**Framing DECIDED 2026-09-15 -- do not lead with the ensemble.** The 36 runs are not
replicates: they vary lr, condition and architecture, so averaging them pools good and bad
configurations. What survives is one configuration, not the average:
scGPT @ 5e-6 is positive in **6/6 conditions across both screens** (CD4 rest / stim8hr /
stim48hr, CD8 full / stim / nostim), on BOTH the all-cells and exhausted readouts. 6/6 is
the same sign test in either case: p=0.031 two-sided, 0.016 one-sided -- quote one and say
which. No other lr x architecture cell comes close. Lead with that config, chosen on
cross-condition consistency rather than on the largest rho (primary readout in B).
Keep the reliability numbers above as CONTEXT, not the headline: they are why a single
run's rho should be read as inflated (~1.7-3x under selection), and why the claim is
"this configuration replicates", not "this run scored 0.345".

### What has been ruled out as the bottleneck

- **Cell-type domain gap.** Reliability is the same in-screen (+0.053) as LUAD-transferred
  (+0.073). Removing the cell-population change entirely does not improve reproducibility.
  NOTE: this is a valid test because reliability needs no true signal (no floor effect).
  An earlier argument based on comparing mean rho between domains was INVALID -- both
  arms sit at zero, so there was nothing to degrade.
- **Label granularity.** Simulation: continuous labels vs the current 5 tiers gives
  31.0% vs 31.6% power. Ties are not the limit.
- **Statistical power.** A true effect of 0.089 needs n ~ 480 to detect. Expanding the
  candidate list to 150 genes would not reach it.
- **Run variance.** Averaged away; nothing appears underneath.

### What remains

Predicting perturbations the model never saw. 52-54 of 58 CD4 candidates sit in the
`candidate` split -- never perturbed in the screen. CD8 is a weaker version of the same
task (20 perturbations, 15 in training, 5 in test).

## Priorities set 2026-10-02 (user's list), with what is already measured

1. **Stratify the weight groups -- too many genes at +/-2.0.** True: 46 of 58 sit at +/-2.0,
   only 12 carry an intermediate weight. One caution on the motivation: finer labels will
   NOT buy power -- the simulation gave 31.0% (continuous) vs 31.6% (5 tiers). What
   restratification buys is a DIFFERENT HYPOTHESIS. Today direction is perfectly confounded
   with class (every UNF is `required`; every FAV is brake/checkpoint/chromatin/exhaustion_tf),
   so the rho only tests "does the model separate TCR-signalling genes from brakes". Splitting
   the +/-2.0 blocks is what makes within-class ranking testable at all. Frame it that way,
   not as a power fix. See G for the external-gene annotations, which should be frozen in the
   same pass.
2. **Eliminate outliers that skew the z-scores.** Two measured classes, both already
   quantified, and they need different fixes:
   - *Unexpressed-gene KOs* (section I): 24% of the CD4 pool is expressed in <1% of LUAD
     cells; those get mean net z -0.308 vs +0.091 and mean |z| 0.820 vs 0.562
     (p=0.0008/0.0002). In the OT ranking, 47% of the bottom 30 are unexpressed vs 17% of
     the top 30. Fix = the `--min-expr-frac` filter already specified in I.
   - *Self-panel perturbations*: 14 of the 41 readout genes are themselves perturbations.
     Their own-gene delta reaches -1.52 (DUSP4) against a typical per-gene delta of 0.051,
     and leave-one-out then shifts their panel mean by up to +0.102 -- against a total
     ranking range of 0.147. They are scored on k-1 genes while everyone else gets k, so
     their scores are not comparable. Fix = flag/report separately, not a filter.
3. **Other scoring algorithms (Cohen's d, AUC).** Both are outlier-robust, which is exactly
   item 2's problem, and AUC (P(perturbed cell scores above a control cell)) needs no
   distributional assumption at all. BLOCKED ON THE SAME THING: both need per-CELL panel
   scores, which the predict script discards. That is the "save the intermediates" item in I
   and it unblocks items 2 and 3 together -- do it first. Use Cohen's d = mean/sd, NOT a
   t-statistic: at n=300 every effect is "significant".
4. **Optimal transport.** Working config found and a proof of concept is done; see D for
   status, and for the finding that the OT-transported ranking has a biologically sensible
   TOP (four checkpoints in the top 14, TNFAIP3 at 9, TOX at 32) but an artefactual BOTTOM
   (47% unexpressed genes). Against labels it underperforms the existing direct-prediction
   pipeline (+0.244 vs +0.345), so OT is not currently a ranking improvement -- the
   remaining open question is the CD8 stim<->nostim validation.

## Checklist

### A. Scoring method

- [ ] **Add the control-SD z-score as a SECOND scoring variant. Do not change or remove the
      existing cross-perturbation z-score.** Wait until the CD8 queue drains.

          new:  z_g = (pred_mean_g - ctrl_mean_g) / ctrl_sd_g

      vs the current `z = (pred - mean_across_perturbations) / std_across_perturbations`.
      Why: the current z has no absolute zero (zero = cohort mean, not "no effect"), its
      reference population is whatever `all_to_score` happened to contain, and that
      population differs per condition (the 250 external genes share 0 genes across all
      three conditions). Standardising by control-cell biological variability gives an
      interpretable zero, normalises per-gene scale, and is independent of what else
      was scored.
      Cost: CORRECTED 2026-09-15 -- **a re-run IS needed**. The earlier note here claimed
      the per-gene CSVs already carry `ctrl_mean` and `pred_mean` per perturbation. They do
      not. The only per-gene file in a run is
      `marson2025_ctrl/signature_pert_results/Marson_ctrl_{REEP5,EMC7}_baseline_gene_scores.csv`,
      which is the control baseline only (41 rows, one per signature gene, no perturbation
      axis). Everything under `CD4_LUAD/signature_pert_results/` is already collapsed to
      panel means. `ctrl_sd_g` is still cheap (one pass over LUAD control cells, no model),
      but `pred_mean_g` per perturbation is not on disk.
      => Do this together with the "save the intermediates" item in I, so the NEXT predict
      run emits what is needed and every later scoring question becomes re-analysis.
- [ ] Compare the two scorings head to head across all 36 runs. If the ranking barely
      changes, scoring is not the bottleneck and the question is closed.
- [ ] Also add a variance floor to the existing z-score (`std_pred + 1e-9` has none, so a
      panel gene with near-zero cross-perturbation variance gets its noise amplified).
      Low priority: only the ~41 panel genes are ever averaged and they are well expressed,
      so the exposure is small.

Reviewed 2026-09-15, rest of the scoring audit. Decisions:

- **Panel overlap: ACCEPTED, not a bug to fix.** `exhaust` and `treg` share CTLA4 + TIGIT
  (2 of the 6 treg genes), `cyto` n `mem_eff` = IFNG, `mem_eff` n `naive_cm` = IL7R. This
  is most of why treg z tracks exhaust z at r = +0.91. The treg axis is not being used, so
  the overlap is left alone -- but it means treg CANNOT serve as a specificity control
  without reworking the panels first (see B).
- [ ] **Control-referenced z is the agreed change, deferred.** Implement with the rest of
      the predict-script edits in I, not as a standalone pass.
- [ ] Optional, only if the scoring comparison in A turns out to matter:
      - freeze ONE reference gene set for the cohort z so scores are comparable across
        runs and conditions (today the 250 external genes differ per condition, and ~24%
        of the CD4 cohort is unexpressed genes that pull the mean and SD);
      - standardise each panel score before subtracting -- `mem_eff` averages 9 genes and
        `exhaust` 15, so the two halves of the net enter on different scales
        (1/sqrt(9)=0.33 vs 1/sqrt(15)=0.26 even under independence);
      - keep a per-perturbation dispersion measure. The 300-cell pool is identical across
        perturbations, so per-cell paired deltas are available and currently discarded.
        Use Cohen's d, NOT a t-statistic: at n=300 every effect is "significant".
      - consider centring on the unexpressed-gene KOs as an empirical null instead of the
        cohort mean; that is a calibrated zero and it would fix the CD4 offset directly.

### B. Cell-type group -- DECIDED 2026-09-15

Primary readout: **CD4 = `all` cells, CD8 = `exhausted`**, both with scGPT @ 5e-6
(`stim8hr_5e-6` rho +0.345 p=0.008; `full_5e-6` rho +0.386 p=0.003).

Justifications to state in the writeup, both independent of any rho:
- CD8 -> `exhausted` because the `all` and `cytotoxic` z-scores carry an unresolved negative
  offset (88-89% of candidates negative, median -0.34 to -0.66, vs ~0.00 for exhausted).
  This choice COSTS rho (all cells is +0.421), which is the point: it is not a maximum.
- CD4 -> `all` because the five groups agree on gene order at 0.886-0.891, so no
  sub-population is distinct, and pooling avoids extra clustering noise.

- [ ] Report the alternate group for each screen in one line (CD4 exhausted +0.269 p=0.042;
      CD8 all +0.421, flagged for the offset). Both positive, so disclosure costs nothing.
- [ ] State the within-class result per screen, do not average them: CD4 all-cells
      within-favourable rho +0.212; CD8 exhausted non-required rho +0.343. On CD4
      `exhausted`/`pre_exhausted` the within-class signal falls to +0.08/+0.10.
- [ ] Do NOT use `treg` as a specificity control. treg z correlates with exhaust z at
      **r = +0.91** in the CD4 LUAD scores, largely because the two panels share CTLA4 and
      TIGIT (see A). Decision 2026-09-15: the treg axis is not used, and the panels are
      left overlapping. If a specificity control is ever needed, build it from disjoint
      panels rather than reinterpreting this one. (Axis collinearity depends on the cell
      group: r(mem_eff, exhaust) is +0.07 in `all` -- the primary CD4 readout, where the
      two axes are near-independent -- but -0.54 exhausted and -0.66 pre_exhausted. An
      earlier note here generalised the pre_exhausted value; see I.)

### C. CD8 -- grid complete

- [x] Per-run candidate Spearman on CD8: done for all 36 runs (ranking tables in
      `figures/rankings/`, primary readout `full_5e-6` exhausted +0.386 p=0.003).
- [~] **Between-run agreement** on CD8 predicted rankings: +0.144 (CD4 +0.073), so CD8 is
      about twice as reproducible. COMPUTED ON 23 OF 36 RUNS, while the grid was still
      filling in, and not saved to a file. Re-run on the full grid before quoting it.
- [~] **Ensemble consensus** vs CD8 EXPECTED_DIRECTION: -0.267 (p=0.045) -- same caveat,
      23 of 36 runs, not saved. Worth re-running: a significantly NEGATIVE ensemble is odd
      next to 3/3 positive scGPT @ 5e-6 runs and needs explaining before anyone sees it.
- [ ] **Resolve the measured-shift artefact first.** All 18 CD8 candidates with real
      knocked-out cells show a NEGATIVE cyto-minus-exhaust shift (-0.04 to -0.19),
      including CBLB, RASA2 and SOCS1 which are established enhancers of T-cell function.
      A uniform offset like that is a control-versus-perturbed comparison problem, not
      biology. The 17% sign agreement (p=0.008) is an artefact of it and must not be
      reported. The rank correlation is the interpretable number: rho -0.09 to -0.13,
      p > 0.6, but n=18 needs |rho| > 0.47 for significance, so the labels are neither
      validated nor refuted. Check whether non-targeting controls differ systematically
      from perturbed cells; if the same artefact sits in the CD4 measured comparison it
      would explain that null too.

### D. Optimal transport -- CORRECTED UNDERSTANDING

`scripts/ot_scripts/ot_ctrl_to_luad.py`, run via `scripts/shell_scripts/submit_ot.sh`
(pertpy_env -- POT is only installed there; scu-cpu, no GPU).

**Status 2026-09-17 -- working configuration found, validation criterion still open.**

Working config: `--solver sinkhorn --reg 0.005 --n-source 2000 --n-target 2000
--n-batches 24 --scale target --pca-fit target` (~2h15, 16 GB RSS).

What fixed it, in order:
1. Unbalanced OT destroyed ~99.9999% of the mass on real data at every setting tried
   (reg_m has no useful effect; the old `mass_kept` metric also multiplied by batch size
   and hid how bad it was). Switched to balanced sinkhorn: mass = 1.0.
2. reg=0.01 diverges (mass 3.5e10); a guard now raises unless total mass is in (1e-3, 1.05).
3. n=6000 batches take ~42 min each and overran a 12h wall; n=2000 is ~4.5 min.
4. **Per-dataset standardisation was erasing the domain gap.** auc_before sat at ~0.49 in
   every run -- the clouds were inseparable BEFORE transport, so the map had nothing to
   follow. `--scale target` (target's mean/sd applied to both) gives auc_before 0.9996 ->
   0.524 after, energy 47.2 -> 2.70, and the first run where composition L1 improves
   (1.178 -> 0.400). `--pca-fit target` alone does NOT do this -- it only changes the PCA
   basis; the per-dataset centring happens before it.
5. h5ad write crashed on pandas-3 Arrow strings. `allow_write_nullable_strings=True` is the
   WRONG fix: it writes an encoding the older anndata in scgpt_conda cannot read. Fixed by
   casting obs/var to object; round-trip verified pertpy_env -> scgpt_conda.

Outputs usable downstream: `results/ot_stim8hr_perturbed/transported_perturbed_stim8hr.h5ad`
(128,371 perturbed cells, 240 perturbations) -- but that run used `--scale per_dataset`.
Re-run with `--scale target --transport-perturbed` before scoring.

Pooled `--condition all` did NOT collapse the conditions (pairwise AUC ~1.00 -> 0.87-0.94).

- [x] **reg sweep in the target-scaled space (2026-09-18), stim8hr, all mass = 1.0:**

          reg    perplexity    energy after   auc after   comp L1 after   shared-state L1
          0.02   981 (49%)     2.70           0.524       0.400           0.250
          0.01   421 (21%)     1.74           0.516       0.338           0.222
          0.005   96 (4.8%)    0.97           0.513       0.265           0.181

      Monotone on every metric: the smoothing WAS the cause of the residual. Rare states
      recover as reg drops (Tregs 0.040 -> 0.058 -> 0.077, Exh 0.005 -> 0.011, GZMB+ 0.002 ->
      0.008) -- over-smoothing was starving small states, the shrinkage-to-dense-regions
      mechanism. Balanced log-domain Sinkhorn stays stable down to 0.005 (unbalanced
      diverged at 0.01). Not yet saturated: 0.0025 may still help, at more runtime.
      Sinkhorn warned "did not converge" in all three runs, but Python prints a warning once
      per call site, so this says AT LEAST one batch hit numItermax -- not how many.
      CAVEAT: energy distance and kNN composition are computed in each run's own PCA space,
      so per_dataset vs target numbers are NOT directly comparable; within the target runs
      they are.

**The acceptance criterion is wrong, and needs replacing -- parked, not forgotten.**
Composition L1 against the FULL LUAD composition assumes the screen should reproduce
tumour cell-state proportions. It should not: exhausted / pre-exhausted states need weeks
of chronic stimulation that an 8h/48h in vitro screen cannot produce, and Tregs are
tumour-enriched (12.8% of LUAD CD4). A map scored on matching them is rewarded for
relabelling cells as states they are not -- and balanced OT is structurally pushed to do
exactly that. Consequences for earlier conclusions:
  - "rest maps worst" (L1 0.382, 0 exhausted, 45% naive) may be CORRECT behaviour.
  - "stim8hr maps best AND ranks best" -- do not report until the criterion is fixed.
  - the Treg shortfall (0.040 vs 0.128) may be partly real biology, not only smoothing.
The screen has no fine labels (every cell is `cell_type == CD4_Tcell`), so this cannot be
checked against annotations. Candidate replacements, in the order to try:
- [ ] **NEXT: identity preservation.** Score each screen control cell on the existing
      naive/CM, Treg and exhaustion signatures BEFORE transport; check its rank is preserved
      where it lands (Spearman of a cell's own score vs its landing neighbourhood's score).
      Directly tests the design principle that cells do not change identity by being mapped,
      and needs no new annotations -- the signatures already exist.
- [ ] Parked: composition over SHARED states only (naive/TCM, mem/eff, PLCG2+, ANXA1+),
      with Treg / pre-exh / exh / type-I-IFN / cell-stress reported separately -- the map
      should mostly NOT fill those.
- [ ] Parked: restrict the LUAD side to shared states, or to naive/TCM, which is what the
      design originally specified ("map the naive LUAD cells to the screen controls").
      Every run so far has used ALL LUAD CD4 cells as the target.
- [ ] Parked: the downstream arbiter -- does scoring OT-transported perturbed cells improve
      the candidate rho? Sidesteps the proportions question entirely.

The design is NOT "preprocess cells then feed scGPT". It fits T on control-to-control,
then extends out-of-sample by k-NN displacement averaging so the same T applies to the
*perturbed* cells. That means scGPT is not in the loop at all, and the reliability
bottleneck above simply does not apply -- you would be transporting real measurements.

- [ ] **Validate the transport assumption on CD8 first.** `gse119450_stim` and
      `gse119450_nostim` contain THE SAME 20 perturbations with measured cells in both:
        1. fit T on nostim controls -> stim controls
        2. transport the measured nostim perturbed cells into stim space
        3. compare against the actually measured stim effects for those 20 genes
      Ground truth on both sides, no model. If transported effects track measured ones,
      applying T to LUAD is justified. (CD4 rest<->stim8hr share only 21 of ~240
      perturbations, so CD8 is the better test bed here despite being weaker elsewhere.)
      CAVEAT: the negative-offset artefact in C would contaminate this too -- fix it first.
- [ ] Then run `--direction luad_to_ctrl` on CD4.
- [ ] If it works, the deliverable changes for the better: rank all 234 screened CD4
      perturbations by transported LUAD-space effect, every one backed by real measured
      cells, instead of 58 curated candidates the model demonstrably cannot predict. The
      candidate list becomes a positive control rather than the evaluation set.

### E. STATE

Scripts exist in `scripts/state_scripts/` (separate env, `arc-state` 0.11.1), never run.
`scoring.py` was verified numerically identical to the shipped pipeline (max |diff| = 0.00).

- [ ] Sequence this AFTER the per-gene readout test (F). STATE is a different architecture,
      so it is the right follow-up if the limit is the perturbation model. If the limit is
      the readout, STATE will not help either and the effort is wasted.
- [ ] `st-x-replogle-full` is the better checkpoint match (full gene space, 6546 genes)
      than `st-hvg-replogle` (2000). ST-Parse is cytokine perturbations, not CRISPR.

### F. Per-gene readout test

- [ ] For held-out perturbations, does predicted per-gene delta correlate with measured
      per-gene delta, restricted to signature genes? Data already on disk.
      - per-gene works, panel contrast fails -> the two-panel readout destroys the signal,
        and a better readout is the contribution
      - both fail -> the perturbation model does not learn signature-level effects for
        unseen genes, which is a cleaner and more publishable claim
      This is the question CD8 cannot answer and the CD4 analysis left open.

### G. Gene-list expansion (low priority -- will not change the conclusion)

- [ ] `EXPECTED_DIRECTION_external_proposed.py` holds 42 high+med, 41 low, 15 AMB drafted
      annotations for the external genes, blind to all scores. REVIEW AND FREEZE BEFORE
      SCORING -- revising a direction after seeing how a gene ranked makes the correlation
      circular.
- [ ] Genes labelled 0 buy nothing: rho dilutes exactly as fast as the significance
      threshold drops. Only non-zero directions add power. 42 new non-zero genes take
      power from 33% to ~55%, but the effect being chased is 0.089, so this is a
      sensitivity analysis, not a fix.

### H. Writing

- [ ] Abstract: lead with scGPT @ 5e-6 replicating across 6/6 conditions (see the framing
      decision under "The headline result"), with CD4 = all cells and CD8 = exhausted as the
      readouts (B). Do NOT lead with the 36-model ensemble, and do not quote the best
      single-run rho without the selection caveat.
- [ ] Decide whether to restrict LUAD scoring to preinvasive cells. The cohort is a
      progression series -- Normal 17,580 / LPA 15,825 / MIA 15,487 / INV 30,962 across
      37 subjects -- and the predict script does NOT filter on `Tumor_Type`, so scoring
      ran on all 79,854 cells.
- [ ] Archive `results/marson2025_results` (pre-consolidation layout).

### I. Prediction-script changes to fold in on the next edit pass

Collect here so the predict scripts get one coherent edit rather than several.

- [x] **Candidate plots dropped 6 of 61 genes.** The per-group plot path filtered
      `split == "candidate"` while the CSVs used `candidates_only()`, so reference
      regulators that are also screen perturbations vanished from every CD4 figure:
      PDCD1, LAG3, HAVCR2, BATF (test) and ICOS, ZAP70 (train). Fixed in
      `perturbation_predict_marson2025.py` (~L2391 and ~L2437). CD8 was already correct.
      Existing figures regenerated by `analysis/replot_candidate_bars.py` (1,080 files);
      no numbers changed, the CSVs always had all 61.
- [x] **Top-N view showing only the highest scores**, not the predict script's
      head-10/tail-10 "top hits". Implemented as `head_only=True` in
      `replot_candidate_bars.py`; port the same option into `plot_net_bar()` in both
      predict scripts and emit `*_top20_bar_*` alongside `*_top_hits_bar_*`.
- [ ] **Exclude / flag perturbations of genes that are rarely or never expressed in the
      target cells.** These KOs cannot do anything, yet they receive the most extreme
      predicted shifts, and they are concentrated in the tail that reads as strongest
      signal. Measured on CD4 LUAD (`stim8hr_5e-6`, pre_exhausted, 544 perturbations):
        - 24% of perturbed genes are expressed in <1% of LUAD CD4 cells.
        - Those genes: mean net z **-0.308** vs +0.091 for expressed (MWU p=0.0008);
          mean |net z| **0.820** vs 0.562 (p=0.0002).
        - 55% of the 20 most extreme predictions are unexpressed genes; 4 of the all-genes
          top 20 are at ~0% expression (CCDC160, ARHGAP24, DGKG, PACRG).
        - Mean |net z| by split: train 0.40 < candidate 0.54 < external 0.77 -- unseen
          genes get LARGER predictions, not more conservative ones.
      CD8 (`full_5e-6`, exhausted, 310 perturbations) does NOT show the bias: 21.6% of the
      pool is unexpressed, but net z +0.018 vs -0.007 (p=0.33) and |net z| 0.212 vs 0.192
      (p=0.32), spearman(frac_pos, |net z|) = -0.07. So the systematic push is CD4-specific
      -- but individual unexpressed hits are still uninterpretable, and 6 of the CD8
      all-genes top 20 are below 1% (APBB2 0.0%, SCG5 0.1%, ASS1 0.1%, DEPDC1 0.4%,
      CCNB2 0.7%, CES4A 0.8%). Filter on validity, not only on the bias statistic.
      Implementation: compute `frac_pos` per gene from the LUAD ctrl adata once, save it
      beside the scores, add a `--min-expr-frac` (default 0.01) that filters the ranking
      tables and all-genes plots, and keep the unfiltered file for the QC comparison.
- [ ] Keep unexpressed-gene KOs as a **negative control set** in the writeup: "predicted
      effect magnitude for perturbations of unexpressed genes exceeds that of validated
      regulators (0.82 vs 0.56, p=0.0002)" is a clean, quantitative limitation, and it
      motivates the per-gene readout test in F.
- [ ] The candidate ranking is NOT affected: only SUV39H1 of the 58 CD4 candidates is
      below 1% expression, and filtering moves rho by <=0.002 in every cell group. Fix the
      external/all-genes view only.
- [ ] **SAVE THE INTERMEDIATES -- highest-value change, unblocks A entirely.** Every
      scoring question (control-referenced z, frozen reference set, panel rescaling,
      per-perturbation dispersion) currently needs a re-run only because the gene-level
      output is thrown away. Two small files per cell group:
        1. `pred_mean` per perturbation x signature gene (41 x ~544 floats, a few hundred
           KB). Unblocks the control-SD z, re-standardising against any reference subset,
           and per-panel rescaling -- all as re-analysis, no GPU.
        2. per-CELL panel scores (300 cells x ~544 perturbations x 5 panels, a few MB).
           The 300-cell pool is identical across perturbations, so this gives paired
           per-cell deltas and a dispersion measure. Report **Cohen's d = mean/sd across
           cells, NOT a t-statistic** (at n=300 the SE is sd/17 and everything is
           "significant"). Lets a perturbation moving 20 cells hard be told apart from one
           moving all 300 slightly -- currently untestable, and a live hypothesis for the
           unexpressed-gene extremes.
- [ ] Panel rescaling, measured 2026-09-15 on `stim8hr_5e-6`, all cells: sd(mem_eff_z)=0.470
      vs sd(exhaust_z)=0.265, so **77% of the variance of the net score comes from the
      mem/eff arm and 23% from exhaustion** -- "mem_eff - exhaust" is mostly a mem/eff
      score. Cause is panel size (9 genes vs 15; the bigger panel averages noise down).
      Standardise each panel score across perturbations before subtracting, or choose a
      weighting deliberately and say so.
      NB the axes are NOT globally collinear -- r(mem_eff, exhaust) is +0.07 in `all`,
      -0.54 exhausted, -0.66 pre_exhausted, +0.76 mem_eff. An earlier note generalised the
      pre_exhausted value; in the primary CD4 readout the two axes are near-independent.

## Fixed this session

- `--exclude` in BOTH copies of `evaluate_runs.py` now defaults to `""`. It defaulted to
  `"scgenept"`, silently analysing 18 of 36 runs.
- `GSE119450_scgenept_perturbation_results` (23G) archived to
  `results/archive_cd8_v1_20260826/`; it matched the CD8 glob and parsed as
  run=scgenept/cond=scgenept/lr=scgenept.
- **CD8 predict, two import bugs that killed all 36 jobs at startup:**
  1. `from utils.data_loading import ...` was at module level; in CD4 it sits INSIDE
     `if using_scGenePT:` because `utils` lives in the scGenePT repo, which only joins
     sys.path when scGenePT is active. Every scGPT run died here.
  2. `from torchtext.torchtext import ...` should be `torchtext._torchtext`. Every
     scGenePT run died here.
  Module-level imports are now identical between the two predict scripts, verified by AST
  comparison, and all three imports resolve in the scGPT env.
  LESSON: the earlier CD8-vs-CD4 audit compared function signatures, top-level assignments,
  hyperparameters, QKV handling, LOO on both paths and output paths -- but compared imports
  only by grep COUNT, not by statement. One underscore and one indent level slipped through
  and cost 30 fine-tune jobs' worth of wall clock before surfacing.

## Constraints to respect

- Cross-condition comparison of `pearson_delta_de` is invalid: near-disjoint screened gene
  sets (21 of ~240 shared between rest and stim8hr; 8 across all three) and ~91% of that
  metric's variance is between perturbations.
- The same applies to z-scores: the 250 external genes that anchor the reference
  distribution share ZERO genes across all three conditions.
- `pearson_delta` (full gene space) is unusable -- nearly every delta is zero, so it sits
  near zero structurally. Use the DE-restricted variants.
- `pearson_de` does not predict ranking quality (CD4: rho -0.09). On CD8 it is
  significantly ANTI-correlated with `pearson_delta_top20` (rho -0.49, p=0.006).
- CD8 fine-tune metrics rest on 5 test perturbations. Do not rank CD8 runs by them.
- Selecting the best of N and reporting its score on the same genes is optimistic. Under a
  pure null, runs clearing p<0.05 report |rho| = 0.31 on average -- the same magnitude as
  the observed "best" runs.
- Do not re-run preprocessing until a grid AND its predictions are done.

## Drop outlier perturbations from the z cohort (deferred to the next predict re-run)

The per-gene z reference is the mean and SD across perturbations, so a few extreme
perturbations change the magnitude of every other score. Drop them from the cohort before
computing that reference. Flag per run (the extreme sets share no members between runs) and
have the re-run write gene_scores/ fresh -- the existing directories are from August and do
not match the October scores, so this cannot be backfilled. Prototype: trimmed_reference_z.py.
Note median/MAD (`zscore_robust`) is NOT this fix: it amplifies one-sided tails.

## Reorganise results/ into a hierarchy (deferred until the CD8 grid finishes)

results/ is 72 flat run directories. Wanted: a tree -- pretrained separated from fine-tuned,
then condition, then architecture/learning rate. Deferred deliberately: the 36 queued CD8
predict jobs write to the current flat paths, and eight analysis scripts glob those names
(run_summary_table.py, replot_candidate_bars.py, perturbation_whisker_plots.py,
candidate_spearman_by_run.py, evaluate_runs.py x2, plot_metric_rank_tables.py,
compare_weight_schemes.py, trimmed_reference_z.py). Moving before the grid completes would
break both. Do it after, and update the glob/resolution logic in those scripts in the same
change -- or build the tree out of symlinks and leave the real directories where they are.

## Per-cell full-gene prediction output (bundle with the outlier-drop re-run)

The screen-space gene_scores hold 41 genes and only means, so there is no per-cell pooled SD
to use as a Cohen's d denominator for transported predictions, and transport_predictions.py
must fit its own 41-gene OT map rather than using the ~4875-gene map. Saving per-cell
full-gene predictions on the Marson/GSE side fixes both, plus the T(mean) != mean(T(cells))
approximation. Then add the d-score to transport_predictions.py.
