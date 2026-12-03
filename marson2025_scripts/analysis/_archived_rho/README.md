# Archived: the confidence-weighted Spearman (rho) evaluation

Archived 2026-11-12. Not deleted -- the scripts still run, and this records what they did,
why they were retired, and what would have to change to bring them back.

## What rho was

One number per model run: Spearman correlation between the predicted net signature shift
for each candidate regulator and that gene's expected direction of effect, graded by
literature confidence (high=2, med=1, low=0.5; FAV positive, UNF negative). It was the
project's headline metric for most of 2026.

## Why it is retired

**1. It cannot be computed on the v3 expected-direction table.** v3 is favourable-only, so
the expected-direction vector is constant and Spearman is undefined. Measured: nan for all
55 runs. This is structural, not a bug.

**2. The thing it was correlating against was confounded.** Every UNF gene in the frozen
table was in the `required` class (TCR signalosome / essential genes), 26 of 59. Direction
was therefore perfectly predicted by functional class, so a model that merely separated
essential genes from regulators scored well on rho without knowing anything about
exhaustion. Dropping `required` took favourable-vs-background AUC from ~0.68 to 0.517 over
55 runs -- most of the apparent signal WAS the confound.

**3. Its axis was unsound.** rho was computed on `mem_eff_minus_exhaust`. Measured over 49
runs on the robust tables:
  - r(mem_eff, exhaust) has median +0.114 but ranges -0.589 to +0.960, and exceeds +0.5 in
    18/49 runs. The two panels' relationship is not stable, so the subtraction means
    something different in different runs and cross-run comparison is not sound.
  - exhaust SD 1.037 vs mem_eff SD 0.647 (ratio 1.86), so exhaustion dominates by variance.
  - r(composite, exhaust) = -0.910 vs r(composite, mem_eff) = +0.462; the composite is
    exhaust-dominated in 38/49 runs.
  In other words the composite was a noisier `-exhaust`, not a balance of two axes.

**4. The confidence weights had no provenance.** The frozen tiers put 47 of 59 genes at
|2|, and the v2 re-tiering was done after the rankings had been seen.

## What replaced it

`../fav_sign_test.py`, which runs four tests on the exhaustion axis of the median/MAD
(`_zscore_robust`) tables:
  - one-group vs a centred null: sign test (binomial), Wilcoxon signed-rank
  - two-group vs expressed non-candidates: Fisher exact, AUC (Mann-Whitney)
Result as of archiving: AUC 0.519, Wilcoxon 3/49 runs at p<0.05 (2.5 expected by chance),
Fisher 0/49, sign test 0/49. No signal at n=35 scorable genes.

## The scripts

Left in place rather than moved, because moving them breaks imports that live scripts still
need -- `EXPECTED_DIRECTION_v2_proposed.py` is read by `run_summary_table.py` and
`plot_metric_rank_tables.py`, which do more than rho. Each rho-only script now carries a
deprecation banner pointing here.

  ../candidate_spearman_by_run.py      rho per run; returns nan on v3
  ../compare_weight_schemes.py         compares rho under different confidence weightings
  ../EXPECTED_DIRECTION_v2_proposed.py the re-tiered weight table rho used
  ../run_summary_table.py              rho is one column; the rest of the script is fine
  ../plot_metric_rank_tables.py        rho is one panel; the rest of the script is fine

## To bring it back

rho needs a mixed FAV/UNF table whose UNF genes are NOT all essential -- genes whose LOSS
makes exhaustion worse.

**How many UNF genes it would take.** Simulated power of Spearman at alpha=0.05 with 67 FAV
genes, sweeping the per-gene effect size d (score = d * direction + N(0,1)), 4000 draws:

    n_UNF    d=0.3   d=0.5   d=0.8
        3     0.15    0.35    0.70
        5     0.23    0.53    0.89
       10     0.39    0.81    0.99
       15     0.52    0.93    1.00
       20     0.62    0.96    1.00
       30     0.76    0.99    1.00
       50     0.87    1.00    1.00
       67     0.92    1.00    1.00

    one-group Wilcoxon on the 67 FAV genes alone:
       d=0.3 -> 0.65    d=0.5 -> 0.98    d=0.8 -> 1.00

Read it this way: 15 UNF genes is only enough if the true effect is d>=0.5. At a more
plausible d=0.3 it takes 30+. And below ~10 UNF genes rho (0.39) is WEAKER than simply
running Wilcoxon on the FAV set (0.65) -- a handful of unfavourable genes costs power
rather than buying it, because the direction vector stays nearly constant. So the revival
threshold is roughly 30 UNF genes, not 15, and anything less is worse than the one-group
test it would replace.

**Candidate UNF genes, and why they are not yet trustworthy.** The v3 review (Wong, Calnan
& Benson, Front Immunol 2026;17:1839064) points to three: RBPJ (clears the screen's gates,
baseMean 128.4, kd 100), KLF2 (fails the gates, baseMean 7.7), TCF7. The evidence for each
is a single line of prose in that review with one primary citation -- a secondary source
describing someone else's screen. That is the SAME unrecorded-provenance weakness that made
the frozen table's directions unreliable (section 2), so these three should be read back
from their primary papers before any of them is used as ground truth. The review PDF is not
stored in this project, so nothing here can be re-checked against it.

**Also** switch the axis from `mem_eff_minus_exhaust` to `exhaust` for the reasons in
section 3.
