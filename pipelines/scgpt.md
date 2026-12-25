# scGPT pipeline — start to finish

Every script that runs, in order, for the CD4 perturbation screen (`cd4_perturb`), plus
scGenePT, which is the same pipeline with gene-text embeddings switched on.

Shell paths are relative to `$PROJECT_ROOT`; the **Does the work** column is relative to
`scripts/`. scGPT is the only arm that uses GEARS preprocessing — PIE and STATE both read the
filter output directly.

---

## Stage overview

| # | Stage | Submit script (`scripts/shell_scripts/`) | Does the work | Output |
|---|---|---|---|---|
| 1 | Filter | `filter/submit_filter_arms.sh` × 3 | `cd4_perturb_scripts/data_prep/filter_cd4_perturb_arms.py` | `data/cd4_perturb_data/<cond>_selected_perts_<tag>.h5ad` |
| 2 | Preprocess | `preprocess/submit_preprocess_tagged.sh` × 3 | `data_prep/preprocess_cd4_perturb.py` | `data/cd4_perturb_data/cd4_perturb_<cond>_<tag>/` (GEARS) |
| 3 | Split | `preprocess/submit_install_split.sh` × 3 | `data_prep/make_split_stratified.py` | the split installed into the GEARS dataset |
| 4 | Fine-tune | `scgpt/submit_grid.sh` | `scgpt_scripts/finetune/perturbation_finetune_cd4_perturb.py` | `results/cd4_perturb/scgpt/<gen>/<run>/` |
| 5 | Predict | `scgpt/submit_job_cd4_perturb.sh predict` | `scgpt_scripts/predict/perturbation_predict_cd4_perturb.py` | `<run>/signature_pert_results/` |
| 5b | AUCell predict | `scgpt/submit_aucell_predict.sh` | `scgpt_scripts/predict/aucell_predict_cd4_perturb.py` | AUCell scores on the screen control pool |
| 6 | Evaluate | *(none — run by hand)* | `scgpt_scripts/analysis/*.py` | `results/cd4_perturb/analysis/scgpt/` |

## DATA_TAG is the whole versioning story

One code path builds every generation; the tag selects which. `preprocess_cd4_perturb.py`
reads `DATA_TAG` from the environment and threads it through every output path, refusing to
overwrite an existing tagged dataset unless `OVERWRITE=1`.

| tag | what it is |
|---|---|
| *(empty)* | v1 — 240 perturbations, drawn at random within effect tiers |
| `v2` | re-filter, 306/298/289 perturbations |
| `v3` | the direction-table generation |
| `v3pub` | **current.** Published lists only: no hand-curated gene protection |

`submit_grid.sh` pins `DATA_TAG=v3pub`; the other wrappers take whatever you pass.

## Perturbation selection

The filter draws a **stratified random subsample** of the gated perturbation pool — the same
pool PIE and STATE use, but capped, because a single scGPT run takes nearly a day and the
full pool is 5,745 perturbations against this arm's ~290. The caps are `N_HIGH/N_MED/N_LOW`,
applied within DE-effect tiers; PIE and STATE lift them (`N_MED=N_LOW=100000`), scGPT cannot.

On top of the random draw, **every protected readout gene that is itself perturbed in the
pool is forced in** — 37 of the 72, of which a random draw catches ~6. These are the
self-knockdown positive controls: knock out a panel gene and the panel must move for a known
reason. They do not bias the ranking, because `--exclude-panel-perts` removes panel-member
perturbations from the AUCell result by construction.

## Gene space

`preprocess_cd4_perturb.py` keeps **HVG ∪ perturbed ∪ 72 protected readouts**, read from
`cd4_perturb_scripts/data_prep/protected_readouts.txt` — the one file all three models read,
so their protected sets are identical by construction rather than kept in sync by hand:

- `PUB39` — 35 of the 39 genes in the published CD4 exhaustion signature
  (supp. table T4, same LUAD cohort this project transfers into). LIMS1, MYO7A, BHLHE40-AS1
  and LINC00892 are not in the reference; LRMP is queried as IRAG2 after the HGNC rename.
- `REG8` — the paper's canonical checkpoint set, plus ENTPD1 (9 genes).
- `exh25`, `preexh25`, `exh_preexh25` — top 25 by donor-level pseudobulk DE (FDR<0.05, then
  ranked on mean log1p-CP10K difference) for Exh, Pre-exh and pooled Exh+Pre-exh vs Naive/TCM.
- `treg25` — the same procedure for Tregs vs Naive/TCM. Immunosuppressive Tregs are elevated
  in preinvasive LUAD, so lowering this signature is favourable in its own right.
- Union after de-duplication: **72 genes**. A gene being on the list does not make it a
  candidate — these are readouts, and `--exclude-panel-perts` drops panel-member
  perturbations from the ranking.

`v3pub` removed the hand-curated protection on top of this, so 81 further genes — the TCR
signalosome among them — now survive on HVG merit alone. Protection runs **before**
`filter_genes`, or a protected gene expressed in fewer than 3 cells is culled before
protection can act (the v1 RPL13A failure).

The resulting axis is ~5,200 genes per condition — the smallest of the three models
(PIE's training axis is 15,054, STATE's 10,346; PIE's LUAD axis is 14,643 after intersecting
with LUAD). `n_hvg=5000` is scGenePT's convention, kept deliberately.

## 4. Fine-tune

```bash
sbatch scripts/shell_scripts/scgpt/submit_grid.sh          # all 30
LRS="5e-6 1e-5" sbatch --array=0-11%4 scripts/shell_scripts/scgpt/submit_grid.sh
```

3 conditions × {plain, scGenePT} × 5 learning rates = 30 fine-tunes. `DATA_TAG=v3pub` is set
inside the wrapper, not left to the caller. The `%4` throttle matches the `normal` QOS
`gres/gpu=4` cap.

scGPT trains on a random 1,536 of the ~5,200 genes per step but predicts on all of them —
that is scGPT's own design, not a bug here.

## 6. Evaluation

| script | what it answers |
|---|---|
| `analysis/evaluate_runs.py` | six analyses over a results tree, plus a preflight that refuses to trust the numbers when the panels, candidate list and scorer disagree. The delta metrics are extracted from `run.log`, which is appended across job restarts. |
| `analysis/plot_finetune_metrics.py` | the full figure and table set for the test metrics |
| `analysis/plot_prediction_rank_tables.py` | ranked prediction tables as PNGs, per screen × metric × cell class |
| `pie_scripts/analysis/delta_baselines.py --model scgpt` | scGPT against the mean-training-effect baseline, on GEARS' own recipe |
| `pie_scripts/analysis/scgpt_all_runs_baselines.py` | every run against the baseline of **its own** generation — each has a different split and gene axis |

**Use `pearson_delta_de`, not `pearson_de`.** The two anti-correlate (r = -0.60), and
`pearson_de` is the one GEARS writes to `*_test_metrics.json`; the delta metrics are only in
`run.log`. GEARS' `compute_metrics` has no delta key at all — they come from
`deeper_analysis()`.

## Gotchas

- **Pretrained runs are the ~0 control, not a baseline.** Exclude them from rankings.
- **GEARS has no `train_subgroup` key**, so training perturbations get silently labelled
  `external` unless handled.
- **LUAD transfer fails for this model.** scGPT ignores the LUAD basal cells and emits the
  training profile: 99.7% of a LUAD delta is a single shared constant. The LUAD arm is
  reported as a negative result, and `submit_aucell_predict.sh` therefore scores the
  **screen** control pool, not LUAD.
- Each generation is a different dataset. A lift computed against another generation's
  baseline is meaningless.
