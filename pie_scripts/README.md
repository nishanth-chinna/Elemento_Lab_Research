# pie_scripts

PIE on the CD4 screen, plus the LUAD transfer and the AUCell ranking that the thesis reports.
Run order and costs are in [../pipelines/pie.md](../pipelines/pie.md).

PIE eats **raw counts at full gene width** and does its own filtering, normalisation and
differential expression. It is never fed the scGPT preprocessing output.

| folder | stage |
|---|---|
| `data_prep/` | filter, gene axis, sort, split |
| `luad/` | LUAD contexts, panels, AUCell ranking |
| `panel/` | does PIE predict the exhaustion panel on held-out perturbations? |
| `analysis/` | baselines, metrics, figures |
| `configs/` | config fragments passed to the `pie` CLI |

## Run order

Each step is one submit script and the code it runs. Stage labels in brackets match
[../pipelines/pie.md](../pipelines/pie.md).

> **How to read the Submit column.** Every step has a SLURM wrapper: run `sbatch <that path>`
> from `$PROJECT_ROOT`. Each wrapper pins its own partition, memory, time limit and conda env,
> so nothing here needs to be run by hand. Several wrappers group related scripts into one job
> — the Runs column lists them in the order they execute.
> Numbering is `section.step`, with a third level where one wrapper runs several scripts
> in sequence — those rows repeat the same wrapper path.

### 1 · Build the dataset

| # | Submit | Runs | Env |
|:---|:---|:---|:---|
| 1.1 | `pie/submit_download_pie_assets.sh` | `hf download` | `pie_conda` |
| 1.2 | `filter/submit_filter_cd4_perturb.sh <cond>` | `data_prep/filter_cd4_perturb.py` | `scgpt_conda` |
| 1.3 | `pie/submit_pie_pipeline.sh` | `pie process` | `pie_conda` |
| 1.4 | `pie/submit_pie_sort_split.sh sort <cond>` | `data_prep/sort_pie_expression.py` | `pie_conda` |
| 1.5.1 | `pie/submit_pie_prep_cpu.sh` | `data_prep/build_gene_axis.py` | `pie_conda` |
| 1.5.2 | `pie/submit_pie_prep_cpu.sh` | `pie prep` | `pie_conda` |
| 1.6 | `pie/submit_pie_sort_split.sh split` | `data_prep/make_split_from_state.py` | `pie_conda` |

- **1.1** — Checkpoint and the ten knowledge sources *(stage 0)*
- **1.2** — One job per condition *(stage 1)*
- **1.3** — GPU — the DE stage is CUDA-only *(stage 2)*
- **1.4** — **Not optional** — `prep` does one read per `(context, pert)` group, and unsorted it takes ~31 h instead of 17.5 min. Does a full `read_h5ad`; the files are 104–124 GB each *(stage 2a)*
- **1.5.1** — Writes the axis only if absent *(stage 2b)*
- **1.5.2** — CPU, needs the 7-day limit *(stage 2b)*
- **1.6** — Pass `--out-dir` explicitly *(stage 3)*

> **Pass `--out-dir` at step 1.6.** The script's own default writes `splits_fs701515`, a
> different draw from the `splits_shared` the reported run trained on.

### 2 · Train and score

| # | Submit | Runs | Env |
|:---|:---|:---|:---|
| 2.1 | `pie/submit_pie_train.sh` | `pie train` (via `pie_csvlogger.py`) | `pie_conda` |
| 2.2 | `pie/submit_pie_eval.sh` | `pie eval` | `pie_conda` |

- **2.1** — *(stage 4)*
- **2.2** — Scores `best_auprc.ckpt` on the val split *(stage 5)*

### 3 · Transfer to LUAD

| # | Submit | Runs | Env |
|:---|:---|:---|:---|
| 3.1.1 | `pie/submit_luad_split_context.sh` | `luad/build_luad_context.py` | `pie_conda` |
| 3.1.2 | `pie/submit_luad_split_context.sh` | `luad/add_pooled_context.py` | `pie_conda` |
| 3.1.3 | `pie/submit_luad_split_context.sh` | `luad/make_luad_query.py` | `pie_conda` |
| 3.2 | *no wrapper* | `envs/pie_conda/bin/pie prep name=cd4_luad controls_only=true` | — |
| 3.3.1 | `pie/submit_pie_infer_luad.sh` | `luad/make_luad_query.py` | `pie_conda` |
| 3.3.2 | `pie/submit_pie_infer_luad.sh` | `pie infer` | `pie_conda` |
| 3.4 | `pie/submit_luad_split_infer.sh` | `pie infer` | `pie_conda` |
| 3.5.1 | `pie/submit_pie_luad_eval.sh` | `luad/luad_transfer_eval.py` | `pie_conda` |
| 3.5.2 | `pie/submit_pie_luad_eval.sh` | `luad/luad_aucell_rank.py` | `pie_conda` |

- **3.1.1** — Contexts from the TIL data; Pre-exh gets its own *(stage 6a)*
- **3.1.2** — Appends pooled Exh+Pre-exh; refuses to run twice *(stage 6b)*
- **3.1.3** — → `luad_query_split.json`
- **3.2** — The one step with no wrapper — a bare CLI call, run it on a login node *(stage 6c)*
- **3.3.1** — Only if the query is absent *(stage 6d)*
- **3.3.2** — → `infer/luad_zeroshot.parquet`, the POOLED contexts *(stage 6e)*
- **3.4** — **The predictions the reported ranking scores.** Writes `infer/luad_split.parquet` against the SPLIT contexts, which is what `submit_pie_aucell_pseudobulk.sh` reads
- **3.5.1** — Context sensitivity, self-knockdown, exhaustion axis *(stage 6f)*
- **3.5.2** — The transfer gates *(stage 6f)*

### Not yet run

| Submit | Runs | Env |
|:---|:---|:---|
| `pie/submit_pie_infer_luad_allscreen.sh` | `luad/make_luad_query.py --scope allscreen`, then `pie infer` | `pie_conda` |
| `pie/submit_cd8_luad_context.sh` | `luad/build_luad_context.py`, `luad/make_luad_query.py` | `pie_conda` |

- **pie/submit_pie_infer_luad_allscreen.sh** — Scores **every gene the screen targets**, not just PIE's training vocabulary: 11,505 perturbations × 3 contexts = 34,515 rows, 2.1× the normal run. 5,968 of them the model never trained on
- **pie/submit_cd8_luad_context.sh** — Stage 1 of a **CD8** LUAD arm. Never run; `data/pie_data/luad_cd8_context` does not exist

Why all-screen is possible at all: PIE has **no learned per-perturbation embedding**. Identity
comes from gene-keyed knowledge sources, and `rows_from_query` validates only dataset+context,
so an unseen gene is scorable as long as a source carries it — all four cover ~11,300 of the
11,526, and only 21 genes have no source. scGPT and STATE cannot do this; STATE's one-hot
perturbation slots leave held-out perturbations at random initialisation.

The caveat before reporting it: those 5,968 unseen predictions are extrapolation from
sequence, text and network priors with **no held-out measurement to validate them**, and on
*seen* perturbations PIE beats the perturbation-blind baseline by only 1.25×.

### 4 · Panels and the reported ranking

| # | Submit | Runs | Env |
|:---|:---|:---|:---|
| 4.1 | `pie/submit_de_test_panel.sh` | `luad/de_test_panel.py` | `pertpy_env` |
| 4.2.1 | `pie/submit_pie_build_panels.sh` | `luad/build_panels_pseudobulk.py` | `pie_conda` |
| 4.2.2 | `pie/submit_pie_build_panels.sh` | `luad/solve_maxrank.py` | `pie_conda` |
| 4.3 | `pie/submit_pie_aucell_pseudobulk.sh` | `luad/luad_aucell_rank.py` | `pie_conda` |
| 4.4.1 | `pie/submit_pie_pb_figures.sh` | `analysis/plot_luad_top50.py` | `pertpy_env` |
| 4.4.2 | `pie/submit_pie_pb_figures.sh` | `analysis/top_agreement.py` | `pertpy_env` |

- **4.1** — Donor-level pseudobulk DE and the volcanoes *(stage 8a)*
- **4.2.1** — → `data/panels/grid_pseudobulk/` *(stage 8b)*
- **4.2.2** — **Not optional** — at the 5% default the panel genes are pinned at the ceiling *(stage 8c)*
- **4.3** — Both modes: filtered and unfiltered *(stage 8d)*
- **4.4.1** — The 9 top-50 tables *(stage 8e)*
- **4.4.2** — The agreement heatmaps *(stage 8e)*

`pie/submit_pie_panel_grid.sh` → `luad/build_panel_grid.py` substitutes for steps 4.1–4.2.1 when
you want the earlier cell-level panels; it is what the panel-size sweep runs on.

### 5 · Baselines and figures

Any order, once step 2.2 is done. See the tables below for what each one answers.

| Submit | Runs | Env |
|:---|:---|:---|
| `pie/submit_pie_baselines.sh` | `analysis/baseline_comparison.py`, `pie_all_metrics_baselines.py`, `delta_baselines.py` | `pie_conda` |
| `analysis/submit_baseline_rungs.sh` | `analysis/informed_baseline.py` | `pie_conda` |
| `pie/submit_pie_metrics.sh` | `analysis/scgpt_all_runs_baselines.py`, `collect_pie_metrics.py`, `plot_pie_metrics.py`, `plot_pie_val_curves.py` | `non_scgpt` |
| `pie/submit_pie_panel_eval.sh` | `panel/panel_eval.py`, `panel/panel_rank_eval.py`, `panel/panel_per_gene.py` | `pie_conda` |

## data_prep/

| script | what it does |
|---|---|
| `filter_cd4_perturb.py` | builds the raw-count input, one file per condition. Drops three gates the scGPT filter applies because `pie process` already applies them. **Serves STATE too**: `OUT_TAG=_pie_wide` with the tier caps lifted (`N_MED=N_LOW=100000`) gives the 5,746-perturbation dataset STATE trains on, vs 3,453 at the default |
| `build_gene_axis.py` | writes an explicit gene axis: the DE-tested genes plus a protected panel, instead of `prep`'s default |
| `sort_pie_expression.py` | sorts the `pie process` expression h5ad so each `(condition, perturbation)` group is contiguous — `prep`'s pseudobulk does one read per group |
| `make_split_from_state.py` | gives PIE the same per-context 70/15/15 split STATE uses, so the two are comparable. Pass `--out-dir` explicitly; the default writes a different draw |
| `drop_genes_from_preprocessed.py` | removes genes from a built preprocessed dir. A repair tool — `pie train` requires a `gene_text` row for every gene on the axis |

## luad/

| script | what it does |
|---|---|
| `build_luad_context.py` | turns the CD4 LUAD TIL data into PIE context h5ads for zero-shot transfer |
| `add_pooled_context.py` | appends a pooled Exh+Pre-exh context by duplicating those cells under a new label; refuses to run twice |
| `make_luad_query.py` | query file for `pie infer`. `--scope model` (default) uses the perturbations the model knows; `--scope allscreen` uses every gene the screen targets, keeping those a knowledge source carries |
| `de_test_panel.py` | the donor-level pseudobulk DE behind the panels, and the volcano plots |
| `build_panels_pseudobulk.py` | builds the panels actually used: FDR<0.05, then ranked on mean log1p difference |
| `build_panel_grid.py` | the earlier cell-level panels — three contrasts × seven sizes × ±lineage genes. Kept for the panel-size sweep |
| `solve_maxrank.py` | bisects for the maxRank where control AUCell equals a target (default 0.50). Not optional: at the 5% default the panel genes are pinned at the ceiling |
| `luad_aucell_rank.py` | ranks LUAD predictions by AUCell on a given panel |
| `luad_transfer_eval.py` | does PIE transfer to LUAD at all — context sensitivity, self-knockdown, exhaustion axis |

## panel/

| script | what it does |
|---|---|
| `panel_eval.py` | does PIE predict exhaustion-panel responses for held-out perturbations? |
| `panel_rank_eval.py` | rank-based panel scoring, which can see the exhaustion genes where AUCell at the standard maxRank cannot |
| `panel_per_gene.py` | per-panel-gene predictability against expression-matched peers |

## analysis/

Five baseline rungs, each answering a different question — none is redundant:

| script | what it does |
|---|---|
| `baseline_comparison.py` | PIE vs random, gene-marginal and dir-marginal — the blind floor, scored with PIE's own metric code |
| `pie_all_metrics_baselines.py` | all six of PIE's native metrics, for PIE and three baselines, through `pie.metrics.score` |
| `informed_baseline.py` | the informed rung: the held-out perturbation's own effect from the contexts where it was trained. Not a null — an upper reference |
| `delta_baselines.py` | model vs the mean training effect on the delta, for PIE and scGPT, on GEARS' recipe |
| `scgpt_all_runs_baselines.py` | every scGPT run against the baseline of **its own** generation; each has a different split and gene axis |

Figures and tables:

| script | what it does |
|---|---|
| `collect_pie_metrics.py` | the lr-sweep table, read from each checkpoint's callback without loading weights |
| `plot_pie_metrics.py` | all the sweep and held-out figures; derives the AUPRC chance rate from the labels |
| `plot_pie_val_curves.py` | `val/loss` and `val/binary_auprc` from the CSVLogger output |
| `plot_luad_top50.py` | the top-50 exhaustion-reducing table as a PNG, with the AUCell metrics |
| `top_agreement.py` | agreement between the nine rankings: overlap@k, RBO, and rho on the union top-50 |

## Root

`pie_csvlogger.py` — runs the `pie` CLI with a local CSVLogger instead of wandb.
