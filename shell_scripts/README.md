# shell_scripts

SLURM submit wrappers. Every one sets its own partition, memory and time limit, because those
were measured rather than guessed — see the pipeline docs in [../pipelines/](../pipelines/) for
what each stage actually costs.

All of them read `$PROJECT_ROOT`; nothing else needs configuring. See
[../CONFIG.md](../CONFIG.md).

| folder | what it submits |
|---|---|
| `setup/` | one-time environment and asset installs |
| `filter/` | filtering the raw screen, per condition |
| `preprocess/` | GEARS preprocessing and split install (scGPT arm) |
| `scgpt/` | scGPT / scGenePT fine-tuning and prediction |
| `pie/` | PIE data prep, training, LUAD transfer, panels, AUCell |
| `state/` | STATE datasets, training, LUAD transfer |
| `analysis/` | cross-model evaluation |

## Run order

Each step is one submit script and the code it runs. Full stage detail per model is in
[../pipelines/](../pipelines/).

> **How to read these tables.** Submit is `sbatch <path>` from `$PROJECT_ROOT`; Runs is the
> code that wrapper executes. Every step has a wrapper, and each pins its own partition,
> memory, time limit and conda env. Several group related scripts into one job.
> Numbering is `section.step`, with a third level where one wrapper runs several scripts
> in sequence — those rows repeat the same wrapper path.

### Once

| Submit | Runs | Env |
|:---|:---|:---|
| `setup/submit_install_pie_conda.sh` | creates `envs/pie_conda`, installs `arc-pie` | creates it |
| `setup/submit_install_state_conda.sh` | creates `envs/state_conda`, installs `arc-state` | creates it |
| `setup/submit_RDS_to_h5ad.sh` | `other_scripts/RDS_to_h5ad.R` — only if starting from the Seurat `.rds` | — |
| `pie/submit_download_pie_assets.sh` | `hf download` — PIE checkpoint and knowledge sources | `pie_conda` |
| `setup/submit_h5ad_repair.sh` | `stamp_condition.py`, `drop_genes_from_preprocessed.py` | `pie_conda` |

### scGPT

**Data prep**

| # | Submit | Runs | Per | Env |
|:---|:---|:---|:---|:---|
| 1.1 | `filter/submit_filter_arms.sh <cond>` | `cd4_perturb_scripts/data_prep/filter_cd4_perturb_arms.py` | condition | `scgpt_conda` |
| 1.2 | `preprocess/submit_preprocess_tagged.sh <cond>` | `cd4_perturb_scripts/data_prep/preprocess_cd4_perturb.py` | condition | `scgpt_conda` |
| 1.3 | `preprocess/submit_install_split.sh <cond>` | `cd4_perturb_scripts/data_prep/make_split_stratified.py` | condition | `pertpy_env` |

**Fine-tune and predict**

| # | Submit | Runs | Per | Env |
|:---|:---|:---|:---|:---|
| 2.1 | `scgpt/submit_grid.sh` | `scgpt_scripts/finetune/perturbation_finetune_cd4_perturb.py` | the 30-run grid | `scgpt_conda` |
| 2.2 | `scgpt/submit_job_cd4_perturb.sh predict` | `scgpt_scripts/predict/perturbation_predict_cd4_perturb.py` | run | `scgpt_conda` |
| 2.3 | `scgpt/submit_aucell_predict.sh` | `scgpt_scripts/predict/aucell_predict_cd4_perturb.py` | run | `scgpt_conda` |

`DATA_TAG` must be identical at steps 1.1–2.2.

### PIE

**Data prep**

| # | Submit | Runs | Per | Env |
|:---|:---|:---|:---|:---|
| 1.1 | `filter/submit_filter_cd4_perturb.sh <cond>` | `pie_scripts/data_prep/filter_cd4_perturb.py` | condition | `scgpt_conda` |
| 1.2 | `pie/submit_pie_pipeline.sh` | `pie process` | once (GPU) | `pie_conda` |
| 1.3 | `pie/submit_pie_sort_split.sh sort <cond>` | `pie_scripts/data_prep/sort_pie_expression.py` | condition (400 G) | `pie_conda` |
| 1.4.1 | `pie/submit_pie_prep_cpu.sh` | `pie_scripts/data_prep/build_gene_axis.py` | once | `pie_conda` |
| 1.4.2 | `pie/submit_pie_prep_cpu.sh` | `pie prep` | once (CPU, 7-day) | `pie_conda` |
| 1.5 | `pie/submit_pie_sort_split.sh split` | `pie_scripts/data_prep/make_split_from_state.py` | once | `pie_conda` |

**Train and score**

| # | Submit | Runs | Per | Env |
|:---|:---|:---|:---|:---|
| 2.1 | `pie/submit_pie_train.sh` | `pie train` via `pie_scripts/pie_csvlogger.py` | run | `pie_conda` |
| 2.2 | `pie/submit_pie_eval.sh` | `pie eval` | run | `pie_conda` |

**Transfer to LUAD, then panels**

| # | Submit | Runs | Per | Env |
|:---|:---|:---|:---|:---|
| 3.1 | `pie/submit_luad_split_context.sh` | `build_luad_context.py`, `add_pooled_context.py`, `make_luad_query.py` | once | `pie_conda` |
| 3.2.1 | `pie/submit_pie_infer_luad.sh` | `pie_scripts/luad/make_luad_query.py` | only if the query is absent | `pie_conda` |
| 3.2.2 | `pie/submit_pie_infer_luad.sh` | `pie infer` | → `luad_zeroshot.parquet` (pooled contexts) | `pie_conda` |
| 3.3 | `pie/submit_luad_split_infer.sh` | `pie infer` on the split contexts → `luad_split.parquet` | run | `pie_conda` |
| 3.4 | `pie/submit_de_test_panel.sh` | `pie_scripts/luad/de_test_panel.py` | once | `pertpy_env` |
| 3.5.1 | `pie/submit_pie_build_panels.sh` | `pie_scripts/luad/build_panels_pseudobulk.py` | once | `pie_conda` |
| 3.5.2 | `pie/submit_pie_build_panels.sh` | `pie_scripts/luad/solve_maxrank.py` | once | `pie_conda` |
| 3.6 | `pie/submit_pie_aucell_pseudobulk.sh` | `pie_scripts/luad/luad_aucell_rank.py` | run | `pie_conda` |
| 3.7 | `pie/submit_pie_pb_figures.sh` | `plot_luad_top50.py`, `top_agreement.py` | run | `pertpy_env` |


### STATE

Reuses the PIE filter output — see [../pipelines/state.md](../pipelines/state.md) stage 1.

**Data prep**

| # | Submit | Runs | Per | Env |
|:---|:---|:---|:---|:---|
| 1.1 | `filter/submit_filter_cd4_perturb.sh <cond>` | `pie_scripts/data_prep/filter_cd4_perturb.py` | condition, `OUT_TAG=_pie_wide` | `scgpt_conda` |
| 1.2.1 | `state/submit_state_rebuild_protected.sh` | `state_scripts/data_prep/build_state_wide.py --stage genes` | once | `state_conda` |
| 1.2.2 | `state/submit_state_rebuild_protected.sh` | `state_scripts/data_prep/build_state_wide.py --stage build` | condition | `state_conda` |
| 1.3 | `state/submit_state_prot_chain.sh split <cond>` | `state_scripts/data_prep/make_cellsplit_state_wide.py` | condition | `state_conda` |
| 1.4 | `state/submit_state_prot_chain.sh sort <split> <cond>` | `state_scripts/data_prep/sort_state_h5ad.py` | split × condition | `state_conda` |
| 1.5 | `state/submit_state_prot_chain.sh toml` | `state_scripts/data_prep/make_cellsplit_state_wide.py` | once | `state_conda` |
| 1.6.1 | `state/submit_xhvg.sh hvg` | `state_scripts/data_prep/add_xhvg_state.py --stage hvg` | once | `state_conda` |
| 1.6.2 | `state/submit_xhvg.sh build` | `state_scripts/data_prep/add_xhvg_state.py --stage build` | once | `state_conda` |
| 1.7 | `state/submit_fewshot_toml.sh` | `state_scripts/data_prep/make_fewshot_toml.py` | once | `state_conda` |

**Train**

| # | Submit | Runs | Per | Env |
|:---|:---|:---|:---|:---|
| 2.1 | `state/submit_state_wide.sh train <lr>` | `state tx train` | run | `state_conda` |

**Transfer to LUAD**

| # | Submit | Runs | Per | Env |
|:---|:---|:---|:---|:---|
| 3.1 | `state/submit_luad_xhvg.sh` | `state_scripts/luad/build_luad_xhvg.py` | once | `state_conda` |
| 3.2 | `state/submit_luad_state_query.sh` | `state_scripts/luad/build_luad_state_query.py` | run | `state_conda` |
| 3.3 | `state/submit_state_luad.sh` | `state_scripts/luad/state_predict_cd4_perturb.py` | run | `state_conda` |
| 3.4.1 | `state/submit_state_luad_aucell.sh` | `state_scripts/luad/state_luad_to_aucell.py` | run | `state_conda` |
| 3.4.2 | `state/submit_state_luad_aucell.sh` | `pie_scripts/luad/luad_aucell_rank.py` | run | `state_conda` |

`state/submit_fewshot_toml.sh` replaces step 1.5 with a per-context holdout TOML, and
`pie/submit_pie_panel_grid_build.sh` builds the cell-level panels instead of the pseudobulk ones.

> Chain steps 1.3–1.5 with `--dependency=afterok`. The TOML globs the split directories while the
> sort rewrites those files **in place**, so running the sort first avoids racing it.

### Not yet run

| Submit | Runs | Env |
|:---|:---|:---|
| `pie/submit_pie_infer_luad_allscreen.sh` | `pie_scripts/luad/make_luad_query.py --scope allscreen`, `pie infer` | `pie_conda` |
| `pie/submit_cd8_luad_context.sh` | `build_luad_context.py`, `make_luad_query.py` | `pie_conda` |

- **pie/submit_pie_infer_luad_allscreen.sh** — all 11,505 screen-targeted genes instead of PIE's 5,537; 5,968 never trained on
- **pie/submit_cd8_luad_context.sh** — CD8 LUAD arm, never run

### Evaluation

Any order, once the above are done.

| Submit | Runs | Env |
|:---|:---|:---|
| `analysis/submit_celleval_arc.sh` | `state_scripts/analysis/celleval_arc_protocol.py` | `state_conda` |
| `analysis/submit_celleval_baseline.sh` | `cell-eval` on a STATE prediction dir | `state_conda` |
| `analysis/submit_baseline_rungs.sh` | `pie_scripts/analysis/informed_baseline.py` | `pie_conda` |
| `analysis/submit_exhaustion_fraction.sh` | `cd4_perturb_scripts/exhaustion/exhaustion_fraction_by_perturbation.py` | `pertpy_env` |
| `state/submit_blind_baseline.sh` | `state_scripts/analysis/blind_baseline.py` | `state_conda` |
| `pie/submit_pie_baselines.sh` | `baseline_comparison.py`, `pie_all_metrics_baselines.py`, `delta_baselines.py` | `pie_conda` |
| `pie/submit_pie_metrics.sh` | `collect_pie_metrics.py`, `scgpt_all_runs_baselines.py`, `plot_pie_metrics.py`, `plot_pie_val_curves.py` | `non_scgpt` |
| `pie/submit_pie_panel_eval.sh` | `pie_scripts/panel/{panel_eval,panel_rank_eval,panel_per_gene}.py` | `pie_conda` |
| `scgpt/submit_scgpt_analysis.sh` | `evaluate_runs.py`, `plot_finetune_metrics.py`, `plot_prediction_rank_tables.py` | `non_scgpt` |
| `analysis/submit_screen_figures.sh` | `aucell_rank_perturbations.py`, `plot_by_condition.py`, `plot_transfer_slide.py` | `non_scgpt` |
| `state/submit_state_figures.sh` | `state_scripts/analysis/plot_state_val_curves.py` | `non_scgpt` |

## setup/

| script | what it does |
|---|---|
| `submit_install_pie_conda.sh` | creates `envs/pie_conda` and installs `arc-pie` |
| `submit_install_state_conda.sh` | installs `arc-state` into `envs/state_conda`, with the upper bounds arc-state leaves open |
| `submit_RDS_to_h5ad.sh` | loads the R module and converts the Seurat `.rds` TIL data to `.h5ad` |

## filter/

| script | what it does |
|---|---|
| `submit_filter_arms.sh` | the scGPT arm. Re-filters one condition with the curated priority arm; `OUT_TAG` picks the generation |
| `submit_filter_cd4_perturb.sh` | the PIE arm. Same raw input, PIE's own gates |
| `submit_filter_exhaustion_cells.sh` | counts cells detecting ≥ MIN_K of the exhaustion panel across the 12 `assigned_guide` files |

## preprocess/

| script | what it does |
|---|---|
| `submit_preprocess.sh` | preprocessing only, on `scu-cpu` — no stage here touches a GPU |
| `submit_preprocess_tagged.sh` | preprocesses a tagged filtered dataset into a GEARS dataset without touching v1. `DATA_TAG` is mandatory |
| `submit_install_split.sh` | regenerates the stratified split from the authoritative preprocessed data and installs it |

## scgpt/

| script | what it does |
|---|---|
| `submit_grid.sh` | the fine-tune grid: 3 conditions × {plain, scGenePT} × 5 learning rates. `DATA_TAG=v3pub` is set inside, and `%4` matches the QOS GPU cap |
| `submit_job_cd4_perturb.sh` | single-run driver: `train`, `predict`, `predict-pretrained` |
| `submit_aucell_predict.sh` | AUCell scoring of predictions on the screen control pool |

## pie/

Data preparation and training:

| script | what it does |
|---|---|
| `submit_download_pie_assets.sh` | the cross-dataset checkpoint and the gene-level knowledge sources |
| `submit_pie_pipeline.sh` | raw counts → filtered → log1p expression → DE parquets → one preprocessed dataset with the three conditions as contexts. GPU, because the DE stage is CUDA-only |
| `submit_pie_prep_cpu.sh` | the `prep` stage alone, on CPU — it needs the 7-day limit, not the 48-hour GPU one |
| `submit_pie_train.sh` | training from scratch. `SPLIT` defaults to `splits_shared`, the split the reported run used |
| `submit_pie_eval.sh` | scores `best_auprc.ckpt` on the val split and writes per-gene predictions |
| `submit_pie_baselines.sh` | the baseline rungs; paths passed explicitly |

LUAD transfer, panels and ranking:

| script | what it does |
|---|---|
| `submit_pie_infer_luad.sh` | zero-shot prediction for every known perturbation in each LUAD context |
| `submit_pie_infer_luad_allscreen.sh` | the same over every gene the screen targets, not just PIE's training vocabulary |
| `submit_luad_split_context.sh` | rebuilds the contexts with Pre-exh as its own, instead of pooled into Exh |
| `submit_luad_split_infer.sh` | inference against those split contexts |
| `submit_de_test_panel.sh` | the donor-level pseudobulk DE and the volcano plots |
| `submit_pie_panel_grid.sh` | the panel-size sweep over the cell-level grid |
| `submit_pie_aucell_pseudobulk.sh` | **the reported ranking.** AUCell on the pseudobulk panels at the solved threshold, in both filtered and unfiltered modes |
| `submit_pie_pb_figures.sh` | the top-50 tables and agreement heatmaps for those results |
| `submit_pie_luad_eval.sh` | the LUAD transfer gates |
| `submit_cd8_luad_context.sh` | stage 1 of the CD8 LUAD arm. Never run — kept as a record of intent |

## state/

| script | what it does |
|---|---|
| `submit_state_wide.sh` | STATE on the wide dataset — all three culture conditions as contexts |
| `submit_job_state_cd4_perturb.sh` | single-run driver, mirroring the scGPT one so the two are comparable |
| `submit_state_rebuild_protected.sh` | rebuilds the gene space as HVG + perturbed + the shared 72-gene `protected_readouts.txt` (PUB39 + REG8 + exh25 + preexh25 + exh_preexh25 + treg25) |
| `submit_state_prot_chain.sh` | the stages of that rebuild: `split`, `sort`, `toml`. Everything writes to `*_prot_*` paths |
| `submit_xhvg.sh` | adds `X_hvg`. Must be a batch job — the HVG stage densifies ~600k × ~10.3k per `batch_key` group |
| `submit_sort_donor.sh` | re-sorts by `(donor, cell_type, pert)`. **Only** for `basal_mapping_strategy=batch`; the default `random` strategy needs the sort in `submit_state_prot_chain.sh` instead |
| `submit_luad_xhvg.sh` | the LUAD `X_hvg` build. Note D1 is index 0 in `batch_onehot_map`, which is also infer's silent fallback for unknown donors |
| `submit_luad_state_query.sh` | builds the LUAD inference query |
| `submit_state_luad.sh` | runs the LUAD prediction |
| `submit_state_luad_aucell.sh` | the same AUCell readout PIE uses, so the two models are comparable |
| `submit_blind_baseline.sh` | the no-perturbation-information baseline |

## analysis/

| script | what it does |
|---|---|
| `submit_celleval_arc.sh` | Arc's published protocol via the Python API — the cell-eval CLI cannot express it |
| `submit_celleval_baseline.sh` | model metrics, control-only-baseline metrics, and the ceiling for a STATE prediction directory |
| `submit_baseline_rungs.sh` | the full set of baseline rungs across models |
| `submit_exhaustion_fraction.sh` | per-perturbation fraction of exhaustion-high cells across the 12 `assigned_guide` files |
