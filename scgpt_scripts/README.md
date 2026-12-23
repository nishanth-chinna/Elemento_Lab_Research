# scgpt_scripts

scGPT and scGenePT on the CD4 screen. Run order, the `DATA_TAG` versioning scheme and the gene
space are in [../pipelines/scgpt.md](../pipelines/scgpt.md).

This is the only arm that uses GEARS preprocessing; its input comes from
`cd4_perturb_scripts/data_prep/`. scGenePT is the same pipeline with gene-text embeddings
switched on, not a separate script.

| folder | stage |
|---|---|
| `finetune/` | fine-tuning |
| `predict/` | prediction and signature scoring |
| `analysis/` | evaluation figures and tables |

## Run order

Each step is one submit script and the code it runs. Stage labels in brackets match
[../pipelines/scgpt.md](../pipelines/scgpt.md).

> **How to read the Submit column.** Every step has a SLURM wrapper: run `sbatch <that path>`
> from `$PROJECT_ROOT`. Each wrapper pins its own partition, memory, time limit and conda env,
> so nothing here needs to be run by hand. Several wrappers group related scripts into one job
> — the Runs column lists them in the order they execute.
> Numbering is `section.step`, with a third level where one wrapper runs several scripts
> in sequence — those rows repeat the same wrapper path.

### 1 · Build the dataset

One job per condition. These three scripts live in `cd4_perturb_scripts/data_prep/`.

| # | Submit | Runs | Env |
|:---|:---|:---|:---|
| 1.1 | `filter/submit_filter_arms.sh <cond>` | `filter_cd4_perturb_arms.py` | `scgpt_conda` |
| 1.2 | `preprocess/submit_preprocess_tagged.sh <cond>` | `preprocess_cd4_perturb.py` | `scgpt_conda` |
| 1.3 | `preprocess/submit_install_split.sh <cond>` | `make_split_stratified.py` | `pertpy_env` |

- **1.1** — `OUT_TAG` names the generation *(stage 1)*
- **1.2** — → GEARS dataset. `DATA_TAG` mandatory *(stage 2)*
- **1.3** — Stratified split, installed into the dataset *(stage 3)*

### 2 · Fine-tune and predict

| # | Submit | Runs | Env |
|:---|:---|:---|:---|
| 2.1.1 | `scgpt/submit_grid.sh` | — | `scgpt_conda` |
| 2.1.2 | `scgpt/submit_job_cd4_perturb.sh finetune` | `finetune/perturbation_finetune_cd4_perturb.py` | `scgpt_conda` |
| 2.2 | `scgpt/submit_job_cd4_perturb.sh predict` | `predict/perturbation_predict_cd4_perturb.py` | `scgpt_conda` |
| 2.3 | `scgpt/submit_aucell_predict.sh` | `predict/aucell_predict_cd4_perturb.py` | `scgpt_conda` |

- **2.1.1** — Array driver: 3 conditions × {plain, scGenePT} × 5 lrs = 30 tasks, `%4` throttle *(stage 4)*
- **2.1.2** — What each array task execs *(stage 4)*
- **2.2** — Predictions and signature scores *(stage 5)*
- **2.3** — AUCell on the screen control pool, not LUAD *(stage 5b)*

> **`DATA_TAG` must be the same value at steps 1.1–2.2.** It selects both the GEARS dataset and
> the gene space, so a mismatch silently scores the wrong vocabulary.

### 3 · Baselines and figures

Any order, once step 2.2 is done.

| Submit | Runs | Env |
|:---|:---|:---|
| `scgpt/submit_scgpt_analysis.sh` | `analysis/evaluate_runs.py` | `non_scgpt` |
| `scgpt/submit_scgpt_analysis.sh` | `analysis/plot_finetune_metrics.py` | `non_scgpt` |
| `scgpt/submit_scgpt_analysis.sh` | `analysis/plot_prediction_rank_tables.py` | `non_scgpt` |
| `pie/submit_pie_baselines.sh` | `pie_scripts/analysis/delta_baselines.py --model scgpt` | `pie_conda` |
| `pie/submit_pie_metrics.sh` | `pie_scripts/analysis/scgpt_all_runs_baselines.py` | `non_scgpt` |

- **scgpt/submit_scgpt_analysis.sh** — Six analyses plus a panel-drift preflight
- **scgpt/submit_scgpt_analysis.sh** — Figures and tables for the test metrics
- **scgpt/submit_scgpt_analysis.sh** — Ranked prediction tables as PNGs
- **pie/submit_pie_baselines.sh** — Against the mean training effect
- **pie/submit_pie_metrics.sh** — Every run against its own generation's baseline

## finetune/

| script | what it does |
|---|---|
| `perturbation_finetune_cd4_perturb.py` | fine-tunes scGPT (or scGenePT) on one condition at one learning rate. Parameters come from the command line so a single submit script drives the whole grid. Early stopping at patience 7 with a 15-epoch ceiling |

## predict/

| script | what it does |
|---|---|
| `perturbation_predict_cd4_perturb.py` | predicts perturbation responses from a fine-tuned checkpoint and scores the signature panels. `DATA_TAG` must match the fine-tune run exactly — it selects both the GEARS dataset and the gene space |
| `aucell_predict_cd4_perturb.py` | AUCell scoring of those predictions on the screen's own control pool. Deliberately not LUAD: scGPT ignores the LUAD basal cells and emits the training profile |

Both carry a `SMOKE_TEST` flag that redirects output to a `*_SMOKETEST` directory, so a test
run cannot overwrite real results.

## analysis/

| script | what it does |
|---|---|
| `evaluate_runs.py` | six analyses over a results tree, plus a preflight that refuses to trust the numbers when the panels, the candidate list and the scorer disagree. The delta metrics are parsed out of `run.log`, which is appended across job restarts |
| `plot_finetune_metrics.py` | the full figure and table set for the fine-tuning test metrics, CD4 and CD8 side by side |
| `plot_prediction_rank_tables.py` | ranked prediction tables as PNGs, one per screen × metric × cell class |

Two more scGPT evaluations live in `pie_scripts/analysis/`, because they share that module's
baseline machinery: `delta_baselines.py --model scgpt` and `scgpt_all_runs_baselines.py`.

**Use `pearson_delta_de`, not `pearson_de`** — the two anti-correlate (r = -0.60), and only
`pearson_de` is written to `*_test_metrics.json`.
