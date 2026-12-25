# cd4_perturb_scripts

The CD4 CRISPR screen itself: filtering, preprocessing, and the exhaustion readouts computed
on **measured** data rather than model predictions.

The scGPT arm's input comes from `data_prep/` here; see
[../pipelines/scgpt.md](../pipelines/scgpt.md). PIE and STATE use their own filters.

| folder | stage |
|---|---|
| `data_prep/` | filter, preprocess, split |
| `exhaustion/` | exhaustion readouts on the measured screen |
| `aucell/` | AUCell ranking of screen perturbations |
| `analysis/` | figures |

## Run order

Each step is one submit script and the code it runs. `data_prep/` is section 1 of the scGPT
pipeline ([../pipelines/scgpt.md](../pipelines/scgpt.md)); everything else here reads the
screen directly and is independent of it.

> **How to read the Submit column.** Every step has a SLURM wrapper: run `sbatch <that path>`
> from `$PROJECT_ROOT`. Each wrapper pins its own partition, memory, time limit and conda env,
> so nothing here needs to be run by hand. Several wrappers group related scripts into one job
> — the Runs column lists them in the order they execute.

### 1 · scGPT input — strict order, one job per condition

| # | Submit | Runs | Env |
|:---|:---|:---|:---|
| 1.1 | `filter/submit_filter_arms.sh <cond>` | `data_prep/filter_cd4_perturb_arms.py` | `scgpt_conda` |
| 1.2 | `preprocess/submit_preprocess_tagged.sh <cond>` | `data_prep/preprocess_cd4_perturb.py` | `scgpt_conda` |
| 1.3 | `preprocess/submit_install_split.sh <cond>` | `data_prep/make_split_stratified.py` | `pertpy_env` |

- **1.1** — Reads `priority_genes.txt`; `OUT_TAG` names the generation
- **1.2** — → GEARS dataset. Holds the gene space and the protected 40
- **1.3** — Stratified split, installed into the GEARS dataset

> **`DATA_TAG` at step 1.2 must equal `OUT_TAG` at step 1.1**, or preprocessing reads the wrong
> generation. Override them together or not at all.

`data_prep/stamp_condition.py` is a one-off repair for an h5ad with no `condition` column; it
has no wrapper.

### 2 · Measured-screen readouts

Independent of the above, and of each other.

| Submit | Runs | Env |
|:---|:---|:---|
| `filter/submit_filter_exhaustion_cells.sh` | `exhaustion/filter_exhaustion_cells.py` | `pertpy_env` |
| `analysis/submit_exhaustion_fraction.sh` | `exhaustion/exhaustion_fraction_by_perturbation.py` | `pertpy_env` |
| `analysis/submit_screen_figures.sh` | `exhaustion/plot_by_condition.py` | `non_scgpt` |
| `analysis/submit_screen_figures.sh` | `aucell/aucell_rank_perturbations.py` | `non_scgpt` |
| `analysis/submit_screen_figures.sh` | `analysis/plot_transfer_slide.py` | `non_scgpt` |

- **filter/submit_filter_exhaustion_cells.sh** — → the ≥ *k* exhaustion-panel cell subset
- **analysis/submit_exhaustion_fraction.sh** — Per-perturbation fractions vs the non-targeting baseline
- **analysis/submit_screen_figures.sh** — Figures — after the two above
- **analysis/submit_screen_figures.sh** — AUCell ranking of the screen's own perturbations
- **analysis/submit_screen_figures.sh** — Needs an scGPT transfer table

## data_prep/

| file | what it does |
|---|---|
| `filter_cd4_perturb_arms.py` | the arm-aware filter: a curated priority arm alongside a stratified-random background, with separate gates for each. Builds every tagged generation — `v2`, `v3` and `v3pub` |
| `priority_genes.txt` | the curated knockout targets for the priority arm, grouped by signature and subgroup. Read by both scripts here; `make_split_stratified.py` stratifies on the subgroups |
| `preprocess_cd4_perturb.py` | filtered h5ad → GEARS dataset. Holds the gene space: HVG ∪ perturbed ∪ the 72 protected readouts in `protected_readouts.txt`. `DATA_TAG` selects the generation and is threaded through every output path |
| `make_split_stratified.py` | stratified train/val/test split, written in the form GEARS installs |
| `stamp_condition.py` | adds a categorical `condition` column to an existing h5ad in place, which `pie prep` needs as its context column |

## exhaustion/

| script | what it does |
|---|---|
| `filter_exhaustion_cells.py` | scans the 12 `assigned_guide` files and filters to cells detecting at least *k* of the exhaustion panel; reports the full *k* distribution |
| `exhaustion_fraction_by_perturbation.py` | per-perturbation fraction of exhaustion-high cells against the non-targeting baseline |
| `plot_by_condition.py` | figures and tables for the condition split (Stim8hr vs Stim48hr) |

## aucell/

| script | what it does |
|---|---|
| `aucell_rank_perturbations.py` | ranks screen perturbations by their measured effect on the AUCell exhaustion score |

## analysis/

| script | what it does |
|---|---|
| `plot_transfer_slide.py` | slide figure: where a prediction lands on the expression scale, against the screen control and the real LUAD value |
