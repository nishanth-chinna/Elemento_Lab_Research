# state_scripts

Arc Institute's STATE on the CD4 screen. Run order and costs are in
[../pipelines/state.md](../pipelines/state.md).

STATE eats **log-normalised counts at a fixed gene list** and never uses GEARS. It reads the
same filter output as PIE.

| folder | stage |
|---|---|
| `data_prep/` | build the datasets, split them, sort them |
| `luad/` | zero-shot transfer to LUAD TILs, and the readout |
| `analysis/` | baselines, metrics, curves |

## Run order

Each step is one submit script and the code it runs. Stage labels in brackets match
[../pipelines/state.md](../pipelines/state.md).

> **How to read the Submit column.** Every step has a SLURM wrapper: run `sbatch <that path>`
> from `$PROJECT_ROOT`. Each wrapper pins its own partition, memory, time limit and conda env,
> so nothing here needs to be run by hand. Several wrappers group related scripts into one job
> — the Runs column lists them in the order they execute.
> Numbering is `section.step`, with a third level where one wrapper runs several scripts
> in sequence — those rows repeat the same wrapper path.

### 1 · Build the dataset

| # | Submit | Runs | Env |
|:---|:---|:---|:---|
| 1.1 | `filter/submit_filter_cd4_perturb.sh <cond>` | `pie_scripts/data_prep/filter_cd4_perturb.py` | `scgpt_conda` |
| 1.2.1 | `state/submit_state_rebuild_protected.sh` | `data_prep/build_state_wide.py --stage genes` | `state_conda` |
| 1.2.2 | `state/submit_state_rebuild_protected.sh` | `data_prep/build_state_wide.py --stage build` | `state_conda` |
| 1.3 | `state/submit_state_prot_chain.sh split <cond>` | `data_prep/make_cellsplit_state_wide.py --stage split` | `state_conda` |
| 1.4 | `state/submit_state_prot_chain.sh sort <split> <cond>` | `data_prep/sort_state_h5ad.py` | `state_conda` |
| 1.5 | `state/submit_state_prot_chain.sh toml` | `data_prep/make_cellsplit_state_wide.py --stage toml` | `state_conda` |
| 1.6.1 | `state/submit_xhvg.sh hvg` | `data_prep/add_xhvg_state.py --stage hvg` | `state_conda` |
| 1.6.2 | `state/submit_xhvg.sh build` | `data_prep/add_xhvg_state.py --stage build` | `state_conda` |
| 1.7 | `state/submit_fewshot_toml.sh` | `data_prep/make_fewshot_toml.py` | `state_conda` |

- **1.1** — **Not a STATE script.** `OUT_TAG=_pie_wide N_MED=100000 N_LOW=100000` builds STATE's input *(stage 1)*
- **1.2.1** — Once, shared by all conditions *(stage 2)*
- **1.2.2** — One job per condition *(stage 3)*
- **1.5** — Writes the CELL-level TOML. Superseded for training: it holds out cells, not
  perturbations, so val_loss measures a much easier task. Kept because the split stage
  that builds `train/` is shared.
- **1.7** — **The TOML training actually uses.** Fewshot: holds out PERTURBATIONS per
  context, which is the generalisation test. Point `TOML=` at this file, not at 1.5's.
- **1.3** — One job per condition *(stage 4)*
- **1.4** — Per split × condition. **Not optional** — `use_consecutive_loading` requires contiguous groups *(stage 5b)*
- **1.5** — *(stage 5)*
- **1.6.1** — Picks the HVG set once, from train *(stage 5c)*
- **1.6.2** — → `*_cs_hvg/`, the directory training reads *(stage 5c)*

> Chain steps 1.3–1.5 with `--dependency=afterok`. The TOML globs the split directories while the
> sort rewrites those files **in place**, so ordering the sort first avoids racing it — the
> TOML content is the same either way.

### 2 · Train

| # | Submit | Runs | Env |
|:---|:---|:---|:---|
| 2.1 | `state/submit_state_wide.sh train <lr>` | `state tx train` | `state_conda` |

- **2.1** — `BATCH_SIZE=16`, `VAL_FREQ=2000` *(stage 6)*

### 3 · Transfer to LUAD

| # | Submit | Runs | Env |
|:---|:---|:---|:---|
| 3.1 | `state/submit_luad_xhvg.sh` | `luad/build_luad_xhvg.py` | `state_conda` |
| 3.2 | `state/submit_luad_state_query.sh` | `luad/build_luad_state_query.py` | `state_conda` |
| 3.3 | `state/submit_state_luad.sh` | `luad/state_predict_cd4_perturb.py` | `state_conda` |
| 3.4.1 | `state/submit_state_luad_aucell.sh` | `luad/state_luad_to_aucell.py` | `state_conda` |
| 3.4.2 | `state/submit_state_luad_aucell.sh` | `pie_scripts/luad/luad_aucell_rank.py` | `state_conda` |

- **3.1** — Projects LUAD onto the frozen HVG list — never recomputed
- **3.2** — Loads step 3.3's script by path at runtime
- **3.3** — Imports `luad/scoring.py`
- **3.4.1** — Converts the prediction into AUCell inputs
- **3.4.2** — The readout PIE also uses, so the two are comparable

### 4 · Baselines and metrics

Any order, once steps 2.1 and 3.4.2 are done.

| Submit | Runs | Env |
|:---|:---|:---|
| `analysis/submit_celleval_arc.sh` | `analysis/celleval_arc_protocol.py` | `state_conda` |
| `state/submit_blind_baseline.sh` | `analysis/blind_baseline.py` | `state_conda` |
| `state/submit_state_figures.sh` | `analysis/plot_state_val_curves.py` | `non_scgpt` |

### Off the main line

Four scripts that are not part of the normal run order. Each replaces or supplements a
numbered step; none of them is a stage you would run by default.

| Submit | Runs | Env |
|:---|:---|:---|
| `state/submit_fewshot_toml.sh` | `data_prep/make_fewshot_toml.py` | `scgpt_conda` |
| `state/submit_sort_donor.sh` | `data_prep/sort_state_h5ad.py --batch-col donor` | `state_conda` |
| `state/submit_job_state_cd4_perturb.sh` | `data_prep/build_pert_features.py` | `state_conda` |
| `snapshot_ckpts.sh` | — | `state_conda` |

**`make_fewshot_toml.py` — replaces step 1.5 (the plain TOML).**
Writes a `[fewshot]` TOML in which each context holds out a *different* perturbation set,
following Arc's own protocol (`replogle_tomls/k562.toml`, `tahoe_tomls/generalization.toml`:
one `[fewshot."dataset.celltype"]` block per context with its own val/test lists, `[zeroshot]`
empty). It is the **context-transfer** test rather than a perturbation-holdout test: a
perturbation held out in stim48hr is still trained in rest and stim8hr, so its one-hot column
still receives gradient. Held-out perturbations are drawn only from those present in all three
contexts, and all three still contribute training rows, so nothing is lost for LUAD transfer.
This produced `cd4_perturb_wide_fs701515.toml`, the split PIE and STATE share — changing
`FRAC` or `SEED` breaks that comparability.

**`sort_state_h5ad.py --batch-col donor` — replaces step 1.4, for one specific config only.**
Adding `--batch-col` makes donor the *primary* sort key, so `cell_load` groups by
`(batch, cell_type, pert)`. Use it **only** with `basal_mapping_strategy=batch`, which three
of the shared-split baseline runs use (`shared_perturb_mean`, `shared_celltypemean`,
`shared_state`). With the default `random` strategy it is actively wrong: each
`(cell_type, pert)` group splits once per donor and `use_consecutive_loading` rejects the
file. Step 1.4 is the version to use.

**`build_pert_features.py` — before step 2.1, and only to change how perturbations are
represented.** STATE's default `pert_rep: onehot` makes each perturbation a learned lookup
slot indexing a column of `pert_encoder.0.weight`, so a perturbation absent from every
training batch never receives a gradient and its column stays at initialisation. Measured on
the 2,400-step stim8hr run: column norms were 1.1309 ± 0.136 for the 205 train perturbations
versus 0.9038 ± 0.015 (test) and 0.9011 ± 0.016 (val), sitting on the 0.9058 expected from an
untouched `U(-1/√312)` init — Mann-Whitney train vs test p = 3e-40. So that model's
`precision_at_N` of 0.000 on held-out perturbations is **structural, not undertraining**.
A feature matrix replaces the lookup with something shared across perturbations. Kept because
it diagnoses the limitation, but note the feature route lost to the mean-effect baseline on
held-out perturbations.

**`snapshot_ckpts.sh` — run alongside step 2.1.**
`state/tx/utils/__init__.py` hardcodes `save_top_k=1`, so a run only ever keeps
`best`/`last`/`final` no matter how many steps it takes. This copies `last.ckpt` aside every
`interval_s` tagged by `global_step`, into `<run>/_snapshots/`, so a long run leaves a
trajectory. Without it, a 100k-step run that is still collapsed tells you nothing about
whether it was improving. Launch detached, not via sbatch:

```bash
nohup state_scripts/snapshot_ckpts.sh <run_dir> [interval_s] [max_s] &
```

Defaults are a 2-hour interval and a 50-hour ceiling.

## data_prep/

| script | what it does |
|---|---|
| `build_state_wide.py` | builds the STATE datasets for the wide screen (`--stage genes`, then `--stage build` per condition), following STATE's own workflow |
| `make_cellsplit_state_wide.py` | cell-level train/val/test split keeping all three contexts (`--stage split`), then the TOML (`--stage toml`) |
| `sort_state_h5ad.py` | sorts an h5ad so each `(cell_type, perturbation)` group is one contiguous run — `use_consecutive_loading` requires it, and without it training is I/O bound |
| `add_xhvg_state.py` | adds `obsm["X_hvg"]`, matching how Arc trains |
| `make_fewshot_toml.py` | writes a `[fewshot]` TOML holding a different perturbation set out of each context; produced the split PIE and STATE share |
| `build_pert_features.py` | perturbation feature matrix, so STATE can represent perturbations unseen in training instead of a one-hot slot |

**Do not split these.** `make_cellsplit_state_wide.py` and `sort_state_h5ad.py` both import
from `build_state_wide.py`.

## luad/

| script | what it does |
|---|---|
| `build_luad_xhvg.py` | gives the LUAD h5ad an `obsm/X_hvg` matching what the model trained on |
| `build_luad_state_query.py` | replicates LUAD cells once per candidate perturbation, for `state tx infer` |
| `state_predict_cd4_perturb.py` | scores a trained model on the LUAD CD4 TILs, using the same readout as scGPT |
| `scoring.py` | model-agnostic signature scoring; imported by the script above |
| `state_luad_to_aucell.py` | converts a STATE LUAD prediction into the inputs `pie_scripts/luad/luad_aucell_rank.py` expects, so both models share one readout |

**Do not split these either.** `build_luad_state_query.py` loads `state_predict_cd4_perturb.py`
by path at runtime, and that script imports `scoring.py`.

## analysis/

| script | what it does |
|---|---|
| `celleval_arc_protocol.py` | evaluates a prediction directory exactly as Arc's own `state tx predict` does |
| `blind_baseline.py` | the no-perturbation-information rung: the average training response per context |
| `plot_state_val_curves.py` | validation curves for the shared-split runs, with the plateau marked |

## Root

`snapshot_ckpts.sh` — copies checkpoints out of a run directory.
