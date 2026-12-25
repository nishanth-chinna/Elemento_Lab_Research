# STATE pipeline — start to finish

Arc Institute STATE on the CD4 perturbation screen. Shell paths are relative to
`$PROJECT_ROOT`; the **Script** column below is relative to
`scripts/`.

STATE consumes **log-normalised expression at a fixed gene list**, with three obs columns
renamed for `cell_load`. It does **not** use GEARS — that is scGPT's data structure — and it
does not use `pie prep`.

---

## Script layout

`state_scripts/` is grouped by pipeline stage:

| folder | stage | contents |
|---|---|---|
| `data_prep/` | 2-5b, 9 | `build_state_wide.py`, `make_cellsplit_state_wide.py`, `sort_state_h5ad.py`, `add_xhvg_state.py`, `make_fewshot_toml.py`, `build_pert_features.py` |
| `luad/` | 7, readout | `build_luad_xhvg.py`, `build_luad_state_query.py`, `state_predict_cd4_perturb.py`, `scoring.py`, `state_luad_to_aucell.py` |
| `analysis/` | 8 | `celleval_arc_protocol.py`, `blind_baseline.py`, `plot_state_val_curves.py` |

Two import clusters fix part of this grouping and must not be split:
`make_cellsplit_state_wide.py` and `sort_state_h5ad.py` both import from `build_state_wide.py`,
and `build_luad_state_query.py` loads `state_predict_cd4_perturb.py` by path at runtime while
that script imports `scoring.py`.

## Stage overview

| # | Stage | Script | Output |
|---|---|---|---|
| 1 | Filter | *(reused)* `pie_scripts/data_prep/filter_cd4_perturb.py` | `data/cd4_perturb_data/<cond>_selected_perts_pie_wide.h5ad` |
| 2 | Gene list | `state_scripts/data_prep/build_state_wide.py --stage genes` | `data/state_data/cd4_perturb_wide_gene_list.txt` |
| 3 | Build | `state_scripts/data_prep/build_state_wide.py --stage build` | `data/state_data/cd4_perturb_wide_<cond>/` |
| 4 | Cell split | `state_scripts/data_prep/make_cellsplit_state_wide.py --stage split` | `data/state_data/cd4_perturb_wide_cs/{train,val,test}/` |
| 5 | TOML | `make_cellsplit_state_wide.py --stage toml` | `.../cd4_perturb_wide_cs.toml` |
| 5b | **Sort** | `state_scripts/data_prep/sort_state_h5ad.py` | `.../cd4_perturb_wide_cs_sorted/` |
| 5c | X_hvg | `state_scripts/data_prep/add_xhvg_state.py` (`--stage hvg`, then `build`) | `.../cd4_perturb_wide_cs_hvg/` — the dir training reads |
| 6 | Train | `shell_scripts/state/submit_state_wide.sh train` | `results/cd4_perturb/state/<RUN_NAME>/` |
| 7 | Predict | `shell_scripts/state/submit_state_wide.sh predict` | `<run>/<name>/` predictions |
| 8 | Evaluate | `shell_scripts/analysis/submit_celleval_baseline.sh` | cell-eval tables |

## 0. Environment

`envs/state_conda` is the default and the only one that can warm-start from the released
checkpoints. It pins **`transformers<5`** (transformers 5's `validate_architecture` refuses
the checkpoints' 328-dim / 12-head config) and **`pandas<3`** (pandas 3's nullable `str`
dtype makes anndata write `obs/_index` as an h5 *group*, which `cell_load` cannot read).

`envs/state_env` has transformers 5.15.0 / pandas 3.0.5 and **cannot** warm-start. It is
kept but is not the default. STATE needs torch>=2.7 / numpy>=2.2 while `scgpt_conda` is
pinned at torch 2.1.2 / numpy 1.26.4, which is why it has its own environment at all.

## 1. Filter — reused, not re-run

STATE reads a raw-count filter output, `<cond>_selected_perts_pie_wide.h5ad` (3.4-3.6 M cells
x 18,129 genes, raw integer counts, `condition` + `donor` obs columns). No STATE script runs
the filter; there is one filter and it lives in `pie_scripts/data_prep/`.

**The `_pie_wide` files are not the wrapper's default output.** The same script and wrapper
produce two different datasets, and only the first is the shipped default:

| tag | tier caps | perturbations | cells (rest) | used by |
|---|---|---|---|---|
| `_pie` | `N_MED=1500 N_LOW=400` | 3,453 | 1,979,499 | PIE |
| `_pie_wide` | `N_MED=100000 N_LOW=100000` | 5,746 | 3,376,502 | **STATE** |

Lifting the medium/low tier caps is the whole difference -- it is what takes the dataset from
3,453 to 5,746 perturbations. To rebuild STATE's input:

```bash
for c in rest stim8hr stim48hr; do
  OUT_TAG=_pie_wide N_MED=100000 N_LOW=100000 \
    sbatch -J f-wide-$c scripts/shell_scripts/filter/submit_filter_cd4_perturb.sh $c
done
```

`N_HIGH=100000` and `NTC_CAP=20000` are the wrapper defaults and need no override. See
`pipelines/pie.md` stage 1 for what the filter itself does.

## 2. Gene list — once, for all conditions

```bash
sbatch -p scu-cpu --mem=300G -t 8:00:00 -c 8 --wrap \
  "<conda activate scgpt_conda>; python -u scripts/state_scripts/data_prep/build_state_wide.py --stage genes"
```

Subsamples ~250k cells per condition, pools them, picks `--num-hvgs` (default 5,000) HVGs
with `batch_key=cond`, then **forces in every perturbed gene and the PUB39 panel**.

**All conditions must share one gene list.** `cell_load` pools `all_perts`,
`all_celltypes` and `all_batches` across every dataset in `[datasets]`
(`perturbation_dataloader.py:499-539`); three independently-chosen gene spaces cannot be
reconciled.

Measured: **14 min, 70 GB peak** → 5,000 HVG + 5,357 forced = **10,357 genes**, PUB39 35/35.
(That is the earlier PUB39-only axis. The current axis is 10,346 genes on the shared
72-gene protected list — see [section 9](#9-protected-axis-rebuild-current). Numbers
below that quote 10,357 describe the earlier build.)

The forced set is not a formality: **5,357 of the 5,537 perturbed genes are absent from the
top-5,000 HVGs**, so a plain `--num_hvgs 5000` run would leave almost every knockdown target
out of the output space and make self-knockdown unverifiable.

## 3. Build — one job per condition

```bash
for c in rest stim8hr stim48hr; do
  sbatch -p scu-cpu --mem=500G -t 1-00:00:00 -c 8 --wrap \
    "<conda activate scgpt_conda>; python -u scripts/state_scripts/data_prep/build_state_wide.py --stage build --condition $c"
done
```

Per condition: obs mapping → `normalize_total(1e4)` → `log1p` → subset to the gene list →
write. Normalisation happens on the **full 18,129-gene space before subsetting**, or library
size is computed from the kept genes and the CP10k scaling is wrong.

obs mapping for `cell_load`:

| source | → | role |
|---|---|---|
| `perturbed_gene_name` (`NTC` → `non-targeting`) | `gene` | `pert_col` |
| the culture condition | `cell_type` | `cell_type_key` |
| `donor` | `gem_group` | `batch_col` |

**`cell_type` carries the culture condition, not a constant.** The legacy scGPT route
hardcoded `'CD4_Tcell'` (`preprocess_cd4_perturb.py:168`), so every prior STATE run on this
project had a single cell-type value, the context embedding was constant, and cellular
context generalisation — the thing STATE exists for — was untestable by construction.

Measured: **9–12 min, 392–484 GB peak** per condition.

| condition | cells | genes | perturbations |
|---|---|---|---|
| rest | 3,376,502 | 10,357 | 5,745 |
| stim8hr | 3,460,306 | 10,357 | 6,164 |
| stim48hr | 3,629,522 | 10,357 | 6,189 |
| **total** | **10,466,330** | | union 6,892; **5,132 in all three** |

## 4–5. Cell-level split and TOML

```bash
for c in rest stim8hr stim48hr; do
  sbatch -p scu-cpu --mem=500G -t 1-00:00:00 -c 8 --wrap \
    "<conda activate scgpt_conda>; python -u scripts/state_scripts/data_prep/make_cellsplit_state_wide.py --stage split --condition $c"
done
envs/scgpt_conda/bin/python scripts/state_scripts/data_prep/make_cellsplit_state_wide.py --stage toml
```

Every perturbation, donor and context appears in train/val/test; the held-out axis is
**cells**. Stratified on (perturbation x gem_group) so no one-hot column or batch embedding
is left at init. Measured: **6–7 min, 319–389 GB** per condition; 80/10/10 =
8,373,522 / 1,046,404 / 1,046,404 cells, **0 perturbations absent from any split**.

`cell_load` has **no obs-column cell split** — it assigns per perturbation (`fewshot`) or
per cell type (`zeroshot`), and `_split_fewshot_celltype` is strictly exclusive
(`train_mask = ~(val_mask | test_mask)`). So the split must be three datasets over disjoint
CELL subsets, declared through the `zeroshot` branch with the **same cell-type strings in
all three** — which keeps every context embedding training normally. Do not invent fake
cell types per split; that leaves the test context's embedding at random init.

**What this does and does not measure.** It is a *known perturbation, unseen target cells*
evaluation. It is **not** a held-out-perturbation test and **not** a context holdout. Label
it that way in any writeup.

## 5b. Sort — not optional

```bash
for c in rest stim8hr stim48hr; do
  for sp in train val test; do
    python scripts/state_scripts/data_prep/sort_state_h5ad.py \
      --h5ad data/state_data/cd4_perturb_wide_cs/$sp/cd4_perturb_wide_cs_${sp}_$c.h5ad \
      --out  data/state_data/cd4_perturb_wide_cs_sorted/$sp/cd4_perturb_wide_cs_sorted_${sp}_$c.h5ad
  done
done
envs/scgpt_conda/bin/python scripts/state_scripts/data_prep/make_cellsplit_state_wide.py \
  --stage toml --out-name cd4_perturb_wide_cs_sorted
```

Sorts by `(cell_type, pert)` so each group is one contiguous run, enabling
`use_consecutive_loading`. 19–44 min per condition, peak 295–362 GB, 3 jobs in parallel.

**This is the difference between a 6-hour run and a 143-hour one.** The split files come out
donor-major with perturbations scattered — **469.7 contiguous runs per perturbation group**
— so every 512-cell set was ~512 random Lustre reads, each pulling a ~1 MB stripe to use
~36 KB. Measured 16 s/step unsorted vs **0.84 s/step sorted**.

Do not reach for more memory or cores instead. Both were tried: `--mem` 900 G fixed a real
OOM but not the speed, and `-c 48` made it *worse* (46 workers → 32-min startup, zero steps,
each worker building its own metadata cache). 12 cores / 400 G is correct.

## 6. Train

```bash
sbatch scripts/shell_scripts/state/submit_state_wide.sh train 1e-4
# smoke first:
MAX_STEPS=200 VAL_FREQ=100 RUN_SUFFIX=_SMOKE \
  sbatch -J state-wide-smoke -t 4:00:00 scripts/shell_scripts/state/submit_state_wide.sh train 1e-4
```

`MAX_STEPS=25000`, `BATCH_SIZE=16`, `VAL_FREQ=1000`, `VAL_SUBSAMPLE=0.05`,
`CONSECUTIVE=true`, `DS_NAME=cd4_perturb_wide_cs_sorted`. Writes
`results/cd4_perturb/state/<RUN_NAME>/` with `checkpoints/{best,last,final}.ckpt`,
`config.yaml`, `version_0/metrics.csv`.

`RUN_NAME` is the whole layout: runs sit one level under `state/`, named `<split>` for a
model and `<split>_<arm>` for a baseline (`shared`, `shared_perturb_mean`,
`shared_celltypemean`). `state tx train` writes `output_dir/name/`, so `output_dir` is the
`state/` directory itself -- this is what removed the old `state_<long>/<long>/` double
nesting. There is no `models/` or `baselines/` grouping: with a handful of runs the name
already says which is which.

Measured: **25,000 steps in 5 h 57 min**, 16 epochs, peak RSS 159 GB, best val_loss 0.95148
at step 23,999. **val_loss plateaus by step ~5,000** (0.96586) — the remaining 20,000 steps
buy 1.1%, so ~8,000 would land within ~1% for a third of the compute.

`VAL_SUBSAMPLE` is required, not a nicety: the 10% val split is 1.05M cells and one full
pass measured **78 minutes**, which at `VAL_FREQ=1000` would be ~32 h of validation alone.

`best.ckpt` is the minimum-`val_loss` checkpoint (`ModelCheckpoint`, mode=min,
save_top_k=1). **arc-state has no EarlyStopping**, so training always runs to `max_steps`
and `best.ckpt` is the only convergence selection available.

## 7. Predict

```bash
sbatch scripts/shell_scripts/state/submit_state_wide.sh predict 1e-4
```

Writes `<run>/<name>/eval_best.ckpt/adata_{pred,real}.h5ad` (43.5 GB each at 10,357 genes)
in ~45 min, then runs cell-eval internally: **~10.5 h**, 7.1 s per perturbation over 5,746.
The h5ads persist, so metrics can be recomputed without re-predicting.

Gene space matters here. DE cost scales with genes x cells, so PIE's 15,054-gene axis would
cost ~15 h rather than ~10.5 h — which is why STATE stays at 10,357. See the gene-space note
in project memory for the overlaps (PIE∩STATE 9,256; all three models 3,436).

## 8. Evaluate

`state tx predict` computes **no** metrics with `--predict-only`, and its internal evaluator
hardcodes `skip_metrics=["pearson_edistance", "clustering_agreement"]`
(`_cli/_tx/_predict.py` ~l.617, ~l.852), so its table has two fewer columns than anything
`cell-eval run` produces — `cell-eval score` aborts on the mismatch. Take **all** metrics
from `submit_celleval_baseline.sh`, which runs `cell-eval run --profile full` on both the
prediction and the baseline so the diff is valid.

Always pass `--ceiling`: `de_sig_genes_recall` and `de_spearman_lfc_sig` are gameable — a
control-only baseline beats the real-data ceiling on both.

---

## Baselines ship with STATE

`state/configs/model/` includes `celltypemean`, `context_mean`, `perturb_mean`,
`globalsimplesum` and `pseudobulk`. Use these as the comparators rather than chance; swap
with `model=<name>` on the train command.

## The legacy route, and why it is not used

An earlier route adapted the **scGPT-preprocessed** h5ad (HVG 5,000 + priority genes → GEARS
build) and copied the GEARS perturbation split into the TOML, so that STATE and scGPT would
train on the same cells, gene space and splits. That is a comparability choice, not a
requirement, and it cost:

- the **GEARS per-cell graph build**, which STATE never reads;
- `highly_variable_genes(flavor="seurat_v3", batch_key='donor')` at full 18,129-gene width,
  which casts to float64 and **OOMed at 500 GB on all three conditions** at 3.4 M cells
  (it needs ~950 GB);
- a **perturbation** split, which STATE structurally cannot do (see gotchas);
- `cell_type` hardcoded to a constant.

The native route (stages 2-5) builds the whole dataset in **~35 min**, so the legacy script
is not kept here.

## 9. Protected-axis rebuild (current)

The earlier wide run used a gene axis of HVG + perturbed + PUB39 only -- it carried none of
REG8 and none of the 25-gene LUAD panels, so 20-22 of each 25 were missing and the AUCell
readout could not be computed on the same panels PIE uses. The rebuild widens the axis to
HVG + perturbed + the shared 72-gene protected list (PUB39 + REG8 + exh25 + preexh25 +
exh_preexh25 + treg25), read from the same `protected_readouts.txt` that scGPT and PIE read.

Measured result: **10,346 genes**, all 72 protected genes present, all four panels 25/25.
That is 11 *fewer* than the old 10,357-gene axis, not more: this build also applies
`--min-cells 3` (protected and perturbed genes exempt), which the old one did not, and the
cull outweighs the genes protection adds.

**Use the fewshot TOML, not the chain's cell-level one.** `submit_state_prot_chain.sh toml`
writes a CELL-level TOML: every perturbation appears in train, val and test, and only cells
are held out. Training against it scores the model on perturbations it has already seen
thousands of cells of, which is a much easier task -- it produced a val_loss of 0.4483 where
the perturbation-level `shared` run sat at 0.7056, a gap that was entirely the split and not
the model. Run `submit_fewshot_toml.sh` (step 1.7) and point `TOML=` at
`cd4_perturb_prot_fs.toml`.

### The protected 2x2

Four runs, one fewshot split and one gene space, crossing the two settings that differ
between `shared` and STATE's shipped defaults. `batch_col` is `gem_group`, which in this
dataset IS the donor (D1-D4), so this is really a donor-handling contrast:

| run | basal_mapping_strategy | batch_encoder | batch_size |
|---|---|---|---|
| `protected` (A) | batch | true | 8 |
| `protected_bs16` (C) | batch | true | 16 |
| `protected_arc_bs8` (D) | random | False | 8 |
| `protected_arc` (B) | random | False | 16 |

A/C are donor-controlled: controls are paired within donor and the model gets an explicit
donor embedding. B/D are donor-agnostic, which is what STATE does out of the box. A matches
`shared`; B matches STATE's `training/default.yaml` and `data/perturbation.yaml`. Each run
has its own matched `perturb_mean` and `celltypemean` baseline, because
`basal_mapping_strategy` governs which control cells a prediction is scored against.

All four are comparable to each other. **None is comparable to `shared`**, which uses a
different gene space and a smaller perturbation pool.

```bash
sbatch scripts/shell_scripts/state/submit_state_rebuild_protected.sh          # build, per condition
sbatch scripts/shell_scripts/state/submit_state_prot_chain.sh split <cond>    # then sort, then toml
sbatch scripts/shell_scripts/state/submit_state_prot_chain.sh toml
```

Everything writes to `*_prot_*` paths; `build_state_wide.py` and `make_cellsplit_state_wide.py`
both **refuse** a non-default gene list or output name without `--tag` / `--in-tag`, because the
build stage writes to a fixed path that depends only on the condition.

**Sort without `--batch-col`.** The chain's sort stage passes no batch column, so the primary
key is `(cell_type, pert)` and each group is one contiguous run -- `cell_load`'s
`use_consecutive_loading` validator requires exactly that. Passing `--batch-col donor` makes
donor the primary key, splitting every group once per donor, and the validator rejects the
file. Use `--batch-col donor` **only** for `basal_mapping_strategy=batch`
(`state/submit_sort_donor.sh`), which three of the shared-split baseline runs use.

Retrain parameters follow Arc's own: `BATCH_SIZE=16`, `VAL_FREQ=2000`, 75,000 steps.

## Readout: the same AUCell as PIE

`state_scripts/luad/state_luad_to_aucell.py` converts a STATE LUAD prediction h5ad into the inputs
`pie_scripts/luad/luad_aucell_rank.py` expects, so the two models are scored by one readout
(`state/submit_state_luad_aucell.sh`).

## Gotchas

- **STATE cannot predict perturbations held out of training.** The default one-hot makes a
  perturbation index a column of `pert_encoder.0.weight`; a held-out gene's column never
  receives a gradient. Measured on `stim8hr_v2`: column norms
  1.1309 ± 0.136 for 205 train perts vs 0.9038 ± 0.015 for 83 test perts, against 0.9058
  expected at init (Mann-Whitney p = 3e-40). The authors say so too (Cell 2026). A
  perturbation split therefore measures nothing. `PERT_FEATURES` (via
  `build_pert_features.py`) is the only way around it.
- **`cell_load` sends val/test CONTROL cells to train** ("adding all observational data to
  train", `perturbation_dataloader.py` ~l.913). Controls are shared by design.
- **The TOML `[zeroshot]` header must be one nested header per key**:
  `[zeroshot."<dataset>.<celltype>"]` or `"<dataset>.<celltype>" = "val"` inside
  `[zeroshot]`. Writing `[zeroshot]` then a quoted header on its own line is valid TOML but
  opens a **new top-level table**, `fewshot`/`zeroshot` parse empty, and every cell falls
  through to train — observed as `160371 train, 0 val, 0 test`. Silent; no error. Both split
  scripts re-parse the TOML and assert the structure.
- **`-c 12` is load-bearing.** The data module forks `num_workers=12`. With SLURM's default
  1 cpu (measured job 3705548: `AllocTRES cpu=1`) the workers contend for one core and the
  GPU idles ~97% of wall time — 8.45 s/step wall vs 0.196 s compute. CPU starvation, not a
  reason to lower `num_workers`.
- **`batch_size` is in cell SETS**, not cells: 16 sets x `cell_set_len=512` = 8,192 cells per
  step. Do **not** set 32 to "match scGPT's 32" — scGPT's 32 is 32 cells; 32 sets is 16,384
  cells through an 8-layer transformer and will OOM an 80 GB card.
- **Warm-starting needs matching dims.** `model.kwargs.init_from` shape-filters silently, so
  without `hidden_dim=328 cell_set_len=64` the entire backbone is dropped and "fine-tuning"
  becomes training from scratch.
- **`predict` path traps**: `--output-dir` must be the nested `<RUN>/<name>` dir holding
  `config.yaml` (train writes to `output_dir/name/`); `--checkpoint` resolves under
  `<output-dir>/checkpoints/` despite the help text, so pass `best.ckpt`, not
  `checkpoints/best.ckpt`.
- **anndata 0.10.8 backed subsetting is a trap.** `adata[idx]` on a backed object calls
  `to_memory()` internally (`sparse_dataset.py:451`), loading the whole matrix. Read CSR
  row-chunks through `indptr` instead (`build_state_wide.read_subsample`).
- **int32 sparse indices are impossible here.** nnz is 12.6–15.6e9, so `indptr` needs int64,
  and scipy requires `indices` and `indptr` to share a dtype. Downcasting `indices` alone
  raises `ValueError: Output dtype not compatible with inputs`.
- **`astype(str)` is a no-op on pandas `str` dtype.** The index coercion that keeps
  `obs/_index` a flat h5 dataset must be `astype(object)`. Both build scripts verify the
  written file with h5py, because the failure otherwise surfaces inside `state tx train`
  *after* the GPU is allocated.
