# PIE pipeline — start to finish

Every script that runs, in order, for the CD4 perturbation screen (`cd4_perturb`).
Shell paths are relative to `$PROJECT_ROOT`; the **Does the work**
column is relative to `scripts/`.

PIE consumes **raw counts at full gene width** and does its own filtering, normalisation and
differential expression. It is *not* fed the scGPT preprocessing output — see
`PIE eats filter output` in project memory.

---

## Stage overview

| # | Stage | Submit script (`scripts/shell_scripts/`) | Does the work | Output |
|---|---|---|---|---|
| 0 | Download assets | `pie/submit_download_pie_assets.sh` | `hf download` | `models/pie/`, `data/pie_data/sources/` |
| 1 | Filter | `filter/submit_filter_cd4_perturb.sh` × 3 | `pie_scripts/data_prep/filter_cd4_perturb.py` | `data/cd4_perturb_data/<cond>_selected_perts_pie.h5ad`; `OUT_TAG=_pie_wide` builds STATE's input instead |
| 2 | Process | `pie/submit_pie_pipeline.sh` (`STAGE=process`) | `pie process` | `<ds>/{filtered,expression,de}/` |
| 2a | **Sort** | *(none — run directly)* | `pie_scripts/data_prep/sort_pie_expression.py` | `<ds>_sorted/expression/` |
| 2b | Prep | `pie/submit_pie_prep_cpu.sh` | `build_gene_axis.py`, `pie prep` | `<ds>/preprocessed/cd4_perturb/` |
| 3 | Split | *(run directly)* | `pie_scripts/data_prep/make_split_from_state.py` | `data/pie_data/<ds>/splits_shared/{train,val}.json` |
| 4 | Train | `pie/submit_pie_train.sh` | `pie train` | `results/cd4_perturb/pie/<NAME>/` |
| 5 | Evaluate | `pie/submit_pie_eval.sh` | `pie eval` | `<run>/eval/val_heldout/` |
| 6 | LUAD transfer | `pie/submit_pie_infer_luad.sh` | `pie infer` | `<run>/infer/luad_zeroshot.parquet` |
| 7 | Analysis | *(none — run by hand)* | `pie_scripts/{panel,luad,analysis}/*.py` | `results/cd4_perturb/analysis/{pie,plots/pie}/` |
| 8 | Panels + AUCell ranking | `pie/submit_luad_split_context.sh`, `submit_pie_aucell_pseudobulk.sh`, `submit_pie_pb_figures.sh` | `luad/{de_test_panel,build_panels_pseudobulk,solve_maxrank,luad_aucell_rank}.py`, `analysis/{plot_luad_top50,top_agreement}.py` | `analysis/pie/luad_<run>/pb_*`, `top50_pb*`, `agreement_heatmaps_pseudobulk.png` |

`<ds>` is the dataset root. The runs that produced the current results used
**`cd4_perturb_v2`** (passed via `OUT=`); the script's default is `cd4_perturb`.

**`cd4_perturb_wide`** (built 2026-12-06) is the retrain dataset: the tier caps lifted,
both quality gates kept. 13,836 (context,pert) rows / 5,537 union perturbations vs v2's
8,143 / 4,547 — and perturbations measured in **all three** contexts went 1,042 → 3,626,
which is the gain that matters for a context-dependent model. Build it with:

```bash
# stage 1, per condition
OUT_TAG=_pie_wide N_MED=100000 N_LOW=100000 \
  sbatch scripts/shell_scripts/filter/submit_filter_cd4_perturb.sh <cond>
# stage 2 (GPU, de is CUDA-only), then 2b (CPU, 7-day limit)
OUT=$ROOT/data/pie_data/cd4_perturb_wide \
  IN_GLOB="$ROOT/data/cd4_perturb_data/*_selected_perts_pie_wide.h5ad" \
  STAGE=process sbatch --mem=990G scripts/shell_scripts/pie/submit_pie_pipeline.sh
OUT=$ROOT/data/pie_data/cd4_perturb_wide \
  sbatch --mem=500G scripts/shell_scripts/pie/submit_pie_prep_cpu.sh
```

Measured at wide size: filter 47–61 min/condition (peak 170 GB), `pie process` **1:05 and
peak 701 GB** — it is the memory hog, not prep — `pie prep` **17.5 min sorted** (~31 h unsorted).

---

## 0. One-time asset download

```bash
sbatch scripts/shell_scripts/pie/submit_download_pie_assets.sh
```

Pulls the pretrained checkpoint `arcinstitute/PIE_replogle_xdataset` (~0.97 GB) into
`models/pie/`, and ten gene-level knowledge sources (~750 MB, pinned to revision
`fb624a51`) into `data/pie_data/sources/`: `esm2`, `string_space`,
`depmap_gene_effect`, `perturbation_text`, `gene_text`, `context_text`, `smiles`,
`l1000_tas`, `prism_secondary`, `jump_morphology`.

**`ncbi_text` is downloaded separately, on purpose.** `PIE_sources` is 44 GB, of which
43 GB is `ncbi_text/embeddings.npy` alone, so the loop above skips it. It *is* listed in
`data.source_dirs` at train time and is required by `pie infer`, so it has to exist before
stages 4–6. It is currently present (41 GB). To fetch it on a fresh machine:

```bash
envs/pie_conda/bin/hf download arcinstitute/PIE_sources --repo-type dataset \
  --revision fb624a5158a7f37dfa13a015cdacadb985549d26 \
  --include 'ncbi_text/*' --local-dir data/pie_data/sources
```

Refuses to run if either target directory is non-empty.

## 1. Filter — once per condition

```bash
sbatch scripts/shell_scripts/filter/submit_filter_cd4_perturb.sh rest
sbatch scripts/shell_scripts/filter/submit_filter_cd4_perturb.sh stim8hr
sbatch scripts/shell_scripts/filter/submit_filter_cd4_perturb.sh stim48hr
```

Runs `pie_scripts/data_prep/filter_cd4_perturb.py` (env-driven, no CLI args) and writes
`data/cd4_perturb_data/<cond>_selected_perts_pie.h5ad`. Refuses to overwrite.

This is the **PIE-only** filter — a fork of the scGPT `filter_cd4_perturb.py` with three
gates removed, because `pie process` applies its own knockdown filter and cell floor:

| Env var | Default | Note |
|---|---|---|
| `N_HIGH` / `N_MED` / `N_LOW` | `100000` / `1500` / `400` | tier caps; deliberately loose vs scGPT |
| `NTC_CAP` | `20000` | control cells per donor |
| `MAX_CELLS_PER_PERT` | `500` | a **ceiling**, not a minimum |
| `DROP_PERTS` | `ZZEF1` | a fill value, 1.3M cells under one label |
| `DROP_GENES` | `PuroR` | non-human transgene; **must** leave the gene axis or `pie prep` dies in `gene_query_text` |
| `REG_GENES` | `LAG3,PDCD1,CTLA4,HAVCR2,TIGIT,TOX,LAYN,CXCL13` | forced-in regulators |

## 2. Process + prep

```bash
OUT=$ROOT/data/pie_data/cd4_perturb_v2 \
  sbatch scripts/shell_scripts/pie/submit_pie_pipeline.sh
```

Three things in one GPU job. `STAGE=process` or `STAGE=prep` runs only part;
it skips `process` automatically if `$OUT/de/*.parquet` already exist.

**2a. `pie process`** over all three condition h5ads at once:
- `filter`: `residual_expression=0.30` (≥70 % knockdown), `cell_residual_expression=0.50`,
  `min_cells=30`, on **raw counts**. `filter.var_gene_name=null` — gene names are the var
  *index*, not a column; naming a column raises `KeyError`.
- `normalize`: CP10k (`target_sum=10000`)
- `de`: `groupby=perturbed_gene_name`, `reference=NTC`, `context_column=condition`,
  `filter_gene_min_cpm_cell=5.0`, `device=cuda` — **DE requires a GPU**.

**2b. `build_gene_axis.py`** → `$OUT/gene_axis.txt`, only if absent. The DE-tested genes
∪ a protected panel, so the exhaustion panel genes survive into the vocabulary.

**2c. `pie prep`** `name=cd4_perturb`, `label_format=pie_process`, `genes=$AXIS`,
`obs.context_col=condition`, `obs.pert_col=perturbed_gene_name`, `control_label=NTC`
→ `$OUT/preprocessed/cd4_perturb/` (`meta.json`, `delta_p.npy`, `fdr.npy`, `tested.npy`,
`lfc_true.npy`, `fold_changes.npy`, `ctrl_means.npy`, `ctx_ids.npy`, `pert_ids.npy`).

**Sort the expression h5ads first — prep is I/O bound, not compute bound.** `pie process`
writes donor-major files, so grouping by `(condition, perturbed_gene_name)` cost **541–564
seeks per group** and prep took ~31 h at wide size (rest alone 14 h 19 m). Run
`pie_scripts/data_prep/sort_pie_expression.py` (under **pie_conda** — anndata 0.10.8 cannot
read the nullable-string index) into a parallel dataset root, and the whole of prep drops to
**17.5 min**: 4–6 min per file to sort, then rest 3 m 36 s / stim48hr 7 m 51 s / stim8hr
~5 m. Symlink `de/*.parquet` and `gene_axis.txt` back to the unsorted root with **absolute**
paths. Same pathology and same fix as STATE training.

Unsorted, budget ~19 h at v2 size and ~31 h at wide; cost scales with **(context, pert) row
count**, because `pseudobulk_h5ad` does one read per group at ~2.5 MB/s.

**Run prep on `scu-cpu`, not `scu-gpu`.** Only `pie process`'s `de` stage needs CUDA, and
`scu-gpu` caps at 48 h — no margin for an unsorted run. `scu-cpu` allows **7 days** at
768 GB. That is what `submit_pie_prep_cpu.sh` is for.

## 3. Splits

The reported run trains on `splits_shared`: a **per-context** 70/15/15 split inherited from
STATE, so PIE and STATE hold out the same (context, perturbation) pairs and the two models
are directly comparable. Not auto-generated -- stage 4 fails if it is missing.

```bash
envs/pie_conda/bin/python scripts/pie_scripts/data_prep/make_split_from_state.py \
  --preprocessed <prep dir> --out-dir <ds>/splits_shared \
  --state-toml $PROJECT_ROOT/data/state_data/cd4_perturb_wide_cs_hvg/cd4_perturb_wide_fs701515.toml
```

9,684 train rows / 2,076 val rows over 3 contexts, with **zero** perturbation overlap
between contexts. The script's own `--out-dir` default writes `splits_fs701515`, a different
draw -- pass the path explicitly.

## 4. Train

```bash
NAME=cd4_perturb_shared_lr1e4_30k LR=1.0e-4 MAX_STEPS=30000 \
  PP=$ROOT/data/pie_data/cd4_perturb_wide_sorted/preprocessed/cd4_perturb \
  SPLIT=$ROOT/data/pie_data/cd4_perturb_wide_sorted/splits_shared \
  sbatch scripts/shell_scripts/pie/submit_pie_train.sh
```

**30,000 steps, not 10,000.** 18 of 18 test comparisons improve monotonically
15k < 20k < 30k (auprc 0.3775, direction 0.888 at 30k); the curve flattens after ~26.5k.
`lift_allgenes` is the single metric that declines (-0.015) -- a real dp-vs-lfc trade, not
noise.

`pie train` with `seed=42`, `batch_size=16`, the ten knowledge sources, and
`data.gene_text_dir`. Writes `results/cd4_perturb/pie/<NAME>/`:
`best_auprc.ckpt`, `last.ckpt`, `config.yaml`, `data_stats.json`.

**All three `PIE_*` env roots are mandatory** (`PIE_DATA_ROOT`, `PIE_RUNS_ROOT`,
`PIE_CACHE_DIR`) — `pie.utils.ENV_ROOTS` aborts in seconds otherwise.

Checkpoint selection monitors `val/binary_auprc`; **use `best_auprc`, not `last`** — the
best checkpoint lands mid-run (step 5,400–8,000 of 10,000).

## 5. Evaluate

```bash
NAME=cd4_perturb_lr2e4 CKPT=best_auprc ROW_SET=val_heldout \
  SPLIT=$ROOT/data/pie_data/cd4_perturb_v2/splits/val.json \
  sbatch scripts/shell_scripts/pie/submit_pie_eval.sh
```

→ `<run>/eval/val_heldout/`: `metrics_<ckpt>.csv` (per context + pooled),
`granular_<ckpt>.csv` (per perturbation), `predictions_<ckpt>.parquet`.

## 6. LUAD zero-shot transfer

LUAD is observational — no perturbations — so transfer works by giving PIE a new
**context** and asking for every perturbation it knows. Context reaches the model only
through `ctrl_means`; there is no learned per-context embedding.

```bash
# 6a. build the context h5ad (every cell labelled NTC)
envs/pie_conda/bin/python scripts/pie_scripts/luad/build_luad_context.py \
  --out data/pie_data/luad_context/cd4_luad_contexts.h5ad \
  --gene-axis data/pie_data/cd4_perturb_v2/gene_axis.txt

# 6b. controls-only prep  >>> NOT SCRIPTED — run by hand <<<
envs/pie_conda/bin/pie prep name=cd4_luad controls_only=true \
  h5ad=data/pie_data/luad_context/cd4_luad_contexts.h5ad \
  output_dir=data/pie_data/luad_context/preprocessed/cd4_luad \
  genes=data/pie_data/cd4_perturb_v2/gene_axis.txt

# 6c. query + infer (make_luad_query.py runs automatically if the query is missing)
NAME=cd4_perturb_lr2e4 sbatch scripts/shell_scripts/pie/submit_pie_infer_luad.sh
```

`pie infer` is passed **both** preprocessed dirs (`[MODEL_PP, LUAD_PP]`) and writes
`<run>/infer/luad_zeroshot.parquet`.

## 7. Analysis — no submit scripts, run directly

| Script | Question |
|---|---|
| `analysis/collect_pie_metrics.py` | lr sweep table; reads the best score out of each ckpt's callback **without loading the weights** |
| `analysis/baseline_comparison.py` | does PIE beat a **perturbation-blind** predictor? (imports pie's own AP function) |
| `analysis/delta_baselines.py` | `--model pie\|scgpt` — model vs the **mean training effect**: all genes, top-20 DE (GEARS recipe), and for PIE also its native `delta_p` space + RMSE |
| `analysis/plot_pie_metrics.py` | all 5 figures + tables; derives the AUPRC chance rate from the labels |
| `panel/panel_eval.py` | does PIE predict exhaustion-panel responses on held-out perturbations? |
| `panel/panel_rank_eval.py` | rank-based panel scoring; AUCell at the standard maxRank is underpowered on pseudobulk |
| `panel/panel_per_gene.py` | per-panel-gene predictability vs expression-matched peers |
| `luad/luad_transfer_eval.py` | context sensitivity, self-knockdown, exhaustion axis |

Outputs go to `results/cd4_perturb/analysis/pie/` (tables) and
`results/cd4_perturb/analysis/plots/pie/` (figures).

Run order — the two baseline scripts must come **before** the plotter, which only reads
their CSVs. They need `pie_conda` (`baseline_comparison.py` imports
`pie.metrics._binary_average_precision`; both need `pyarrow`):

```bash
envs/pie_conda/bin/python  scripts/pie_scripts/analysis/baseline_comparison.py       # ~4 min
envs/pie_conda/bin/python  scripts/pie_scripts/analysis/delta_baselines.py --model pie    # ~4 min
envs/pie_conda/bin/python  scripts/pie_scripts/analysis/delta_baselines.py --model scgpt  # ~2 min
envs/non_scgpt/bin/python3 scripts/pie_scripts/analysis/collect_pie_metrics.py       # seconds
envs/non_scgpt/bin/python3 scripts/pie_scripts/analysis/plot_pie_metrics.py
```

**Always report PIE against these baselines, not against chance.** Chance says 2.9x; the
perturbation-blind gene-marginal baseline says 1.07x, and the mean training effect beats
PIE outright on `delta_p` (closer to truth on 98% of held-out rows).

---

## 8. Panels and the AUCell ranking

The reported LUAD ranking. Four steps, each with a decision that changes the answer:

1. **Contexts.** `luad/build_luad_context.py` builds `luad_context`; `submit_luad_split_context.sh`
   rebuilds it with Pre-exh as its *own* context (`luad_context_split`) instead of pooled into
   Exh. `luad/add_pooled_context.py` appends the pooled Exh+Pre-exh context, giving three.
2. **Panels.** `luad/de_test_panel.py` runs the DE and the volcanoes; `luad/build_panels_pseudobulk.py`
   writes `data/panels/grid_pseudobulk/`. DE is on **donor-level pseudobulk with a paired test
   across patients**, not cell-level -- a cell-level Wilcoxon over 23,727 cells from 37 patients
   is pseudoreplicated. Genes are filtered at FDR<0.05 then ranked on **mean log1p difference**,
   which recovers 18/25 of the published reference panel against 12/25 for log2FC (which picks
   unexpressed genes) and 10/25 for FDR (which picks housekeeping). The cell-level panels from
   `luad/build_panel_grid.py` overlap these only 17/25.
3. **Threshold.** `luad/solve_maxrank.py` bisects for the maxRank where control AUCell = 0.50,
   writing `data/panels/maxrank_pseudobulk_ctrlauc50.json`. Not optional: at the 5% default
   (mr=1464 of 14,643) control AUCell is 0.87-0.92, the panel genes are pinned at the ceiling
   and every panel *fails* its null. `A(m)` is monotone in `m` and depends only on the control
   profile and the panel, so the threshold is fixed before any result is seen.
4. **Score and render.** `submit_pie_aucell_pseudobulk.sh` runs `luad/luad_aucell_rank.py` in both
   modes -- `solved` (essential/TCR perturbations excluded) and `unfiltered` -- then
   `submit_pie_pb_figures.sh` renders the top-50 tables with `analysis/plot_luad_top50.py` and the
   agreement heatmaps with `analysis/top_agreement.py`.

**Read the result honestly.** Against the curated direction table the ranking separates
*required* genes from *brakes*, not exhaustion: on exh25/Exh the favourable (brake) genes sit at
median rank 3,736 while the required ones sit at 171, inverted in all 9 configurations. Every
unfavourable gene in that table is class `required`, so the comparison is confounded by
construction. Compare panel scores to the **expression-matched null**, never to zero.

---

## Not on the main path

- **`data_prep/drop_genes_from_preprocessed.py`** was a post-hoc repair for `PuroR`
  reaching the gene axis. Now prevented at source by `DROP_GENES` in stage 1; keep it
  only for repairing an already-built preprocessed dir.

## Gotchas

- `prepare_de` needs CUDA. `de.device=auto` on a CPU node raises.
- Every stage refuses to overwrite; pass `OVERWRITE=1` deliberately.
- `atomic_dir` means the first writer wins, so concurrent evidence-cache builds are safe.
- **No per-step training curves exist.** PIE configures no CSV logger and Lightning
  overwrites its progress bar, so a job log keeps only its final line. Enable a logger
  before a run if you want loss-vs-step.
- Perturbations enter via knowledge sources, not a learned per-perturbation embedding —
  which is why PIE can score perturbations held out of training at all (unlike STATE's
  one-hot).
