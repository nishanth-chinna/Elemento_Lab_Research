# Transformer-based virtual cell modeling to identify exhaustion-reversing genetic perturbations for T cells within preinvasive lung adenocarcinoma

Code for training/fine-tuning three single-cell perturbation-prediction models on a
genome-wide CRISPR screen in primary human CD4 T cells, and an attempt to transfer
their predictions to exhausted CD4 tumour-infiltrating lymphocytes in lung
adenocarcinoma (LUAD).

**No data is included.** See [CONFIG.md](CONFIG.md) for the expected layout and for
the single environment variable every script reads.

## Models compared

| model | role |
|---|---|
| **scGPT** | pretrained single-cell foundation model, can also include gene-text embeddings through scGenePT|
| **STATE** | set-level transformer conditioned on basal cells (Arc Institute) |
| **PIE** | knowledge-source model predicting per-gene differential expression (Arc Institute) |

Baselines throughout: per-perturbation mean, per-context mean, gene-marginal,
no-change, and linear.

## Layout

```
pipelines/             end-to-end run order per model, with costs and traps
cd4_perturb_scripts/   screen filtering, preprocessing, exhaustion scoring, AUCell
scgpt_scripts/         scGPT and scGenePT fine-tuning, prediction, evaluation
pie_scripts/           PIE training, LUAD transfer, panel construction, AUCell
state_scripts/         STATE datasets, LUAD transfer, Arc-protocol evaluation
shell_scripts/         SLURM submit wrappers for all of the above
```

Start with [pipelines/README.md](pipelines/README.md): it gives the stage order for
each model, which script runs at each stage, and the resource limits each one hits.
Every scripts folder also carries its own README describing its subdirectories and
what each file in them does — [cd4_perturb_scripts](cd4_perturb_scripts/README.md),
[scgpt_scripts](scgpt_scripts/README.md), [pie_scripts](pie_scripts/README.md),
[state_scripts](state_scripts/README.md), [shell_scripts](shell_scripts/README.md).

## Conda environments

Five environments, one per toolchain. **They cannot be merged**, and the installed versions
show why — `scgpt_conda` sits on torch 2.1 / numpy 1.26 for GEARS, while `arc-state` needs
torch ≥ 2.7 and numpy ≥ 2.2. So every submit wrapper names the interpreter it needs by
absolute path rather than relying on an activated shell. The Env column in each folder's
README says which one a step uses.

| env | Python | torch | numpy | anndata | pandas | wrappers |
|:------------|:-----|:-----|:-----|:------|:-----|:--|
| `scgpt_conda` | 3.11.13 | 2.1.2 | 1.26.4 | 0.10.8 | 2.3.3 | 8 |
| `pie_conda` | 3.12.16 | 2.10.0 | 2.5.4 | 0.13.4 | 3.1.1 | 21 |
| `state_conda` | 3.12.16 | 2.15.0 | 2.5.4 | 0.13.4 | 2.3.3 | 14 |
| `non_scgpt` | 3.14.2 | — | 2.3.5 | 0.12.9 | 2.3.3 | 4 |
| `pertpy_env` | 3.11.15 | — | 2.4.6 | 0.12.14 | 3.0.3 | 5 |

- `scgpt_conda` — scGPT, scGenePT and GEARS. The screen filter and preprocessing run here
  too, because the GEARS dataset build does.
- `pie_conda` — Arc Institute's `arc-pie`: `pie process / prep / train / eval / infer`, and
  everything that reads a PIE preprocessed directory.
- `state_conda` — Arc Institute's `arc-state`: `state tx train / predict`, plus `cell-eval`.
  The only env that can warm-start from the released checkpoint.
- `non_scgpt` — plotting and metric collection only. No model code, so it tracks current
  matplotlib and pandas instead of a model's pins.
- `pertpy_env` — scanpy/pertpy, for the measured-screen readouts and the donor-pseudobulk DE.

The counts sum to more than the number of wrappers because one spans two envs:
`pie/submit_pie_pb_figures.sh` renders both figure sets under `pertpy_env` and calls
`pie_conda` only to read the solved-maxRank JSON.

Two of those columns are load-bearing, not incidental. `scgpt_conda`'s **anndata 0.10.8**
cannot read a nullable-string index, which is why `sort_pie_expression.py` has to run under
`pie_conda`. And pandas spans 2.3 to 3.1 across the five, so a dataframe written by one is not
guaranteed readable by another.

`setup/submit_install_pie_conda.sh` and `setup/submit_install_state_conda.sh` create the two
Arc environments. `scgpt_conda`, `non_scgpt` and `pertpy_env` are assumed to exist; see
[CONFIG.md](CONFIG.md) for the expected layout.

One wrapper uses no Python at all: `setup/submit_RDS_to_h5ad.sh` loads `R/4.3.0` as a cluster
module to convert the Seurat `.rds`.

## Methods worth pointing at

Several pieces here are reusable independently of the models:

- **`pie_scripts/luad/de_test_panel.py`** — donor-level pseudobulk differential
  expression with a paired test across patients, rather than a cell-level test that
  treats each cell as independent. Produces the volcano plots.
- **`pie_scripts/luad/build_panels_pseudobulk.py`** — builds marker panels by
  filtering on FDR and ranking on effect size, with the rejected alternatives
  (log2FC, p-value ranking) documented and measured in the docstring.
- **`pie_scripts/luad/solve_maxrank.py`** — solves for an AUCell `maxRank` by
  bisection so the control score sits at 0.5, fixing the threshold *before* any
  result is seen rather than tuning it on the outcome.
- **`pie_scripts/luad/luad_aucell_rank.py`** — AUCell scoring against an
  expression-decile-matched null, not against zero.
- **`pie_scripts/analysis/top_agreement.py`** — rank-biased overlap between
  rankings, which weights the top of the list where plain rank correlation does not.

## Caveats

Scripts under `shell_scripts/` are SLURM batch files written for one cluster;
partitions, memory and wall times are site-specific.

Several analyses depend on third-party reference data not included here: DepMap gene
effect scores, a published CD4 exhaustion signature, and the knowledge sources PIE
consumes (ESM2, STRING, NCBI).

## License

MIT — see [LICENSE](LICENSE).
