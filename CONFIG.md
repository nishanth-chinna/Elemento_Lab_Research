# Configuration

Every script resolves paths from a single environment variable:

```bash
export PROJECT_ROOT=/path/to/your/project
```

Python reads it as `Path(os.environ.get("PROJECT_ROOT", "."))`; shell scripts use
`${PROJECT_ROOT}`. Nothing else is hardcoded.

## Expected layout under `$PROJECT_ROOT`

```
data/
  cd4_perturb_data/      raw screen h5ads + GWCD4i.DE_stats.h5ad
  CD4_LUAD_data/         LUAD tumour reference (CD4_raw_data.h5ad)
  pie_data/              PIE preprocessed dirs, knowledge sources, LUAD contexts
  state_data/            STATE datasets and TOML configs
  panels/                gene panels (see cd4_perturb_scripts/)
results/                 model runs and analysis outputs
logs/                    SLURM logs
envs/                    conda environments (one per model)
```

## Data availability

No data is included. The CD4 perturb-seq screen and the LUAD tumour dataset are
third-party and must be obtained from their original sources.

## Compute

Scripts under `shell_scripts/` are SLURM batch scripts written for a specific
cluster. Partition names (`scu-cpu`, `scu-gpu`, `preempt_gpu`), memory and wall
times are site-specific and will need changing.
