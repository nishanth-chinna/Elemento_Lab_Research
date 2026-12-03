#!/bin/bash
#SBATCH -J pieprep
#SBATCH -p scu-cpu
#SBATCH -t 24:00:00
#SBATCH -c 16
#SBATCH --mem=300G
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/pipeline/pieprep_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/pipeline/pieprep_%x_%j.err
#
# marson2025 stim8hr v2 -> PIE preprocessed dataset dir, via `pie process` then `pie prep`.
# Required by ALL routes (train from scratch with our data in the mix, fine-tune from their
# checkpoint via resume, or infer) -- so it is on the critical path regardless.
#
# Config is passed as Hydra key=value overrides rather than by adding overlay files to the
# installed package, so envs/pie_conda is never modified.
#
# DELIBERATE: filter.enabled=false. PIE's filter drops cells by knockdown residual
# expression, and its own datasets were built that way. We skip it because this screen was
# ALREADY filtered on target_baseMean and pct_knockdown by filter_marson2025_v2.py, and
# because scGPT and STATE were trained on exactly this cell set -- re-filtering here would
# give PIE a different set of cells and the three models would no longer be comparable.
# That is a benchmark-fairness choice, not a shortcut; revisit if PIE underperforms, since
# it also makes our input distribution differ from the one PIE was trained on.
#
# Writes only under data/pie_data/marson2025/. Refuses to overwrite.
set -euo pipefail
ROOT=/athena/cayuga_0014/scratch/nic4030
cd "$ROOT"
export HF_HOME="$ROOT/data/pie_data/hf_cache"
export PIE_DATA_ROOT="$ROOT/data/pie_data"
export PIE_RUNS_ROOT="$ROOT/results/pie_runs"
PIE="$ROOT/envs/pie_conda/bin/pie"
[ -x "$PIE" ] || { echo "ERROR: $PIE missing" >&2; exit 2; }

BASE="$ROOT/data/pie_data/marson2025"
RAW="$BASE/raw/marson2025_stim8hr_v2_counts.h5ad"
NORM="$BASE/normalized"
DE="$BASE/de"
PREP="$BASE/preprocessed"
NAME=marson2025_stim8hr_v2

[ -s "$RAW" ] || { echo "ERROR: $RAW missing -- run build_marson_raw_counts.py first" >&2; exit 2; }
for d in "$NORM" "$DE" "$PREP"; do
  if [ -d "$d" ] && [ -n "$(ls -A "$d" 2>/dev/null)" ]; then
    echo "ERROR: $d exists and is non-empty -- refusing to overwrite" >&2; exit 2
  fi
done
mkdir -p "$NORM" "$DE" "$PREP" "$PIE_RUNS_ROOT"
echo "raw   : $RAW"
echo "norm  : $NORM"
echo "de    : $DE"
echo "prep  : $PREP"
nvidia-smi -L 2>/dev/null | head -2 || echo "no GPU on this node; DE runs on CPU"

echo
echo "=== 1/2 pie process (normalize + differential expression) ==="
# device=auto picks CPU here. The DE stage over ~200k cells x 18130 genes is the slow part;
# if it proves intractable on CPU, rerun this stage alone on a GPU node with de.device=cuda.
"$PIE" process \
    input="$RAW" \
    filter.enabled=false \
    normalize.enabled=true \
    normalize.output_dir="$NORM" \
    de.enabled=true \
    de.groupby=gene \
    de.reference=non-targeting \
    de.context_column=cell_type \
    de.output_dir="$DE" \
    de.device=auto \
    overwrite=false

echo
echo "=== 2/2 pie prep (DE labels + expression -> preprocessed dir) ==="
NORM_H5AD=$(ls "$NORM"/*.h5ad 2>/dev/null | head -1)
[ -n "$NORM_H5AD" ] || { echo "ERROR: pie process wrote no normalised h5ad into $NORM" >&2; exit 2; }
echo "  normalised h5ad: $NORM_H5AD"
echo "  DE tables      : $(ls "$DE" | head -3 | tr '\n' ' ')"
"$PIE" prep \
    name="$NAME" \
    labels="$DE" \
    h5ad="$NORM_H5AD" \
    output_dir="$PREP" \
    obs.context_col=cell_type \
    obs.pert_col=gene \
    obs.control_label=non-targeting \
    overwrite=false

echo
echo "=== RESULT ==="
du -sh "$NORM" "$DE" "$PREP" 2>/dev/null
echo "--- preprocessed dir ---"; ls -la "$PREP" | head -15
echo
echo "NEXT: this dir is what train/infer consume. For fine-tuning, keep PIE's own"
echo "      preprocessed_dirs FIRST with weight 0 (their xdataset recipe does this to pin"
echo "      the gene-axis order, which is what keeps their checkpoint shape-compatible),"
echo "      then append this dir with a non-zero weight."
echo done
