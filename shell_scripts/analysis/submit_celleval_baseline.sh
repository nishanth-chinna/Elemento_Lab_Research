#!/bin/bash
#SBATCH -J ce-eval
#SBATCH -p scu-cpu
#SBATCH -t 72:00:00
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/ce-eval_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/ce-eval_%x_%j.err
#
# Evaluate a STATE prediction directory: model metrics, control-only-baseline metrics,
# the model-minus-baseline diff, and optionally the real-data ceiling. CPU only.
#
#   sbatch submit_celleval_baseline.sh <eval_dir>            # model + baseline + diff
#   CEILING=1 sbatch submit_celleval_baseline.sh <eval_dir>  # ...plus the real-data ceiling
#
# The eval_dir must already hold adata_pred.h5ad and adata_real.h5ad from
# `state tx predict --predict-only`. Metrics are computed HERE and never in predict: its
# evaluator hardcodes skip_metrics=["pearson_edistance", "clustering_agreement"]
# (state/_cli/_tx/_predict.py), so its numbers cannot be diffed against `cell-eval run`.
# The baseline is mandatory, not optional -- no cell-eval metric is interpretable
# without a null.
set -euo pipefail
EV="${1:?usage: sbatch submit_celleval_baseline.sh <eval_dir>}"
[ -d "$EV" ] || { echo "ERROR: no such dir: $EV" >&2; exit 2; }
EV=$(cd "$EV" && pwd)
ROOT=${PROJECT_ROOT}
STATE_ENV=${STATE_ENV:-state_conda}
CE=$ROOT/envs/$STATE_ENV/bin/cell-eval
PY=$ROOT/envs/$STATE_ENV/bin/python
PERT_COL=${PERT_COL:-gene}
CTRL=${CTRL:-non-targeting}
CTCOL=${CTCOL:-cell_type}
THREADS=${THREADS:-8}
CE_PROFILE=${CE_PROFILE:-full}
CEILING=${CEILING:-0}
FORCE=${FORCE:-0}
[ -x "$CE" ] || { echo "ERROR: cell-eval not found at $CE" >&2; exit 2; }

PRED="$EV/adata_pred.h5ad"
REAL="$EV/adata_real.h5ad"
for f in "$PRED" "$REAL"; do
  [ -s "$f" ] || { echo "ERROR: $f missing. Run 'state tx predict --predict-only' first (do not pass --skip-adatas)." >&2; exit 2; }
done

# Stale tables sitting directly in $EV have two fewer metrics and are NOT comparable.
# Everything here goes into model_eval/ and baseline_eval/; warn loudly all the same.
if ls "$EV"/*agg_results.csv >/dev/null 2>&1; then
  echo "WARNING: predict-era metric tables found in $EV:"
  ls "$EV"/*agg_results.csv | sed 's/^/           /'
  echo "         These skip pearson_edistance and clustering_agreement. IGNORE them;"
  echo "         read model_eval/ and baseline_diff.csv instead."
fi

echo "eval dir  : $EV"
echo "profile   : $CE_PROFILE   threads: $THREADS   ceiling: $CEILING"

# --- cell type handling ------------------------------------------------------------
# `cell-eval baseline` inner-joins obs down to the perturbation column, so baseline.h5ad
# never carries cell_type and --celltype-col dies with "Celltype column cell_type not
# found". Both sides must take identical arguments or the diff is meaningless, so the
# comparison always runs unsplit -- identical arithmetic with a single cell type.
NCT=$($PY - "$REAL" "$CTCOL" <<'PY'
import sys, warnings; warnings.filterwarnings("ignore")
import anndata as ad
a = ad.read_h5ad(sys.argv[1], backed="r")
print(a.obs[sys.argv[2]].nunique() if sys.argv[2] in a.obs.columns else 0)
PY
)
echo "cell types in adata_real ($CTCOL): $NCT"
if [ "$NCT" -gt 1 ]; then
  echo "WARNING: $NCT cell types present. The model/baseline comparison POOLS them, because"
  echo "         the baseline adata cannot carry $CTCOL (see comment above). For a per-cell-type"
  echo "         model breakdown, rerun cell-eval run on adata_pred with --celltype-col $CTCOL;"
  echo "         that table is not comparable to baseline_eval/."
fi

# An unsplit `cell-eval run` writes "agg_results.csv"/"real_de.csv" with NO prefix, while
# a --celltype-col run writes "<celltype>_agg_results.csv". Match both.
#
# Deliberately avoids `ls`: under pipefail a non-matching glob makes `ls a b | head -1`
# exit 2, which `set -e` turns into a silent death after the model run has finished.
first_existing() {
  local f
  for f in "$@"; do [ -f "$f" ] && { printf '%s\n' "$f"; return 0; }; done
  return 0
}
agg_of() { first_existing "$1"/agg_results.csv "$1"/*_agg_results.csv; }
de_of()  { first_existing "$1"/real_de.csv "$1"/*_real_de.csv; }

echo "=== 1/4 cell-eval run on the MODEL ==="
CEIL_ARG=""; [ "$CEILING" = "1" ] && CEIL_ARG="--ceiling"
if [ -n "$(agg_of "$EV/model_eval")" ] && [ "$FORCE" != "1" ]; then
  echo "  reusing existing model_eval/ (FORCE=1 to redo)"
else
  $CE run -ap "$PRED" -ar "$REAL" \
      --pert-col "$PERT_COL" --control-pert "$CTRL" \
      --num-threads "$THREADS" --profile "$CE_PROFILE" $CEIL_ARG \
      -o "$EV/model_eval"
fi
AGG=$(agg_of "$EV/model_eval")
[ -n "$AGG" ] || { echo "ERROR: model run produced no agg_results.csv" >&2; exit 2; }
echo "  model agg : $AGG"

echo "=== 2/4 cell-eval baseline (control-only predictor) ==="
if [ -s "$EV/baseline.h5ad" ] && [ -s "$EV/baseline_de.csv" ] && [ "$FORCE" != "1" ]; then
  echo "  reusing existing baseline.h5ad / baseline_de.csv (FORCE=1 to redo)"
else
  $CE baseline -a "$REAL" --pert-col "$PERT_COL" --control-pert "$CTRL" \
      -o "$EV/baseline.h5ad" -O "$EV/baseline_de.csv" -t "$THREADS"
fi

echo "=== 3/4 cell-eval run on the BASELINE ==="
# Reuse the model run's real-data DE: same adata_real, same pdex call, ~10 min saved.
DR_ARG=""
DE_REAL=$(de_of "$EV/model_eval")
[ -n "$DE_REAL" ] && { DR_ARG="-dr $DE_REAL"; echo "  reusing real DE: $DE_REAL"; }
if [ -n "$(agg_of "$EV/baseline_eval")" ] && [ "$FORCE" != "1" ]; then
  echo "  reusing existing baseline_eval/ (FORCE=1 to redo)"
else
  $CE run -ap "$EV/baseline.h5ad" -ar "$REAL" -dp "$EV/baseline_de.csv" $DR_ARG \
      --pert-col "$PERT_COL" --control-pert "$CTRL" \
      --num-threads "$THREADS" --profile "$CE_PROFILE" \
      -o "$EV/baseline_eval"
fi
BAGG=$(agg_of "$EV/baseline_eval")
[ -n "$BAGG" ] || { echo "ERROR: baseline run produced no agg_results.csv" >&2; exit 2; }
echo "  baseline agg : $BAGG"

echo "=== 4/4 cell-eval score (model minus baseline) ==="
# `cell-eval run` evaluates ONE prediction, so the diff must be asked for explicitly; it
# works only because steps 1 and 3 ran the same command at the same profile.
$CE score -i "$AGG" -I "$BAGG" -o "$EV/baseline_diff.csv"
echo "wrote $EV/baseline_diff.csv"
column -s, -t "$EV/baseline_diff.csv" 2>/dev/null || cat "$EV/baseline_diff.csv"

if [ "$CEILING" = "1" ]; then
  echo "=== real-data ceiling ==="
  # --ceiling on the step-1 run writes these alongside the model results; no extra pass.
  ls "$EV"/model_eval/*ceiling* 2>/dev/null || echo "NOTE: no ceiling outputs found"
fi
echo done
