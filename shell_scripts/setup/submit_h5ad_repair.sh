#!/bin/bash
#SBATCH -J h5adrepair
#SBATCH -p scu-cpu
#SBATCH -t 6:00:00
#SBATCH -c 4
#SBATCH --mem=250G
#SBATCH -o ${PROJECT_ROOT}/logs/pipeline/h5adrepair_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/pipeline/h5adrepair_%x_%j.err
#
# Two one-off repairs on an already-built artifact. Neither is part of the normal run order;
# both take arguments, so nothing is defaulted.
#
#   H5AD=<file> VALUE=<cond> sbatch submit_h5ad_repair.sh stamp
#       adds a categorical `condition` column IN PLACE, which pie prep needs as its context
#
#   SRC=<dir> OUT=<dir> DROP=PuroR sbatch submit_h5ad_repair.sh drop-genes
#       rewrites a preprocessed dir without those genes; pie train requires a gene_text row
#       for EVERY gene on the axis. Prevented at source by DROP_GENES in the filter.
set -euo pipefail
WHAT=${1:?what: stamp | drop-genes}
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/pie_conda/bin/python

echo "host : $(hostname)   job: ${SLURM_JOB_ID:-none}   repair: $WHAT"
case "$WHAT" in
  stamp)
    : "${H5AD:?set H5AD=<file>}"; : "${VALUE:?set VALUE=<condition>}"
    "$PY" "$ROOT/scripts/cd4_perturb_scripts/data_prep/stamp_condition.py" \
      "$H5AD" --value "$VALUE"
    ;;
  drop-genes)
    : "${SRC:?set SRC=<preprocessed dir>}"; : "${OUT:?set OUT=<new dir>}"; : "${DROP:?set DROP=<gene,gene>}"
    "$PY" "$ROOT/scripts/pie_scripts/data_prep/drop_genes_from_preprocessed.py" \
      --src "$SRC" --out "$OUT" --drop "$DROP"
    ;;
  *) echo "ERROR: unknown repair '$WHAT'" >&2; exit 2 ;;
esac
echo "done $(date)"
