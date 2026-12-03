#!/bin/bash
#SBATCH -J fcd4
#SBATCH -p scu-cpu
#SBATCH -t 48:00:00
#SBATCH -c 8
#SBATCH --mem=480G
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/filter/fcd4_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/filter/fcd4_%x_%j.err
#
#   sbatch submit_filter_cd4_perturb.sh <rest|stim8hr|stim48hr>
#
# PIE input only. For scGPT use submit_filter_kd.sh (filter_marson2025.py) instead.
set -e
COND="${1:?usage: sbatch submit_filter_cd4_perturb.sh <rest|stim8hr|stim48hr>}"
case "$COND" in rest|stim8hr|stim48hr) ;; *) echo "bad condition: $COND"; exit 2 ;; esac

OUT_TAG="${OUT_TAG:-_pie}"
OUT=/athena/cayuga_0014/scratch/nic4030/data/marson2025_data/${COND}_selected_perts${OUT_TAG}.h5ad
if [ -e "$OUT" ]; then
  echo "REFUSING TO OVERWRITE: $OUT exists" >&2; exit 3
fi

module load anaconda3
set +e; source ~/.bashrc; set -e
conda activate /athena/cayuga_0014/scratch/nic4030/envs/scgpt_conda

cd /athena/cayuga_0014/scratch/nic4030/scripts/pie_scripts
echo "host      : $(hostname)   job: ${SLURM_JOB_ID:-none}"
echo "condition : $COND"
echo "output    : $OUT"
echo "tiers     : N_HIGH=${N_HIGH:-100000} N_MED=${N_MED:-1500} N_LOW=${N_LOW:-400}"
echo "NTC_CAP   : ${NTC_CAP:-20000} per donor"
echo "MAX_CELLS : ${MAX_CELLS_PER_PERT:-500} per pert per donor"
echo "DROP_PERTS: ${DROP_PERTS:-ZZEF1}"
echo "DROP_GENES: ${DROP_GENES:-PuroR}  (non-human transgene, must leave the gene axis)"
echo "REG_GENES : ${REG_GENES:-LAG3,PDCD1,CTLA4,HAVCR2,TIGIT,TOX,LAYN,CXCL13}"
echo "no knockdown gate, no cell floor: pie process applies both"
echo "----------------------------------------------------------------------"
CONDITION="$COND" OUT_TAG="$OUT_TAG" \
  N_HIGH="${N_HIGH:-100000}" N_MED="${N_MED:-1500}" N_LOW="${N_LOW:-400}" \
  NTC_CAP="${NTC_CAP:-20000}" MAX_CELLS_PER_PERT="${MAX_CELLS_PER_PERT:-500}" \
  DROP_PERTS="${DROP_PERTS:-ZZEF1}" DROP_GENES="${DROP_GENES:-PuroR}" \
  REG_GENES="${REG_GENES:-LAG3,PDCD1,CTLA4,HAVCR2,TIGIT,TOX,LAYN,CXCL13}" \
  python -u filter_cd4_perturb.py
echo "done: $COND at $(date)"
