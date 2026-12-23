#!/bin/bash
#SBATCH -J depanel
#SBATCH -p scu-cpu
#SBATCH -t 4:00:00
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/depanel_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/depanel_%j.err
set -euo pipefail
ROOT=${PROJECT_ROOT}
for C in exh preexh exh_preexh; do
  echo "=================== $C ==================="
  "$ROOT/envs/pertpy_env/bin/python" "$ROOT/scripts/pie_scripts/luad/de_test_panel.py" --contrast "$C"
done
echo "done $(date)"
