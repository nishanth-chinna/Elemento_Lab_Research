#!/bin/bash
#SBATCH -J stluad
#SBATCH -p scu-gpu
#SBATCH -t 12:00:00
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=250G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/stluad_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/stluad_%x_%j.err
#
# The model reads obsm/X_hvg (2,014), so the LUAD input must be the _xhvg build, and the
# donor must be an explicit training donor -- infer silently maps unknown donors to index 0.
set -euo pipefail
ROOT=${PROJECT_ROOT}
# Lightning's load_from_checkpoint calls torch.load(weights_only=True); STATE checkpoints
# contain numpy._core.multiarray.scalar, which that rejects. Same failure as auto-resume.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
RUN=${RUN:-$ROOT/results/cd4_perturb/state/state_cd4_perturb_shared_1e-4_shared_state/cd4_perturb_shared_1e-4_shared_state}
LUAD=${LUAD:-$ROOT/data/CD4_LUAD_data/CD4_raw_data_xhvg.h5ad}
[ -f "$LUAD" ] || { echo "ERROR: no $LUAD (run submit_luad_xhvg.sh)" >&2; exit 2; }
echo "run : $RUN"; echo "luad: $LUAD"
exec "$ROOT/envs/state_conda/bin/python" "$ROOT/scripts/state_scripts/luad/state_predict_cd4_perturb.py" \
  --run-dir "$RUN" --luad "$LUAD" --embed-key X_hvg --batch-col donor \
  --condition "${COND:-rest}" --lr "${LR:-1e-4}"
