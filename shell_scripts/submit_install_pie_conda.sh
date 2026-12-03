#!/bin/bash
#SBATCH -J pieinst
#SBATCH -p scu-cpu
#SBATCH -t 06:00:00
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/setup/pieinst_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/setup/pieinst_%x_%j.err
#
# Create envs/pie_conda and install Arc Institute's PIE (arc-pie).
#
# PIE is the comparison arm for generalising to BOTH unseen perturbations and unseen
# cellular contexts -- the two capabilities scGPT and STATE each lack one of. It encodes a
# perturbation through curated knowledge sources rather than a learned slot, which is the
# mechanism our own feature tests pointed at after scGPT token embeddings (z=-0.68) and
# control co-expression (z=+1.04) both failed the precondition.
#
# Python 3.12 is REQUIRED by arc-pie. Installed into a NEW env so that scgpt_conda,
# state_conda and pertpy_env are untouched -- no existing environment is modified.
#
# LICENCE: PIE is CC BY-NC-SA 4.0 (non-commercial, share-alike). Fine for academic work;
# check before any industry collaboration or IP use.
#
# Batch rather than a login shell: the torch/CUDA wheels are ~2.5 GB and a backgrounded
# login-shell install gets torn down with the session before pip finishes resolving.
set -e
cd /athena/cayuga_0014/scratch/nic4030
ENV=envs/pie_conda
module load anaconda3 2>/dev/null || true
set +e; source ~/.bashrc; set -e

if [ -x "$ENV/bin/python" ]; then
  echo "env already exists at $ENV -- reusing (delete it to rebuild)"
else
  echo "creating $ENV with python 3.12"
  conda create -y -p "$ENV" python=3.12
fi
P="$ENV/bin/python"
[ -x "$P" ] || { echo "ERROR: $P not created" >&2; exit 2; }
echo "python : $($P -V)"

$P -m pip install --no-input --upgrade pip
# [all] pulls the knowledge-source and processing extras; without them `pie` can train but
# cannot build or refresh the curated sources it depends on.
$P -m pip install --no-input --progress-bar off "arc-pie[all]"

echo "=== INSTALL DONE ==="
$P -c "
import importlib.metadata as m
for pkg in ('arc-pie','torch','anndata','numpy','pandas'):
    try: print(f'{pkg:12} {m.version(pkg)}')
    except Exception as e: print(f'{pkg:12} MISSING ({e})')
import torch; print('cuda build :', torch.version.cuda)
"
echo "=== CLI CHECK ==="
"$ENV/bin/pie" --help 2>&1 | head -20 || echo "NOTE: 'pie' CLI not on PATH in this env"
echo
echo "NEXT: checkpoints/datasets live in the HuggingFace collection 'arcinstitute/pie'."
echo "      Nothing is downloaded here -- that is a separate, explicit step."
echo done
