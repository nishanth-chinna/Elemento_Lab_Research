#!/bin/bash
#SBATCH -J stateinst
#SBATCH -p scu-cpu
#SBATCH -t 04:00:00
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/setup/stateinst_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/setup/stateinst_%x_%j.err
#
# Install arc-state into envs/state_conda with upper bounds that arc-state leaves open.
# Run as a batch job because a login-shell background install gets torn down with the
# session before pip finishes resolving (torch + CUDA wheels are ~2.5 GB).
#
#   transformers<5 : transformers 5 added validate_architecture, which rejects
#                    hidden_size % num_attention_heads != 0 even when head_dim is given,
#                    so it cannot build the Replogle checkpoints' 328-dim / 12-head config.
#   pandas<3       : pandas 3 makes "str" the default nullable arrow-backed string dtype;
#                    anndata writes it as an h5 {mask,values} GROUP and cell_load's
#                    h5_file["obs/_index"][:] then raises TypeError.
# Both lower bounds are arc-state's own declared minimums -- nothing is forced below what
# it supports. Touches ONLY envs/state_conda.
set -e
cd /athena/cayuga_0014/scratch/nic4030
P=envs/state_conda/bin/python
[ -x "$P" ] || { echo "ERROR: envs/state_conda not found"; exit 2; }
echo "host   : $(hostname)"
echo "python : $($P -V)"
$P -m pip install --no-input --upgrade pip
$P -m pip install --no-input --progress-bar off \
    "arc-state==0.11.1" \
    "transformers>=4.52.3,<5" \
    "pandas>=2.2.3,<3" \
    "cell-load>=0.10.4"
echo "=== INSTALL DONE ==="
$P -c "
import importlib.metadata as m, transformers, pandas, torch, anndata
print('transformers', transformers.__version__)
print('pandas      ', pandas.__version__)
print('torch       ', torch.__version__, 'cuda', torch.version.cuda)
print('anndata     ', m.version('anndata'))
print('arc-state   ', m.version('arc-state'))
print('cell-load   ', m.version('cell-load'))
"
echo "=== ARCHITECTURE CHECK (the whole point) ==="
$P -c "
from transformers import LlamaConfig
c=LlamaConfig(hidden_size=328, num_attention_heads=12, num_key_value_heads=12,
              head_dim=64, intermediate_size=3072, num_hidden_layers=8,
              max_position_embeddings=64)
print('PASS: built hidden_size=328 heads=12 head_dim=64 -> attn dim', c.num_attention_heads*c.head_dim)
"
echo "=== PANDAS STRING DTYPE CHECK ==="
$P -c "
import pandas as pd
print('default Index dtype:', pd.Index(['a','b']).dtype, '(object = flat h5 dataset)')
"
echo "done"
