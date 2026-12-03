#!/bin/bash
#SBATCH -J piedl
#SBATCH -p scu-cpu
#SBATCH -t 08:00:00
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/setup/piedl_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/setup/piedl_%x_%j.err
#
# Download the PIE cross-dataset checkpoint and the GENE-LEVEL knowledge sources.
#
# Scope is deliberate. PIE_sources is 44 GB, of which 43 GB is ncbi_text/embeddings.npy.
# The gate -- does PIE's knowledge representation identify perturbations with similar
# EFFECTS, which GO failed to do -- only needs the per-gene sources, ~750 MB. ncbi_text is
# pulled separately and only if the gate passes and we proceed to `pie infer`.
#
# Revision is pinned to the one replogle_xdataset.yaml references
# (fb624a5158a7f37dfa13a015cdacadb985549d26) so the sources match the checkpoint.
#
# Writes ONLY to data/pie_data/ and models/pie/, both new. Refuses to clobber either.
# HF_HOME is redirected onto scratch so a 44 GB cache never lands in $HOME.
set -euo pipefail
ROOT=/athena/cayuga_0014/scratch/nic4030
cd "$ROOT"
export HF_HOME="$ROOT/data/pie_data/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER=0
HF="$ROOT/envs/pie_conda/bin/hf"
[ -x "$HF" ] || { echo "ERROR: $HF missing" >&2; exit 2; }

CKPT_DIR="$ROOT/models/pie/PIE_replogle_xdataset"
SRC_DIR="$ROOT/data/pie_data/sources"
REV=fb624a5158a7f37dfa13a015cdacadb985549d26

for d in "$CKPT_DIR" "$SRC_DIR"; do
  if [ -d "$d" ] && [ -n "$(ls -A "$d" 2>/dev/null)" ]; then
    echo "ERROR: $d already exists and is non-empty -- refusing to overwrite" >&2; exit 2
  fi
done
mkdir -p "$CKPT_DIR" "$SRC_DIR" "$HF_HOME"
echo "HF_HOME   : $HF_HOME"
echo "checkpoint: $CKPT_DIR"
echo "sources   : $SRC_DIR  (revision $REV)"

echo
echo "=== 1/2 checkpoint: arcinstitute/PIE_replogle_xdataset (~0.97 GB) ==="
"$HF" download arcinstitute/PIE_replogle_xdataset --local-dir "$CKPT_DIR"

echo
echo "=== 2/2 gene-level knowledge sources (~750 MB; ncbi_text EXCLUDED) ==="
# esm2            protein-sequence embedding      98 MB
# string_space    PPI / complex co-membership     20 MB  <- the one GO was a proxy for
# depmap_gene_effect  co-essentiality profile     88 MB
# perturbation_text   curated perturbation text  153 MB
# gene_text           curated gene text          389 MB
# context_text        cell-context text            1 MB  (needed to pose a LUAD context)
for S in esm2 string_space depmap_gene_effect perturbation_text gene_text context_text \
         smiles l1000_tas prism_secondary jump_morphology; do
  echo "--- $S"
  "$HF" download arcinstitute/PIE_sources --repo-type dataset --revision "$REV" \
        --include "$S/*" --local-dir "$SRC_DIR"
done

echo
echo "=== RESULT ==="
du -sh "$CKPT_DIR" "$SRC_DIR" 2>/dev/null
echo "--- source dirs ---"; ls -1 "$SRC_DIR"
echo
echo "NOT downloaded: ncbi_text (43 GB). Required for 'pie infer'; fetch with"
echo "  HF_HOME=$HF_HOME $HF download arcinstitute/PIE_sources --repo-type dataset \\"
echo "    --revision $REV --include 'ncbi_text/*' --local-dir $SRC_DIR"
echo done
