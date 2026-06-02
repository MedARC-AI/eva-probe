#!/usr/bin/env bash
# Compute Robustness Index (de Jong et al.) on PANDA for both checkpoints.
# CPU-only job: kNN on slide-level mean-pooled embeddings.

#SBATCH --job-name=robustness_index
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=robustness_index_%j.out
#SBATCH --error=robustness_index_%j.err
#SBATCH --partition=main
#SBATCH --account=sophont
#SBATCH --qos top

set -euo pipefail

EVA_PROBE_DIR="/admin/home/jb.schiratti/eva-probe"
DATA_ROOT="/block/eva-data/panda/prostate-cancer-grade-assessment"

cd "${EVA_PROBE_DIR}"

echo "=== Robustness Index: OpenMidnight (baseline) ==="
uv run python tools/panda/robustness_index.py \
    --embeddings-root "${EVA_PROBE_DIR}/data/embeddings/openmidnight/panda" \
    --data-root "${DATA_ROOT}" \
    -k 50

echo ""
echo "=== Robustness Index: OpenMidnight + TSS-adv ==="
uv run python tools/panda/robustness_index.py \
    --embeddings-root "${EVA_PROBE_DIR}/data/embeddings/openmidnight-tss/panda" \
    --data-root "${DATA_ROOT}" \
    -k 50
