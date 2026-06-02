#!/usr/bin/env bash
# Full PANDA embedding extraction + in-domain baseline fit.
# Must complete before running run_panda_cross_site.slurm or run_panda_kfold.slurm.
# After this job, run tools/panda/generate_manifests.py (in eva-probe) locally to produce scenario manifests.

#SBATCH --job-name=panda_eval_tss
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH --output=panda_eval_tss_%j.out
#SBATCH --error=panda_eval_tss_%j.err
#SBATCH --partition=main
#SBATCH --account=sophont
#SBATCH --qos top

set -euo pipefail

EVA_PROBE_DIR="/admin/home/jb.schiratti/eva-probe"
CONFIG="/admin/home/jb.schiratti/OpenMidnight/eval_configs/panda_offline.yaml"

export CHECKPOINT_PATH="/admin/home/jb.schiratti/OpenMidnight/output_full_adv_lam50/eval/training_137500/teacher_checkpoint.pth"
export DATA_ROOT="/block/eva-data/panda/prostate-cancer-grade-assessment"
export EMBEDDINGS_ROOT="${EVA_PROBE_DIR}/data/embeddings/openmidnight-tss/panda"
export OUTPUT_ROOT="${EVA_PROBE_DIR}/logs/openmidnight-tss/panda_baseline"
export N_PATCHES=5000
export PREDICT_BATCH_SIZE=512
export N_DATA_WORKERS=8
export N_RUNS=5

echo "Checkpoint:      ${CHECKPOINT_PATH}"
echo "Data root:       ${DATA_ROOT}"
echo "Embeddings root: ${EMBEDDINGS_ROOT}"
echo "Output root:     ${OUTPUT_ROOT}"

cd "${EVA_PROBE_DIR}"
uv run --extra vision eva predict_fit --config "${CONFIG}"
