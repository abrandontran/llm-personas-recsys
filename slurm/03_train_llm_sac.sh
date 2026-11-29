#!/bin/bash
# ==============================================================================
# Slurm Job Script: Milestone 2 Online RL Training Against Live LLM Personas
# Connects to the live vLLM server launched by slurm/01_launch_vllm.sh
# ==============================================================================
#SBATCH --job-name=m2_sac_llm
#SBATCH --account=sds6190
#SBATCH --partition=day
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-m2-sac-%j.out
#SBATCH --error=slurm-m2-sac-%j.err

set -euo pipefail

echo "=========================================================="
echo "Starting Milestone 2 Online SAC Training on Yale Bouchet"
echo "Job ID:        ${SLURM_JOB_ID:-local}"
echo "Node:          $(hostname)"
echo "Partition:     ${SLURM_JOB_PARTITION:-day}"
echo "Start Time:    $(date)"
echo "=========================================================="

# 1. Environment & Module Initialization
module purge
module load miniconda || true
eval "$(conda shell.bash hook 2>/dev/null || true)"
conda activate recsys-rl || conda activate base || echo "Using system Python environment"

# 2. Verify vLLM Host Connectivity
if [ ! -f artifacts/vllm_host.txt ]; then
    echo "[ERROR] artifacts/vllm_host.txt not found. Launch slurm/01_launch_vllm.sh first."
    exit 1
fi

VLLM_HOST=$(cat artifacts/vllm_host.txt | tr -d '[:space:]')
VLLM_URL="http://${VLLM_HOST}:8000/v1"
echo "Connecting to vLLM server at: ${VLLM_URL}"

if ! curl -sf "${VLLM_URL}/models" >/dev/null 2>&1; then
    echo "[ERROR] vLLM server is not responding at ${VLLM_URL}/models."
    exit 1
fi
echo "[OK] Verified live vLLM endpoint connectivity."

# 3. Run Vectorized Online SAC Training (32 parallel archetypes, 64,000 steps)
#    Warm-starts from Milestone 1 RecSim baseline weights by default.
#    To train a cold-start ablation, add --cold-start and adjust output paths.
echo "--- Launching Online SAC Training (--backend vllm) ---"
python scripts/08_train_llm_persona_sac.py \
    --artifacts-dir artifacts \
    --backend vllm \
    --vllm-url "${VLLM_URL}" \
    --steps 64000 \
    --warmup-steps 1024 \
    --batch-size 256 \
    --gradient-steps 8 \
    --max-ep-steps 20 \
    --checkpoint-freq 16000 \
    --save-path artifacts/sac_llm_persona.pt \
    --metrics-dir artifacts/m2_training \
    --plot-path artifacts/sac_llm_persona_curve.png \
    --seed 42

echo "=========================================================="
echo "Milestone 2 Online Training Complete at $(date)"
echo "Saved Checkpoint: artifacts/sac_llm_persona.pt"
echo "Saved Curves:     artifacts/sac_llm_persona_curve.png"
echo "=========================================================="
