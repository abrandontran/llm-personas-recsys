#!/bin/bash
# ==============================================================================
# Slurm Job Script: Milestone 3 Live Evaluation & Full Fidelity Benchmark
# Connects to live vLLM server launched by slurm/01_launch_vllm.sh
# ==============================================================================
#SBATCH --job-name=m3_eval_suite
#SBATCH --account=sds6190
#SBATCH --partition=day
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-m3-eval-%j.out
#SBATCH --error=slurm-m3-eval-%j.err

set -euo pipefail

echo "=========================================================="
echo "Starting Milestone 3 Evaluation Suite on Yale Bouchet"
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

# 2. Verify Live vLLM Host Connectivity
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

# 3. Full-Scale Live 3-Way Persona Fidelity Benchmark (Batched + B=1000 Bootstrap)
echo "--- Step 1: Full-Scale Live Fidelity Benchmark ---"
python scripts/evaluate_fidelity_ablation.py \
    --artifacts-dir artifacts \
    --output-file artifacts/fidelity_ablation_results.json \
    --vllm-url "${VLLM_URL}" \
    --num-users 100 \
    --full-live \
    --batch-size 64 \
    --bootstrap 1000 \
    --seed 42

# 4. Milestone 3 Counterfactual & Sim-to-Real Transfer Suite (Live vLLM)
echo "--- Step 2: Counterfactual OPE, KuaiRec & Live Cross-Simulator Eval ---"
python scripts/11_evaluate_milestone3.py \
    --artifacts-dir artifacts \
    --output-file artifacts/m3_evaluation/milestone3_results.json \
    --backend vllm \
    --vllm-url "${VLLM_URL}" \
    --num-eval-trajs 300 \
    --kuairec-max-steps 20 \
    --n-rollouts-per-archetype 3 \
    --bootstrap 1000 \
    --max-ep-steps 20 \
    --seed 42

# 5. Render Comparative Milestone 3 Figures
echo "--- Step 3: Generating Milestone 3 Figures ---"
python scripts/12_plot_milestone3_figures.py \
    --results-json artifacts/m3_evaluation/milestone3_results.json \
    --output-dir artifacts/m3_evaluation \
    --fidelity-json artifacts/fidelity_ablation_results.json

echo "=========================================================="
echo "Milestone 3 Evaluation Suite Complete at $(date)"
echo "Results JSON: artifacts/m3_evaluation/milestone3_results.json"
echo "Fidelity JSON: artifacts/fidelity_ablation_results.json"
echo "=========================================================="
