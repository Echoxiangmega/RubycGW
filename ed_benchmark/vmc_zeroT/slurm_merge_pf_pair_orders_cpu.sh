#!/bin/bash
#SBATCH -J pf-pair-merge
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/pf_pair_merge_%A_%a.log
set -euo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ -n "${CONDA_BASE:-}" ]];then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${PLAN_PATH:?Set frozen PF candidate plan}"
: "${OUT_ROOT:?Set pair measurement output root}"
exec python -u ed_benchmark/vmc_zeroT/remeasure_pf_pair_orders.py merge \
 --plan "$PLAN_PATH" --output "$OUT_ROOT" --index "${SLURM_ARRAY_TASK_ID:-0}" \
 --tag "${PAIR_TAG:-default}" --shards "${PAIR_SHARDS:-4}" --max-mib "${MAX_MIB:-8192}"
