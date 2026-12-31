#!/bin/bash
#SBATCH -J pf-pair-shard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=3
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/pf_pair_shard_%A_%a.log
set -euo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ -n "${CONDA_BASE:-}" ]];then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${PLAN_PATH:?Set frozen PF candidate plan}"
: "${OUT_ROOT:?Set pair measurement output root}"
exec python -u ed_benchmark/vmc_zeroT/remeasure_pf_pair_orders.py run \
 --plan "$PLAN_PATH" --output "$OUT_ROOT" --job-index "${SLURM_ARRAY_TASK_ID:-0}" \
 --tag "${PAIR_TAG:-default}" --basis "${PAIR_BASIS:-ab}" --origins "${PAIR_ORIGINS:-2}" \
 --samples "${PAIR_SAMPLES:-16384}" --chains "${CHAINS:-32}" --shards "${PAIR_SHARDS:-4}" \
 --threads "${SLURM_CPUS_PER_TASK:-3}" --micro "${PAIR_SWEEP_SIZE:-248}" --thin "${PAIR_THIN:-2}" \
 --burn "${PAIR_BURN:-96}" --raw-burn "${RAW_BURN:-64}" --correction-span "${PAIR_CORRECTION_SPAN:-2}" \
 --global-probability "${GLOBAL_PROBABILITY:-0.01}" --balanced-probability "${BALANCED_PROBABILITY:-0.4}" \
 --rng-seed "${PAIR_RNG_SEED:-848915}" --max-mib "${MAX_MIB:-8192}" \
 --chunk-samples "${PAIR_CHUNK_SAMPLES:-0}" --max-chunks "${MAX_CHUNKS:-0}" \
 --estimator "${PAIR_ESTIMATOR:-local}" --pair-removals "${PAIR_REMOVALS:-1}" --rho-removals "${RHO_REMOVALS:-1}" \
 --conditional-density-diagonal "${CONDITIONAL_DENSITY_DIAGONAL:-psd}"
