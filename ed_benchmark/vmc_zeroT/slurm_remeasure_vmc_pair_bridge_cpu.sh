#!/bin/bash
#SBATCH -J vmc-bridge
#SBATCH --cpus-per-task=3
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/vmc_bridge_%j.log
set -euo pipefail
cd "${REPO:-$PWD}"
if [[ -n "${CONDA_BASE:-}" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${OUT_ROOT:?Set OUT_ROOT}"
args=(--output "$OUT_ROOT" --samples "${EVAL_SAMPLES:-8192}" --chains "${CHAINS:-32}"
      --threads "${SLURM_CPUS_PER_TASK:-3}" --micro "${SWEEP_SIZE:-124}" --thin "${EVAL_THIN:-2}"
      --burn "${EVAL_BURN:-96}" --raw-burn "${RAW_BURN:-64}" --correction-span "${CORRECTION_SPAN:-1}"
      --global-probability "${GLOBAL_PROBABILITY:-0.01}" --pf-balanced-probability "${BALANCED_PROBABILITY:-0.4}"
      --max-mib "${MAX_MIB:-8192}" --min-overlap "${MIN_OVERLAP:-0.1}" --seed "${EVAL_RNG_SEED:-923716}")
if [[ -n "${PLAN_PATH:-}" ]];then
    args+=(--plan "$PLAN_PATH" --index-a "${INDEX_A:-0}" --index-b "${INDEX_B:-1}")
else
    : "${SOURCE_A:?Set SOURCE_A or PLAN_PATH}" "${SOURCE_B:?Set SOURCE_B or PLAN_PATH}"
    args+=(--source-a "$SOURCE_A" --source-b "$SOURCE_B")
fi
if [[ -n "${V_VALUES:-}" ]];then
    read -r -a values <<< "$V_VALUES"
    args+=(--V-values "${values[@]}")
fi
python -u ed_benchmark/vmc_zeroT/remeasure_vmc_pair_bridge.py "${args[@]}"
