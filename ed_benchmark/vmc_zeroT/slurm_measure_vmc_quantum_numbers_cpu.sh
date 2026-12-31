#!/bin/bash
#SBATCH -J vmc-quantum
#SBATCH --cpus-per-task=3
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/vmc_quantum_%A_%a.log
set -euo pipefail
cd "${REPO:-$PWD}"
if [[ -n "${CONDA_BASE:-}" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${OUT_ROOT:?Set an independent OUT_ROOT}"
idx="${SLURM_ARRAY_TASK_ID:-0}"
args=(--samples "${QUANTUM_SAMPLES:-128}" --chains "${CHAINS:-32}" --threads "${SLURM_CPUS_PER_TASK:-3}"
      --micro "${SWEEP_SIZE:-124}" --thin "${THIN:-2}" --burn "${BURN:-64}" --raw-burn "${RAW_BURN:-32}"
      --seed "${RNG_SEED:-371942}" --correction-span "${CORRECTION_SPAN:-1}")
if [[ -n "${QUANTUM_PLAN:-}" && -z "${SOURCE:-}" ]]; then
    args+=(--plan "$QUANTUM_PLAN" --index "$idx" --output "$OUT_ROOT/candidate_$idx")
elif [[ -n "${SOURCE:-}" && -z "${QUANTUM_PLAN:-}" ]]; then
    if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then echo 'Single source does not use an array' >&2;exit 2;fi
    args+=(--source "$SOURCE" --output "$OUT_ROOT")
else
    echo 'Set SOURCE or QUANTUM_PLAN, not both' >&2;exit 2
fi
python -u ed_benchmark/vmc_zeroT/measure_vmc_quantum_numbers.py "${args[@]}"
