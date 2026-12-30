#!/bin/bash
#SBATCH -J lc-transition
#SBATCH --nodes=1
#SBATCH --cpus-per-task=3
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/lc_transition_%j.log
set -euo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ -n "${CONDA_BASE:-}" ]];then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${SOURCE_A:?Completed first state}" "${SOURCE_B:?Completed second state}" "${OUT_ROOT:?New output}"
python -u ed_benchmark/vmc_zeroT/remeasure_vmc_lc_transition.py \
  --source-a "$SOURCE_A" --source-b "$SOURCE_B" --output "$OUT_ROOT" \
  --samples "${EVAL_SAMPLES:-4096}" --chains "${CHAINS:-32}" \
  --threads "${SLURM_CPUS_PER_TASK:-3}" --micro "${SWEEP_SIZE:-124}" \
  --thin "${EVAL_THIN:-2}" --burn "${EVAL_BURN:-64}" --raw-burn "${RAW_BURN:-32}" \
  --seed "${RNG_SEED:-2026}" --correction-span "${CORRECTION_SPAN:-1}"
