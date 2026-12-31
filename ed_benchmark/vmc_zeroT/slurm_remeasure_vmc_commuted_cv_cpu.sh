#!/bin/bash
#SBATCH -J vmc-frozen-cv
#SBATCH --array=0-0
#SBATCH --cpus-per-task=3
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/vmc_frozen_cv_%A_%a.log
set -euo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ -n "${CONDA_BASE:-}" ]];then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${PLAN_PATH:?Set PLAN_PATH to a frozen candidate plan}"
: "${OUT_ROOT:=results/vmc_remeasure_cv}"
args=(--plan "$PLAN_PATH" --index "${SLURM_ARRAY_TASK_ID:-0}" --output "$OUT_ROOT"
      --samples "${EVAL_SAMPLES:-262144}" --chunk-samples "${CHUNK_SAMPLES:-8192}"
      --pilot-samples "${PILOT_SAMPLES:-1024}" --chains "${CHAINS:-32}"
      --threads "${SLURM_CPUS_PER_TASK:-3}" --micro "${SWEEP_SIZE:-124}"
      --thin "${EVAL_THIN:-2}" --burn "${EVAL_BURN:-96}" --raw-burn "${RAW_BURN:-64}"
      --correction-span "${CORRECTION_SPAN:-1}" --rng-seed "${EVAL_RNG_SEED:-921033}"
      --global-probability "${GLOBAL_PROBABILITY:-0.01}" --batch "${BATCH:-64}"
      --correction-fraction "${CORRECTION_FRACTION:-0.25}" --max-leakage "${MAX_LEAKAGE:-0.05}"
      --min-predicted-gain "${MIN_PREDICTED_GAIN:-1.1}" --max-chunks "${MAX_CHUNKS:-0}")
if [[ -n "${CORRECTION_STRATA:-}" ]];then args+=(--correction-strata "$CORRECTION_STRATA");fi
if [[ "${AUTO_CORRECTION_FRACTION:-0}" == 1 ]];then args+=(--auto-correction-fraction);fi
if [[ -n "${BALANCED_PROBABILITY:-}" ]];then args+=(--balanced-probability "$BALANCED_PROBABILITY");fi
if [[ "${WITH_V_SLOPE:-0}" == 1 ]];then args+=(--with-v-slope);fi
exec python -u ed_benchmark/vmc_zeroT/remeasure_vmc_commuted_cv.py "${args[@]}"
