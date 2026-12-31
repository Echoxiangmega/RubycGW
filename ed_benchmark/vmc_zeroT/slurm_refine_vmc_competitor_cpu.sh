#!/bin/bash
#SBATCH -J vmc-refine
#SBATCH --array=0-0
#SBATCH --cpus-per-task=3
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/vmc_refine_%A_%a.log
set -euo pipefail
cd "${REPO:-$PWD}"
if [[ -n "${CONDA_BASE:-}" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${OUT_ROOT:?Set OUT_ROOT}"
args=(--blocks "${BLOCKS:-3}" --block-steps "${BLOCK_STEPS:-20}"
      --samples "${SAMPLES:-8192}" --eval-samples "${EVAL_SAMPLES:-16384}" --order-samples "${ORDER_SAMPLES:-2048}"
      --chains "${CHAINS:-32}" --threads "${SLURM_CPUS_PER_TASK:-3}" --micro "${SWEEP_SIZE:-124}"
      --thin "${THIN:-1}" --eval-thin "${EVAL_THIN:-2}" --burn "${BURN:-6}" --eval-burn "${EVAL_BURN:-96}"
      --raw-burn "${RAW_BURN:-64}" --lr "${LR:-0.003}" --shift "${SHIFT:-0.1}" --lr-decay "${LR_DECAY:-0.8}"
      --sr-mixed-iterations "${SR_MIXED_ITERATIONS:-0}" --sr-precondition-rank "${SR_PRECONDITION_RANK:-64}"
      --max-mib "${MAX_MIB:-8192}" --correction-span "${CORRECTION_SPAN:-1}" --seed "${RNG_SEED:-638271}")
if [[ -n "${PLAN_PATH:-}" ]];then
    idx="${SLURM_ARRAY_TASK_ID:-0}";args+=(--plan "$PLAN_PATH" --index "$idx" --output "$OUT_ROOT/candidate_$idx")
else
    : "${SOURCE_RUN:?Set SOURCE_RUN or PLAN_PATH}";args+=(--source "$SOURCE_RUN" --output "$OUT_ROOT")
fi
if [[ -n "${RESTART_RISE_SIGMA:-}" ]];then args+=(--restart-rise-sigma "$RESTART_RISE_SIGMA" --restart-lr-factor "${RESTART_LR_FACTOR:-0.5}");fi
if [[ "${RELEASE_CHART:-0}" == 1 ]];then args+=(--release-chart);fi
if [[ -n "${SR_PARAMETER_ROW_RANK:-}" ]]; then args+=(--sr-parameter-row-rank "$SR_PARAMETER_ROW_RANK"); fi
python -u ed_benchmark/vmc_zeroT/refine_vmc_competitor.py "${args[@]}"
