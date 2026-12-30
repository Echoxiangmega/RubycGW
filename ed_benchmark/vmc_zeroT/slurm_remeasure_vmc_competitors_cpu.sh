#!/bin/bash
#SBATCH -J vmc-remeasure
#SBATCH --array=0-0
#SBATCH --cpus-per-task=3
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/vmc_remeasure_%A_%a.log
set -euo pipefail
cd "${REPO:-$PWD}"
if [[ -n "${CONDA_BASE:-}" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${PLAN_PATH:?Set PLAN_PATH to a frozen candidate plan}"
: "${OUT_ROOT:=results/vmc_remeasure}"
if [[ "${MEASURE_ORDERS:-0}" == 1 ]]; then
    args=(--plan "$PLAN_PATH" --index "${SLURM_ARRAY_TASK_ID:-0}" --output "$OUT_ROOT"
          --tag "${ORDER_TAG:-default}" --samples "${ORDER_SAMPLES:-16384}"
          --chains "${CHAINS:-32}" --threads "${SLURM_CPUS_PER_TASK:-3}"
          --micro "${ORDER_SWEEP_SIZE:-248}" --thin "${ORDER_THIN:-2}"
          --burn "${ORDER_BURN:-96}" --raw-burn "${RAW_BURN:-64}"
          --global-probability "${GLOBAL_PROBABILITY:-0.01}" --correction-span "${ORDER_CORRECTION_SPAN:-2}"
          --rng-seed "${ORDER_RNG_SEED:-813029}" --correlation-engine "${CORRELATION_ENGINE:-auto}")
    if [[ -n "${BALANCED_PROBABILITY:-}" ]]; then args+=(--balanced-probability "$BALANCED_PROBABILITY"); fi
    if [[ "${ORDER_ENERGY:-0}" == 1 ]]; then args+=(--energy);fi
    if [[ "${COMPETITION_ONLY:-0}" == 1 ]]; then args+=(--competition-only);fi
    exec python -u ed_benchmark/vmc_zeroT/remeasure_vmc_competitors.py orders "${args[@]}"
fi
args=(--plan "$PLAN_PATH" --index "${SLURM_ARRAY_TASK_ID:-0}" --output "$OUT_ROOT"
     --samples "${EVAL_SAMPLES:-262144}" --chunk-samples "${CHUNK_SAMPLES:-8192}"
     --chains "${CHAINS:-32}" --threads "${SLURM_CPUS_PER_TASK:-3}" --micro "${SWEEP_SIZE:-124}"
     --thin "${EVAL_THIN:-2}" --burn "${EVAL_BURN:-96}" --raw-burn "${RAW_BURN:-64}"
     --global-probability "${GLOBAL_PROBABILITY:-0.01}" --correction-span "${CORRECTION_SPAN:-1}"
     --rng-seed "${EVAL_RNG_SEED:-921033}" --max-chunks "${MAX_CHUNKS:-0}")
if [[ -n "${BALANCED_PROBABILITY:-}" ]]; then args+=(--balanced-probability "$BALANCED_PROBABILITY"); fi
if [[ "${WITH_V_SLOPE:-0}" == 1 ]]; then args+=(--with-v-slope);fi
python -u ed_benchmark/vmc_zeroT/remeasure_vmc_competitors.py run "${args[@]}"
