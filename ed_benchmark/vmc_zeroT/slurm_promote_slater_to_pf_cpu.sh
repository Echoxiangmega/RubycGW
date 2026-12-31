#!/bin/bash
#SBATCH -J slater-to-pf
#SBATCH --cpus-per-task=3
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/slater_to_pf_%j.log
set -euo pipefail
cd "${REPO:-$PWD}"
if [[ -n "${CONDA_BASE:-}" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${OUT_ROOT:?Set a new OUT_ROOT}"
args=(--output "$OUT_ROOT" --threads "${SLURM_CPUS_PER_TASK:-3}"
      --steps "${STEPS:-60}" --samples "${SAMPLES:-8192}" --eval-samples "${EVAL_SAMPLES:-65536}"
      --chains "${CHAINS:-32}" --micro "${SWEEP_SIZE:-124}" --thin "${THIN:-1}" --eval-thin "${EVAL_THIN:-2}"
      --lr "${LR:-0.01}" --shift "${SHIFT:-0.05}" --eval-burn "${EVAL_BURN:-96}" --raw-burn "${RAW_BURN:-64}"
      --seed "${RNG_SEED:-929011}" --sr-precondition-rank "${SR_PRECONDITION_RANK:-64}" --sr-mixed-iterations "${SR_MIXED_ITERATIONS:-0}" --max-mib "${MAX_MIB:-8192}")
if [[ -n "${PROMOTION_PLAN:-}" ]]; then
    [[ -z "${SOURCE_RUN:-}" ]] || { echo 'Choose single SOURCE_RUN or PROMOTION_PLAN' >&2; exit 2; }
    args+=(--plan "$PROMOTION_PLAN" --index "${SLURM_ARRAY_TASK_ID:-0}")
else
    : "${SOURCE_RUN:?Set SOURCE_RUN or PROMOTION_PLAN}"
    args+=("$SOURCE_RUN")
fi
if [[ "${RESUME:-0}" == 1 ]]; then args+=(--resume);fi
if [[ -n "${VAP_OVERLAP_FRACTION:-}" ]]; then args+=(--projected-overlap-fraction "$VAP_OVERLAP_FRACTION");fi
if [[ "${ALL_SECTORS:-0}" == 1 ]]; then
    args+=(--all-sectors --sector-budget "${SECTOR_BUDGET:-2}" --screen-samples "${SECTOR_SCREEN_SAMPLES:-4096}"
           --order-samples "${ORDER_SAMPLES:-16384}" --intermediate-order-samples "${INTERMEDIATE_ORDER_SAMPLES:-2048}")
fi
if [[ "${EXPORT_ONLY:-0}" == 1 ]]; then args+=(--export-only);fi
if [[ "${AUDIT_ONLY:-0}" == 1 ]]; then args+=(--audit-only);fi
if [[ -n "${OCCUPIED_ROTATION_SEED:-}" ]]; then args+=(--occupied-rotation-seed "$OCCUPIED_ROTATION_SEED"); fi
if [[ -n "${SR_PARAMETER_ROW_RANK:-}" ]]; then args+=(--sr-parameter-row-rank "$SR_PARAMETER_ROW_RANK"); fi
python -u ed_benchmark/vmc_zeroT/promote_slater_to_pf.py "${args[@]}"
