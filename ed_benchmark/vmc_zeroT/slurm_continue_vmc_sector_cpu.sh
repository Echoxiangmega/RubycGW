#!/bin/bash
#SBATCH -J vmc-sector-cont
#SBATCH --array=0-0
#SBATCH --cpus-per-task=3
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/vmc_sector_cont_%A_%a.log
set -euo pipefail
cd "${REPO:-$PWD}"
if [[ -n "${CONDA_BASE:-}" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${OUT_ROOT:?Set a new OUT_ROOT}"
if [[ -n "${SOURCE_RUN:-}" && -n "${PLAN_PATH:-}" ]] || [[ -z "${SOURCE_RUN:-}${PLAN_PATH:-}" ]]; then
    echo "Choose SOURCE_RUN or PLAN_PATH" >&2; exit 2
fi
args=(--output "$OUT_ROOT" --steps "${STEPS:-40}"
      --threads "${SLURM_CPUS_PER_TASK:-3}" --samples "${SAMPLES:-8192}"
      --chains "${CHAINS:-32}" --eval-samples "${EVAL_SAMPLES:-65536}"
      --order-samples "${ORDER_SAMPLES:-16384}" --micro "${SWEEP_SIZE:-124}"
      --thin "${THIN:-1}" --eval-thin "${EVAL_THIN:-2}"
      --burn "${BURN:-6}" --raw-burn "${RAW_BURN:-64}" --eval-burn "${EVAL_BURN:-96}"
      --lr "${LR:-0.01}" --shift "${SHIFT:-0.05}" --control "${CONTROL:-energy}"
      --sr-mixed-iterations "${SR_MIXED_ITERATIONS:-0}" --sr-precondition-rank "${SR_PRECONDITION_RANK:-64}"
      --max-mib "${MAX_MIB:-8192}" --correction-span "${CORRECTION_SPAN:-1}"
      --check-initial-samples "${CHECK_INITIAL_SAMPLES:-0}" --seed "${RNG_SEED:-93021}")
if [[ "${REFINE_SAME_V:-0}" == 1 ]]; then
    if [[ -n "${TARGET_V:-}${V_VALUES:-}" ]]; then echo "Choose REFINE_SAME_V or TARGET_V/V_VALUES" >&2;exit 2;fi
    args+=(--same-v)
else
    if [[ -n "${TARGET_V:-}" && -n "${V_VALUES:-}" ]] || [[ -z "${TARGET_V:-}${V_VALUES:-}" ]]; then
        echo "Choose TARGET_V or V_VALUES" >&2; exit 2
    fi
    if [[ -n "${V_VALUES:-}" ]]; then
        read -r -a vals <<< "$V_VALUES"
        args+=(--V-values "${vals[@]}")
    else
        args+=(--target-v "$TARGET_V")
    fi
fi
if [[ -n "${SOURCE_RUN:-}" ]]; then
    args+=(--source "$SOURCE_RUN")
else
    args+=(--plan "$PLAN_PATH" --index "${SLURM_ARRAY_TASK_ID:-0}")
fi
if [[ "${RELEASE_CHART:-0}" == 1 ]]; then args+=(--release-chart); fi
if [[ -n "${CONTROL_SUBSET_SAMPLES:-}" ]];then args+=(--control-subset-samples "$CONTROL_SUBSET_SAMPLES" --control-subset-sigma "${CONTROL_SUBSET_SIGMA:-4}");fi
if [[ "${CONTROL_SUBSET_PROGRESSIVE:-0}" == 1 ]]; then args+=(--control-subset-progressive); fi
if [[ -n "${VAP_OVERLAP_FRACTION:-}" ]]; then args+=(--projected-overlap-fraction "$VAP_OVERLAP_FRACTION");fi
if [[ -n "${SR_PARAMETER_ROW_RANK:-}" ]]; then args+=(--sr-parameter-row-rank "$SR_PARAMETER_ROW_RANK"); fi
python -u ed_benchmark/vmc_zeroT/continue_vmc_sector.py "${args[@]}"
