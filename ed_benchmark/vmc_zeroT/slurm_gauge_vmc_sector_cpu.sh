#!/bin/bash
#SBATCH -J gauge-vap
#SBATCH --cpus-per-task=3
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/gauge_vap_%j.log
set -euo pipefail
cd "${REPO:-$PWD}"
if [[ -n "${CONDA_BASE:-}" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${SOURCE_RUN:?Set SOURCE_RUN}" "${OUT_ROOT:?Set OUT_ROOT}" "${MOMENTUM:?Set MOMENTUM}" "${POINT:?Set signed sg_* POINT}"
args=(--source "$SOURCE_RUN" --output "$OUT_ROOT" --momentum "$MOMENTUM" --point "$POINT"
      --steps "${STEPS:-40}" --samples "${SAMPLES:-8192}" --eval-samples "${EVAL_SAMPLES:-16384}"
      --order-samples "${ORDER_SAMPLES:-8192}" --quantum-samples "${QUANTUM_SAMPLES:-128}"
      --chains "${CHAINS:-32}" --threads "${SLURM_CPUS_PER_TASK:-3}"
      --micro "${SWEEP_SIZE:-124}" --thin "${THIN:-1}" --eval-thin "${EVAL_THIN:-2}"
      --burn "${BURN:-6}" --raw-burn "${RAW_BURN:-64}" --eval-burn "${EVAL_BURN:-96}"
      --lr "${LR:-0.01}" --shift "${SHIFT:-0.05}" --phase "${PHASE:-0}" --seed "${RNG_SEED:-2026}"
      --sr-mixed-iterations "${SR_MIXED_ITERATIONS:-0}" --sr-precondition-rank "${SR_PRECONDITION_RANK:-64}"
      --max-mib "${MAX_MIB:-8192}" --correction-span "${CORRECTION_SPAN:-1}")
if [[ "${TR:-0}" == 1 ]];then args+=(--tr);fi
if [[ "${RELEASE_CHART:-0}" == 1 ]];then args+=(--release-chart --jitter "${JITTER:-0}");fi
if [[ -n "${SR_PARAMETER_ROW_RANK:-}" ]]; then args+=(--sr-parameter-row-rank "$SR_PARAMETER_ROW_RANK"); fi
python -u ed_benchmark/vmc_zeroT/run_gauge_vmc_sector.py "${args[@]}"
