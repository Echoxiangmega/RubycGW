#!/bin/bash
#SBATCH -J periodic72-hybrid
#SBATCH --array=0-31
#SBATCH --cpus-per-task=3
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/periodic72_hybrid_%A_%a.log
set -euo pipefail
# Launch from repository root; one raw seed per array index, all V in that task.
cd "${REPO:-$PWD}"
if [[ -n "${CONDA_BASE:-}" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
code=ed_benchmark/vmc_zeroT/run_periodic72_hybrid_vscan.py
L1="${L1:-2}"; L2="${L2:-2}"
threads="${SLURM_CPUS_PER_TASK:-3}"
idx="${SLURM_ARRAY_TASK_ID:-0}"
: "${OUT_ROOT:=results/periodic72_hybrid_${L1}x${L2}}"
read -r -a seeds <<< "${PRESET_SEEDS:-normal sd isd ps_co_even ps_co_odd lc_same lc_opposite sdw pf_s pf_dplus pf_dxy pf_dx2y2}"
args=(--L1 "$L1" --L2 "$L2" --t "${T:-1}" --t1 "${T1:--0.5}" --t2 "${T2:-0.5}"
      --seeds "${seeds[@]}" --random-seeds "${RANDOM_SEEDS:-20}" --random-kind "${RANDOM_KIND:-mixed}"
      --rng-seed "${RNG_SEED:-2026}" --seed-amplitude "${SEED_AMPLITUDE:-0.09}" --jitter "${JITTER:-0.01}"
      --seed-index "$idx" --scan-mode "${SCAN_MODE:-continuation}" --direction "${DIRECTION:-down}"
      --threads "$threads" --sr-blas-threads "${SR_BLAS_THREADS:-$threads}"
      --sr-precondition-rank "${SR_PRECONDITION_RANK:-64}" --batch "${BATCH:-64}" --max-mib "${MAX_MIB:-8192}"
      --raw-steps "${RAW_STEPS:-120}" --continuation-steps "${CONT_STEPS:-80}"
      --raw-samples "${RAW_SAMPLES:-2048}" --raw-lr "${RAW_LR:-0.02}" --raw-shift "${RAW_SHIFT:-0.05}"
      --translation-steps "${TRANSLATION_STEPS:-24}" --point-steps "${POINT_STEPS:-24}"
      --tr-steps "${TR_STEPS:-24}" --release-steps "${RELEASE_STEPS:-12}" --release-jitter "${RELEASE_JITTER:-0.005}"
      --momentum "${MOMENTUM:-gamma}" --point "${POINT:-c3}" --phase "${PHASE:-0}"
      --samples "${SAMPLES:-2048}" --eval-samples "${EVAL_SAMPLES:-4096}" --order-samples "${ORDER_SAMPLES:-2048}"
      --chains "${CHAINS:-32}" --micro "${SWEEP_SIZE:-55}" --thin "${THIN:-2}" --eval-thin "${EVAL_THIN:-4}"
      --burn "${BURN:-6}" --eval-burn "${EVAL_BURN:-96}" --raw-burn "${RAW_BURN:-64}"
      --lr "${LR:-0.01}" --shift "${SHIFT:-0.05}" --correction-span "${CORRECTION_SPAN:-1}"
      --probes "${PROBES:-0}" --full-from "${FULL_FROM:-0}"
      --basis "${BASIS:-ab}" --intermediate-basis "${INTERMEDIATE_BASIS:-off}" --raw-basis "${RAW_BASIS:-off}"
      --correlation-probes "${CORRELATION_PROBES:-0}" --order-probes "${ORDER_PROBES:-0}"
      --x-order "${X_ORDER:-S_LC_opposite}" --y-order "${Y_ORDER:-CO_ps_xy_qmax}"
      --scan-root "${SCAN_ROOT:-$OUT_ROOT}" --output "$OUT_ROOT/task_$idx")
if [[ -n "${NF:-}" ]]; then args+=(--nf "$NF"); else args+=(--filling "${FILLING:-11/36}"); fi
if [[ "${TR:-1}" == 0 ]]; then args+=(--no-tr); fi
if [[ "${AUTO_SCAN:-1}" == 0 ]]; then args+=(--no-auto-scan); fi
if [[ -n "${SR_SCRATCH_DIR:-}" ]]; then args+=(--sr-scratch-dir "$SR_SCRATCH_DIR"); fi
if [[ -n "${START_PERIODIC_RUN:-}" ]]; then args+=(--start-periodic-run "$START_PERIODIC_RUN"); fi
if [[ -n "${V_VALUES:-}${V:-}" ]]; then
    if [[ -n "${V_MIN:-}${V_MAX:-}${V_STEP:-}" ]]; then echo 'Choose V_VALUES or V range' >&2;exit 2;fi
    read -r -a values <<< "${V_VALUES:-$V}"
    args+=(--V-values "${values[@]}")
else
    args+=(--V-min "${V_MIN:-1.5}" --V-max "${V_MAX:-4}" --V-step "${V_STEP:-0.2}")
fi
if [[ "${PLAN_ONLY:-0}" == 1 ]]; then
    python -u "$code" "${args[@]}" --list-seeds
    exit
fi
python -u "$code" "${args[@]}"
