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
      --sr-precondition-rank "${SR_PRECONDITION_RANK:-64}" --sr-parameter-row-rank "${SR_PARAMETER_ROW_RANK:-0}" --sr-mixed-iterations "${SR_MIXED_ITERATIONS:-0}" --batch "${BATCH:-64}" --max-mib "${MAX_MIB:-8192}"
      --raw-steps "${RAW_STEPS:-${ANCHOR_ITER:-120}}" --continuation-steps "${CONT_STEPS:-${CONT_ITER:-80}}"
      --raw-samples "${RAW_SAMPLES:-2048}" --raw-schedule "${RAW_SCHEDULE:-four-stage-decay}"
      --lr-decay-parts "${LR_DECAY_PARTS:-5}" --lr-decay-factor "${LR_DECAY_FACTOR:-0.8409}"
      --translation-steps "${TRANSLATION_STEPS:-24}" --point-steps "${POINT_STEPS:-24}"
      --tr-steps "${TR_STEPS:-24}" --release-steps "${RELEASE_STEPS:-12}" --release-jitter "${RELEASE_JITTER:-0.005}"
      --sector-mode "${SECTOR_MODE:-all}" --sector-screen-samples "${SECTOR_SCREEN_SAMPLES:-1024}"
      --sector-budget "${SECTOR_BUDGET:-2}" --intermediate-order-samples "${INTERMEDIATE_ORDER_SAMPLES:-2048}"
      --momentum "${MOMENTUM:-gamma}" --point "${POINT:-c3}" --phase "${PHASE:-0}"
      --samples "${SAMPLES:-2048}" --eval-samples "${EVAL_SAMPLES:-4096}" --order-samples "${ORDER_SAMPLES:-2048}"
      --chains "${CHAINS:-32}" --micro "${VAP_SWEEP_SIZE:-${SWEEP_SIZE:-55}}" --thin "${VAP_THIN:-${THIN:-2}}" --eval-thin "${EVAL_THIN:-4}"
      --burn "${BURN:-6}" --eval-burn "${EVAL_BURN:-96}" --raw-burn "${RAW_BURN:-64}"
      --lr "${LR:-0.01}" --shift "${SHIFT:-0.05}" --correction-span "${CORRECTION_SPAN:-1}"
      --probes "${PROBES:-0}" --full-from "${FULL_FROM:-0}"
      --basis "${BASIS:-ab}" --intermediate-basis "${INTERMEDIATE_BASIS:-off}" --raw-basis "${RAW_BASIS:-off}"
      --correlation-probes "${CORRELATION_PROBES:-0}" --order-probes "${ORDER_PROBES:-0}"
      --x-order "${X_ORDER:-S_LC_opposite}" --y-order "${Y_ORDER:-CO_ps_xy_qmax}"
      --scan-root "${SCAN_ROOT:-$OUT_ROOT}" --output "$OUT_ROOT/task_$idx")
# Only raw updates follow this schedule; projection and release still use LR/SHIFT.
# Optional familiar controls from the older four-stage fullpf script.
for name in RAW_LR RAW_SHIFT ANCHOR_SWITCH1 ANCHOR_SWITCH2 ANCHOR_SWITCH3 CONT_SWITCH1 CONT_SWITCH2 CONT_SWITCH3 \
    ANCHOR_LR ANCHOR_LR_MID ANCHOR_LR_TRANSITION ANCHOR_LR_REFINE CONT_LR CONT_LR_MID CONT_LR_TRANSITION CONT_LR_REFINE \
    ANCHOR_SHIFT ANCHOR_SHIFT_MID ANCHOR_SHIFT_TRANSITION ANCHOR_SHIFT_REFINE CONT_SHIFT CONT_SHIFT_MID CONT_SHIFT_TRANSITION CONT_SHIFT_REFINE \
    TRAIN_SAMPLES_EARLY TRAIN_SAMPLES_LATE TRAIN_SAMPLES_TRANSITION TRAIN_SAMPLES_REFINE; do
    if [[ -n "${!name:-}" ]]; then
        option="${name,,}"; args+=("--${option//_/-}" "${!name}")
    fi
done
if [[ -n "${SECTOR_STEPS:-}" ]]; then args+=(--sector-steps "$SECTOR_STEPS"); fi
if [[ "${FINAL_CONTINUATION:-0}" == 1 ]]; then args+=(--final-continuation); fi
if [[ -n "${FINAL_CONTINUATION_STEPS:-}" ]]; then args+=(--final-continuation-steps "$FINAL_CONTINUATION_STEPS"); fi
if [[ -n "${ORDER_SWEEP_SIZE:-}" ]]; then args+=(--order-micro "$ORDER_SWEEP_SIZE"); fi
if [[ -n "${ORDER_THIN:-}" ]]; then args+=(--order-thin "$ORDER_THIN"); fi
if [[ "${ORDER_COMPETITION_ONLY:-0}" == 1 ]]; then args+=(--order-competition-only); fi
if [[ "${RAW_COMPETITION_ONLY:-0}" == 1 ]]; then args+=(--raw-competition-only); fi
if [[ -n "${RAW_ORDER_SAMPLES:-}" ]]; then args+=(--raw-order-samples "$RAW_ORDER_SAMPLES"); fi
if [[ -n "${RAW_SWEEP_SIZE:-}" ]]; then args+=(--raw-micro "$RAW_SWEEP_SIZE"); fi
if [[ -n "${RAW_THIN:-}" ]]; then args+=(--raw-thin "$RAW_THIN"); fi
if [[ -n "${RAW_SR_MIXED_ITERATIONS:-}" ]]; then args+=(--raw-sr-mixed-iterations "$RAW_SR_MIXED_ITERATIONS"); fi
if [[ "${SR_MIXED_DUAL:-0}" == 1 ]]; then args+=(--sr-mixed-dual); fi
if [[ -n "${RAW_SR_MIXED_DUAL:-}" ]]; then
    if [[ "$RAW_SR_MIXED_DUAL" == 1 ]]; then args+=(--raw-sr-mixed-dual)
    elif [[ "$RAW_SR_MIXED_DUAL" == 0 ]]; then args+=(--no-raw-sr-mixed-dual)
    else echo 'RAW_SR_MIXED_DUAL must be 0 or 1' >&2; exit 2; fi
fi
if [[ -n "${RAW_SR_PARAMETER_ROW_RANK:-}" ]]; then args+=(--raw-sr-parameter-row-rank "$RAW_SR_PARAMETER_ROW_RANK"); fi
if [[ -n "${RAW_OVERLAP_FRACTION:-}" ]]; then args+=(--raw-overlap-fraction "$RAW_OVERLAP_FRACTION"); fi
if [[ -n "${IRREP_START_TRIALS:-}" ]]; then args+=(--irrep-start-trials "$IRREP_START_TRIALS"); fi
if [[ "${OPTIMAL_TR_PHASE:-0}" == 1 ]]; then args+=(--optimal-tr-phase);fi
if [[ "${GAUGE_SECTORS:-0}" == 1 ]]; then args+=(--gauge-sectors);fi
if [[ -n "${CONTROL_SUBSET_SAMPLES:-}" ]]; then args+=(--control-subset-samples "$CONTROL_SUBSET_SAMPLES" --control-subset-sigma "${CONTROL_SUBSET_SIGMA:-4}"); fi
if [[ "${CONTROL_SUBSET_PROGRESSIVE:-0}" == 1 ]]; then args+=(--control-subset-progressive); fi
if [[ -n "${SECTOR_SCREEN_METHOD:-}" ]]; then args+=(--sector-screen-method "$SECTOR_SCREEN_METHOD"); fi
if [[ -n "${TR_PHASE_BUDGET:-}" ]]; then args+=(--tr-phase-budget "$TR_PHASE_BUDGET"); fi
if [[ -n "${VAP_OVERLAP_FRACTION:-}" ]]; then args+=(--projected-overlap-fraction "$VAP_OVERLAP_FRACTION");fi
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
