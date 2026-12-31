#!/bin/bash
#SBATCH -J slater-sector
#SBATCH --array=0-28
#SBATCH --cpus-per-task=3
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/slater_sector_%A_%a.log
set -euo pipefail
cd "${REPO:-$PWD}"
if [[ -n "${CONDA_BASE:-}" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
code=ed_benchmark/vmc_zeroT/run_slater_symmetry_vscan.py
L1="${L1:-2}"; L2="${L2:-1}"; idx="${SLURM_ARRAY_TASK_ID:-0}"
threads="${SLURM_CPUS_PER_TASK:-3}"
: "${OUT_ROOT:=results/slater_symmetry_${L1}x${L2}}"
read -r -a seeds <<< "${PRESET_SEEDS:-normal sd isd ps_co_even ps_co_odd lc_same lc_opposite sdw}"
args=(--L1 "$L1" --L2 "$L2" --t "${T:-1}" --t1 "${T1:--0.5}" --t2 "${T2:-0.5}"
      --seeds "${seeds[@]}" --random-seeds "${RANDOM_SEEDS:--1}" --seed-index "$idx"
      --rng-seed "${RNG_SEED:-2026}" --seed-amplitude "${SEED_AMPLITUDE:-0.09}"
      --random-amplitude "${RANDOM_AMPLITUDE:-0.5}" --jitter "${JITTER:-0.01}"
      --scan-mode "${SCAN_MODE:-continuation}" --direction "${DIRECTION:-down}"
      --threads "$threads" --sr-blas-threads "${SR_BLAS_THREADS:-$threads}"
      --sr-precondition-rank "${SR_PRECONDITION_RANK:-64}" --sr-parameter-row-rank "${SR_PARAMETER_ROW_RANK:-0}" --sr-mixed-iterations "${SR_MIXED_ITERATIONS:-0}" --max-mib "${MAX_MIB:-8192}"
      --raw-chart "${RAW_CHART:-full}" --release-steps "${RELEASE_STEPS:-24}" --release-jitter "${RELEASE_JITTER:-0.005}"
      --raw-steps "${RAW_STEPS:-200}" --continuation-steps "${CONT_STEPS:-100}"
      --raw-samples "${RAW_SAMPLES:-8192}" --raw-schedule "${RAW_SCHEDULE:-four-stage-decay}"
      --lr-decay-parts "${LR_DECAY_PARTS:-5}" --lr-decay-factor "${LR_DECAY_FACTOR:-0.8409}"
      --sector-mode "${SECTOR_MODE:-all}" --sector-budget "${SECTOR_BUDGET:-2}"
      --sector-steps "${SECTOR_STEPS:-90}" --sector-screen-samples "${SECTOR_SCREEN_SAMPLES:-4096}"
      --tr-steps "${TR_STEPS:-40}" --samples "${SAMPLES:-8192}" --eval-samples "${EVAL_SAMPLES:-16384}"
      --order-samples "${ORDER_SAMPLES:-16384}" --quantum-samples "${QUANTUM_SAMPLES:-128}" --intermediate-order-samples "${INTERMEDIATE_ORDER_SAMPLES:-2048}" --chains "${CHAINS:-32}" --micro "${VAP_SWEEP_SIZE:-${SWEEP_SIZE:-55}}"
      --thin "${VAP_THIN:-${THIN:-1}}" --eval-thin "${EVAL_THIN:-2}" --burn "${BURN:-6}"
      --eval-burn "${EVAL_BURN:-96}" --raw-burn "${RAW_BURN:-64}"
      --lr "${LR:-0.01}" --shift "${SHIFT:-0.05}" --correction-span "${CORRECTION_SPAN:-1}"
      --global-probability "${GLOBAL_PROBABILITY:-0.01}" --balanced-probability "${BALANCED_PROBABILITY:-0}" --backflow "${BACKFLOW:-bond}"
      --jastrow-shells "${JASTROW_SHELLS:-4}" --control "${CONTROL:-energy}"
      --correlation-engine "${CORRELATION_ENGINE:-auto}"
      --scan-root "$OUT_ROOT" --output "$OUT_ROOT/task_$idx")
for name in RAW_LR RAW_SHIFT ANCHOR_SWITCH1 ANCHOR_SWITCH2 ANCHOR_SWITCH3 CONT_SWITCH1 CONT_SWITCH2 CONT_SWITCH3 \
    ANCHOR_LR ANCHOR_LR_MID ANCHOR_LR_TRANSITION ANCHOR_LR_REFINE CONT_LR CONT_LR_MID CONT_LR_TRANSITION CONT_LR_REFINE \
    ANCHOR_SHIFT ANCHOR_SHIFT_MID ANCHOR_SHIFT_TRANSITION ANCHOR_SHIFT_REFINE CONT_SHIFT CONT_SHIFT_MID CONT_SHIFT_TRANSITION CONT_SHIFT_REFINE \
    TRAIN_SAMPLES_EARLY TRAIN_SAMPLES_LATE TRAIN_SAMPLES_TRANSITION TRAIN_SAMPLES_REFINE; do
    if [[ -n "${!name:-}" ]]; then option="${name,,}"; args+=("--${option//_/-}" "${!name}"); fi
done
if [[ "${COMPETITION_ONLY:-${GAUGE_SECTORS:-0}}" == 1 ]]; then args+=(--competition-only); fi
if [[ "${GAUGE_SECTORS:-0}" == 1 ]]; then args+=(--gauge-sectors);fi
if [[ -n "${ORDER_SWEEP_SIZE:-}" ]]; then args+=(--order-micro "$ORDER_SWEEP_SIZE"); fi
if [[ -n "${ORDER_THIN:-}" ]]; then args+=(--order-thin "$ORDER_THIN"); fi
if [[ -n "${RAW_SWEEP_SIZE:-}" ]]; then args+=(--raw-micro "$RAW_SWEEP_SIZE"); fi
if [[ -n "${RAW_THIN:-}" ]]; then args+=(--raw-thin "$RAW_THIN"); fi
if [[ -n "${RAW_SR_MIXED_ITERATIONS:-}" ]]; then args+=(--raw-sr-mixed-iterations "$RAW_SR_MIXED_ITERATIONS"); fi
if [[ -n "${RAW_SR_PARAMETER_ROW_RANK:-}" ]]; then args+=(--raw-sr-parameter-row-rank "$RAW_SR_PARAMETER_ROW_RANK"); fi
if [[ -n "${RAW_OVERLAP_FRACTION:-}" ]]; then args+=(--raw-overlap-fraction "$RAW_OVERLAP_FRACTION"); fi
if [[ -n "${IRREP_START_TRIALS:-}" ]]; then args+=(--irrep-start-trials "$IRREP_START_TRIALS"); fi
if [[ "${OPTIMAL_TR_PHASE:-0}" == 1 ]]; then args+=(--optimal-tr-phase);fi
if [[ -n "${CONTROL_SUBSET_SAMPLES:-}" ]]; then args+=(--control-subset-samples "$CONTROL_SUBSET_SAMPLES" --control-subset-sigma "${CONTROL_SUBSET_SIGMA:-4}"); fi
if [[ "${CONTROL_SUBSET_PROGRESSIVE:-0}" == 1 ]]; then args+=(--control-subset-progressive); fi
if [[ -n "${SECTOR_LABELS:-}" ]];then read -r -a labels <<< "$SECTOR_LABELS";args+=(--sector-labels "${labels[@]}");fi
if [[ -n "${SECTOR_SCREEN_METHOD:-}" ]]; then args+=(--sector-screen-method "$SECTOR_SCREEN_METHOD"); fi
if [[ -n "${TR_PHASE_BUDGET:-}" ]]; then args+=(--tr-phase-budget "$TR_PHASE_BUDGET"); fi
if [[ -n "${VAP_OVERLAP_FRACTION:-}" ]]; then args+=(--projected-overlap-fraction "$VAP_OVERLAP_FRACTION");fi
if [[ -n "${NF:-}" ]]; then args+=(--nf "$NF"); else args+=(--filling "${FILLING:-11/36}"); fi
if [[ -n "${RAW_ORDER_SAMPLES:-}" ]]; then args+=(--raw-order-samples "$RAW_ORDER_SAMPLES"); fi
if [[ "${LOCAL_FILTER:-0}" == 1 ]]; then args+=(--local-filter); fi
if [[ "${GLOBAL_FILTER:-0}" == 1 ]]; then args+=(--global-filter); fi
if [[ "${TR:-1}" == 0 ]]; then args+=(--no-tr); fi
if [[ "${AUTO_SCAN:-1}" == 0 ]]; then args+=(--no-auto-scan); fi
if [[ -n "${START_LEGACY_ROOT:-}" ]]; then args+=(--start-legacy-root "$START_LEGACY_ROOT"); fi
if [[ -n "${START_RAW_ROOT:-}" ]]; then args+=(--start-raw-root "$START_RAW_ROOT/task_$idx"); fi
if [[ -n "${V_VALUES:-}${V:-}" ]]; then
    if [[ -n "${V_MIN:-}${V_MAX:-}${V_STEP:-}" ]]; then echo 'Choose V_VALUES or V range' >&2;exit 2;fi
    read -r -a values <<< "${V_VALUES:-$V}";args+=(--V-values "${values[@]}")
else args+=(--V-min "${V_MIN:-1.5}" --V-max "${V_MAX:-4}" --V-step "${V_STEP:-0.2}");fi
if [[ "${PLAN_ONLY:-0}" == 1 ]]; then python -u "$code" "${args[@]}" --list-seeds;exit;fi
python -u "$code" "${args[@]}"
