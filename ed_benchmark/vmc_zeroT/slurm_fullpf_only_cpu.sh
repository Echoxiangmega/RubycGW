#!/bin/bash
#SBATCH -J fullpf
#SBATCH --array=0-31
#SBATCH --cpus-per-task=3
#SBATCH --output=logs/fullpf_%A_%a.log
#SBATCH --partition=C064M0256G
#SBATCH --nodes=1
#SBATCH --qos=low

set -euo pipefail
# Run from repository root after mkdir -p logs. L1=L2=2 => Ns=288.
# Default 12 preset + 20 stratified branches: array 0-31.
# GEOMETRY=primitive L1=6 L2=6 FILLING=11/36 selects 216 sites, 66 particles.
REPO="${REPO:-$PWD}"
cd "$REPO"
if [[ -n "${CONDA_BASE:-}" ]]; then
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV:-rubycgw}"
fi
L1="${L1:-2}"; L2="${L2:-2}"
GEOMETRY="${GEOMETRY:-fullpf72}"
case "$GEOMETRY" in
  fullpf72) UNIT=72 ;;
  primitive) UNIT=6 ;;
  ring3) UNIT=18 ;;
  *) echo "Invalid GEOMETRY=$GEOMETRY" >&2; exit 2 ;;
esac
RANDOM_SEEDS="${RANDOM_SEEDS:-20}"
PRESET_SEEDS="${PRESET_SEEDS:-normal sd isd ps_co_even ps_co_odd lc_same lc_opposite sdw pf_s pf_dplus pf_dxy pf_dx2y2}"
read -r -a PRESET_LIST <<< "$PRESET_SEEDS"
if [[ -n "${NF:-}" ]]; then FILLING_ARGS=(--nf "$NF");
else FILLING_ARGS=(--filling "${FILLING:-1/4}"); fi
ARRAY_ID="${SLURM_ARRAY_TASK_ID:-0}"
LOOKUP=(python ed_benchmark/vmc_zeroT/run_fullpf_only_vscan.py
  --seeds "${PRESET_LIST[@]}" --random-seeds "$RANDOM_SEEDS")
if [[ -n "${SHELL_GRID:-}" ]]; then
  if [[ -n "${SHELL_INDEX:-}${SHELL_SECTOR:-}" ]]; then
    echo 'Choose SHELL_GRID or a single SHELL_SECTOR/SHELL_INDEX' >&2; exit 2
  fi
  read -r -a SECTORS <<< "$SHELL_GRID"
  LOOKUP+=(--list-shell-grid --geometry "$GEOMETRY" --L1 "$L1" --L2 "$L2" "${FILLING_ARGS[@]}"
    --t "${T:-1}" --t1 "${T1:--0.5}" --t2 "${T2:-0.5}" --random-kind "${RANDOM_KIND:-stratified}"
    --grid-sectors "${SECTORS[@]}" --grid-draws "${SHELL_DRAWS:-1}" --grid-seed "${GRID_SEED:-2026}")
  if [[ "${PLAN_ONLY:-0}" == 1 ]]; then "${LOOKUP[@]}"; exit; fi
  ROW=$("${LOOKUP[@]}" --grid-index "$ARRAY_ID")
  IFS=$'\t' read -r TASK INDEX SEED SHELL_SECTOR SHELL_INDEX TASKS <<< "$ROW"
  [[ "$TASK" == "$ARRAY_ID" && -n "$TASKS" ]] || { echo 'Invalid shell plan' >&2; exit 2; }
  if [[ -n "${OUT_ROOT:-}" ]]; then OUT_ROOT="$OUT_ROOT/shell${SHELL_SECTOR}_${SHELL_INDEX}"; fi
else
  if [[ "${PLAN_ONLY:-0}" == 1 ]]; then "${LOOKUP[@]}" --list-seeds; exit; fi
  LIST=$("${LOOKUP[@]}" --list-seeds)
  mapfile -t SEEDS < <(cut -f2 <<< "$LIST")
  INDEX=$ARRAY_ID
  TASKS=${#SEEDS[@]}
  if (( INDEX < 0 || INDEX >= TASKS )); then
    echo "Array index must be 0..$((TASKS-1))" >&2; exit 2
  fi
  SEED="${SEEDS[$INDEX]}"
fi
DIRECTION="${DIRECTION:-down}"
SCAN_MODE="${SCAN_MODE:-continuation}"
# Keep fresh launches separate from the legacy mixed/random scans.
FILL_TAG="${NF:-${FILLING:-1/4}}"
BG_TAG=""
if [[ "${PAIR_BACKGROUND:-normal}" != normal ]]; then BG_TAG="_bg_${PAIR_BACKGROUND}"; fi
OUT_ROOT="${OUT_ROOT:-$REPO/results/pf_${GEOMETRY}_${L1}x${L2}_n${FILL_TAG//\//-}_shell${SHELL_SECTOR:-auto}_${SHELL_INDEX:-0}${BG_TAG}}"
if [[ -n "${MC_SEED:-}" ]]; then OUT_ROOT="$OUT_ROOT/mc_$MC_SEED"; fi
OUT="$OUT_ROOT/$SCAN_MODE/$DIRECTION/seed_$SEED"
# Small inversions in the sampler are sensitive to nested BLAS threads.
# Allocate the CPU budget across chains and tune BLAS separately for SR.
export OPENBLAS_NUM_THREADS="${BLAS_THREADS:-1}"
export OMP_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export MKL_NUM_THREADS="$OPENBLAS_NUM_THREADS"
PF_THREADS="${PF_THREADS:-${SLURM_CPUS_PER_TASK:-3}}"
if (( UNIT * L1 * L2 >= 200 )) && [[ "${COMPACT_SR:-1}" == 1 ]]; then
  # Begin checked sample CG at 4096 real rows (2048 complex samples).
  # Keep the intermediate range eligible for Cholesky. The solver uses <=.
  SR_DUAL_MAX_ROWS="${SR_DUAL_MAX_ROWS:-4095}"
  SR_BLAS_THREADS="${SR_BLAS_THREADS:-$PF_THREADS}"
fi
if [[ -n "${V_VALUES:-}${V:-}" ]]; then
  if [[ -n "${V_MIN:-}${V_MAX:-}${V_STEP:-}" ]]; then
    echo 'Use V_VALUES or V_MIN/V_MAX/V_STEP, not both' >&2; exit 2
  fi
  read -r -a V_LIST <<< "${V_VALUES:-$V}"
  V_ARGS=(--V-values "${V_LIST[@]}")
else
  V_ARGS=(--V-min "${V_MIN:-1.5}" --V-max "${V_MAX:-3.5}" --V-step "${V_STEP:-0.2}")
fi
CMD=(python -u ed_benchmark/vmc_zeroT/run_fullpf_only_vscan.py
  --geometry "$GEOMETRY" --L1 "$L1" --L2 "$L2" "${FILLING_ARGS[@]}"
  --global-probability "${GLOBAL_PROBABILITY:-0.05}" --balanced-probability "${BALANCED_PROBABILITY:-0}"
  --sr-blas-threads "${SR_BLAS_THREADS:-0}"
  --pf-threads "$PF_THREADS" --pf-engine "${PF_ENGINE:-fused}"
  --pair-basis "${PAIR_BASIS:-ab}" --sc-origins "${SC_ORIGINS:-1}"
  --pair-background "${PAIR_BACKGROUND:-normal}" --pair-window "${PAIR_WINDOW:-0.15}" --shell-sector "${SHELL_SECTOR:-auto}" --shell-index "${SHELL_INDEX:-0}"
  --t "${T:-1}" --t1 "${T1:--0.5}" --t2 "${T2:-0.5}"
  "${V_ARGS[@]}" --direction "$DIRECTION" --scan-mode "$SCAN_MODE"
  --seeds "${PRESET_LIST[@]}" --random-seeds "$RANDOM_SEEDS"
  --random-kind "${RANDOM_KIND:-stratified}" --random-amplitude "${RANDOM_AMPLITUDE:-0.5}"
  --seed-index "$INDEX"
  --seed-amplitude "${SEED_AMPLITUDE:-0.09}" --jitter "${JITTER:-0.01}"
  --optimizer "${OPTIMIZER:-sr}" --backflow "${BACKFLOW:-bond}"
  --amplitude-kernel "${AMPLITUDE_KERNEL:-cached}"
  --kernel-backend "${KERNEL_BACKEND:-auto}" --derivative-kernel "${DERIVATIVE_KERNEL:-auto}"
  --sr-solver "${SR_SOLVER:-auto}" --sr-dual-max-rows "${SR_DUAL_MAX_ROWS:-4096}"
  --sr-preconditioner "${SR_PRECONDITIONER:-auto}" --sr-precondition-rank "${SR_PRECONDITION_RANK:-64}"
  --sr-shift "${SR_SHIFT:-0.05}" --cg-tol "${CG_TOL:-1e-6}" --cg-maxiter "${CG_MAXITER:-100}"
  --max-step-norm "${MAX_STEP_NORM:-0.5}" --max-jacobian-mib "${MAX_JACOBIAN_MIB:-32768}"
  --wavefunction-radius "${WAVEFUNCTION_RADIUS:-0.1}"
  --validation-fraction "${VALIDATION_FRACTION:-0.25}"
  --validation-sigma "${VALIDATION_SIGMA:-0}" --max-backtracks "${MAX_BACKTRACKS:-12}"
  --min-ess-fraction "${MIN_ESS_FRACTION:-0.3}"
  --eval-samples "${EVAL_SAMPLES:-16384}" --chains "${CHAINS:-32}"
  --burn "${BURN:-16}" --eval-burn "${EVAL_BURN:-128}" --thin "${THIN:-2}"
  --pair-samples "${PAIR_SAMPLES:-512}" --pair-origins "${PAIR_ORIGINS:-4}"
  --chunk-size "${CHUNK_SIZE:-32}" --progress-interval "${PROGRESS_INTERVAL:-150}"
  --log-level "${LOG_LEVEL:-compact}" --rng-seed "${RNG_SEED:-2026}" --output "$OUT"
  --schedule four-stage-decay --lr-decay-parts "${LR_DECAY_PARTS:-5}"
  --lr-decay-factor "${LR_DECAY_FACTOR:-0.8409}"
  --anchor-iter "${ANCHOR_ITER:-360}" --anchor-switch1 "${ANCHOR_SWITCH1:-120}"
  --anchor-switch2 "${ANCHOR_SWITCH2:-260}" --anchor-switch3 "${ANCHOR_SWITCH3:-320}"
  --cont-iter "${CONT_ITER:-220}" --cont-switch1 "${CONT_SWITCH1:-50}"
  --cont-switch2 "${CONT_SWITCH2:-120}" --cont-switch3 "${CONT_SWITCH3:-180}"
  --train-samples-early "${TRAIN_SAMPLES_EARLY:-1024}"
  --train-samples-late "${TRAIN_SAMPLES_LATE:-2048}"
  --train-samples-transition "${TRAIN_SAMPLES_TRANSITION:-4096}"
  --train-samples-refine "${TRAIN_SAMPLES_REFINE:-8192}"
  --anchor-lr "${ANCHOR_LR:-0.03}" --anchor-lr-mid "${ANCHOR_LR_MID:-0.02}"
  --anchor-lr-transition "${ANCHOR_LR_TRANSITION:-0.01}"
  --anchor-lr-refine "${ANCHOR_LR_REFINE:-0.005}"
  --cont-lr "${CONT_LR:-0.015}" --cont-lr-mid "${CONT_LR_MID:-0.0075}"
  --cont-lr-transition "${CONT_LR_TRANSITION:-0.00375}"
  --cont-lr-refine "${CONT_LR_REFINE:-0.001875}"
  --anchor-shift "${ANCHOR_SHIFT:-0.10}" --anchor-shift-mid "${ANCHOR_SHIFT_MID:-0.05}"
  --anchor-shift-transition "${ANCHOR_SHIFT_TRANSITION:-0.05}"
  --anchor-shift-refine "${ANCHOR_SHIFT_REFINE:-0.05}"
  --cont-shift "${CONT_SHIFT:-0.10}" --cont-shift-mid "${CONT_SHIFT_MID:-0.05}"
  --cont-shift-transition "${CONT_SHIFT_TRANSITION:-0.05}"
  --cont-shift-refine "${CONT_SHIFT_REFINE:-0.05}")
if [[ "${GLOBAL_FILTER:-0}" == 1 ]]; then CMD+=(--global-filter); fi
if [[ "${LOCAL_FILTER:-0}" == 1 ]]; then CMD+=(--local-filter); fi
if [[ -n "${MC_SEED:-}" ]]; then CMD+=(--mc-seed "$MC_SEED"); fi
if [[ "${PACKED_SR:-0}" == 1 ]]; then
  CMD+=(--packed-sr --packed-layout "${PACKED_LAYOUT:-active}" --packed-sr-min-samples "${PACKED_SR_MIN_SAMPLES:-1}")
fi
if [[ -n "${SR_SCRATCH_DIR:-}" ]]; then CMD+=(--sr-scratch-dir "$SR_SCRATCH_DIR"); fi
if [[ "${COMPACT_SR:-1}" == 0 ]]; then CMD+=(--no-compact-sr); fi
if [[ "${LEGACY_PAIRS:-1}" == 0 ]]; then CMD+=(--no-legacy-pairs); fi
if [[ -f "$OUT/settings.json" && "${RESUME:-auto}" != 0 ]]; then CMD+=(--resume); fi
if [[ "${SWEEP_SIZE:-auto}" != auto ]]; then CMD+=(--sweep-size "$SWEEP_SIZE"); fi
if [[ -n "${TIME_BUDGET:-}" ]]; then CMD+=(--time-budget "$TIME_BUDGET"); fi
# Optional full sequential symmetry restoration after each completed raw V
# point. The raw continuation path in V is unchanged.
if [[ "${RESTORE_SYMMETRY:-0}" == 1 ]]; then
  CMD+=(--restore-symmetry --sym-momentum "${SYM_MOMENTUM:-gamma}" --sym-point "${SYM_POINT:-A1}"
    --sym-translation-steps "${SYM_TRANSLATION_STEPS:-24}" --sym-point-steps "${SYM_POINT_STEPS:-24}"
    --sym-tr-steps "${SYM_TR_STEPS:-24}" --sym-phase "${SYM_PHASE:-0}"
    --sym-samples "${SYM_SAMPLES:-512}" --sym-eval-samples "${SYM_EVAL_SAMPLES:-4096}"
    --sym-order-samples "${SYM_ORDER_SAMPLES:-2048}" --sym-chains "${SYM_CHAINS:-${CHAINS:-32}}"
    --sym-threads "$PF_THREADS" --sym-burn "${SYM_BURN:-6}" --sym-eval-burn "${SYM_EVAL_BURN:-96}"
    --sym-raw-burn "${SYM_RAW_BURN:-64}" --sym-thin "${SYM_THIN:-2}" --sym-eval-thin "${SYM_EVAL_THIN:-4}"
    --sym-lr "${SYM_LR:-0.01}" --sym-shift "${SYM_SHIFT:-0.05}"
    --sym-correction-span "${SYM_CORRECTION_SPAN:-1}" --sym-probes "${SYM_PROBES:-0}"
    --sym-eval-probes "${SYM_EVAL_PROBES:-0}" --sym-correlation-probes "${SYM_CORRELATION_PROBES:-0}"
    --sym-order-probes "${SYM_ORDER_PROBES:-0}" --sym-full-from "${SYM_FULL_FROM:-0}"
    --sym-batch "${SYM_BATCH:-16}" --sym-max-mib "${SYM_MAX_MIB:-3072}"
    --sym-sr-blas-threads "${SYM_SR_BLAS_THREADS:-0}" --sym-sr-precondition-rank "${SYM_SR_PRECONDITION_RANK:-64}"
    --sym-basis "${SYM_BASIS:-ab}" --sym-intermediate-basis "${SYM_INTERMEDIATE_BASIS:-off}"
    --sym-x-order "${SYM_X_ORDER:-S_LC_opposite}" --sym-y-order "${SYM_Y_ORDER:-CO_ps_xy_qmax}"
    --sym-scan-root "${SCAN_ROOT:-$OUT_ROOT}" --sym-tag "${SYM_TAG:-default}")
  if [[ "${SYM_TR:-1}" == 0 ]]; then CMD+=(--no-sym-tr); fi
  if [[ "${SYM_AUTO_SCAN:-1}" == 0 ]]; then CMD+=(--no-sym-auto-scan); fi
  if [[ -n "${SYM_MICRO:-}" ]]; then CMD+=(--sym-micro "$SYM_MICRO"); fi
elif [[ "${RESTORE_SYMMETRY:-}" == 0 ]]; then
  CMD+=(--no-restore-symmetry)
fi
echo "[array] seed=$SEED, index=$ARRAY_ID/$TASKS, shell=${SHELL_SECTOR:-auto}/${SHELL_INDEX:-0}, Ns=$((UNIT*L1*L2)), chains=${CHAINS:-32}, direction=$DIRECTION"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then srun "${CMD[@]}"; else "${CMD[@]}"; fi
