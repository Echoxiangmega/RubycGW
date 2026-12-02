#!/bin/bash
#SBATCH --job-name=ruby_periodic72_sr
#SBATCH --array=0-31
#SBATCH --cpus-per-task=3
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --output=logs/ruby_periodic72_sr_%A_%a.log
#SBATCH --partition=C064M0256G
#SBATCH --nodes=1
#SBATCH --qos=low

set -euo pipefail
# Submit from repository root after mkdir -p logs. Ns=72*L1*L2.
# Default: 12 presets + 20 EXTRA random seeds => --array=0-31.
# For N random seeds, submit --array=0-$((11+N)).
# New L1=L2=2 is the SAME 288-site torus as historical ring3 L1=L2=4.
REPO="${REPO:-$PWD}"
cd "$REPO"
if [[ -n "${CONDA_BASE:-}" ]]; then
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV:-rubycgw}"
fi
RANDOM_SEEDS="${RANDOM_SEEDS:-20}"
RANDOM_KIND="${RANDOM_KIND:-mixed}"
RANDOM_AMPLITUDE="${RANDOM_AMPLITUDE:-0.5}"
PRESET_SEEDS="${PRESET_SEEDS:-normal sd isd ps_co_even ps_co_odd lc_same lc_opposite sdw pf_s pf_dplus random_normal random_pair}"
read -r -a PRESET_LIST <<< "$PRESET_SEEDS"
mapfile -t SEEDS < <(python ed_benchmark/vmc_zeroT/run_periodic72_vscan.py \
  --seeds "${PRESET_LIST[@]}" --random-seeds "$RANDOM_SEEDS" --list-seeds | cut -f2)
INDEX="${SLURM_ARRAY_TASK_ID:-0}"
if (( INDEX < 0 || INDEX >= ${#SEEDS[@]} )); then
  echo "Array index must be 0..$((${#SEEDS[@]}-1)); RANDOM_SEEDS=$RANDOM_SEEDS" >&2
  exit 2
fi
SEED="${SEEDS[$INDEX]}"
L1="${L1:-2}"
L2="${L2:-2}"
if [[ -n "${NF:-}" ]]; then
  FILLING_ARGS=(--nf "$NF")
else
  FILLING_ARGS=(--filling "${FILLING:-1/4}")
fi
DIRECTION="${DIRECTION:-up}"
SCAN_MODE="${SCAN_MODE:-continuation}"
# Moves per chain in one sweep; auto preserves the default Nf moves.
SWEEP_SIZE="${SWEEP_SIZE:-auto}"
PROGRESS_INTERVAL="${PROGRESS_INTERVAL:-30}"
LOG_LEVEL="${LOG_LEVEL:-compact}"
# Exact cached low-rank updates; full is the independent recomputation check.
AMPLITUDE_KERNEL="${AMPLITUDE_KERNEL:-cached}"
KERNEL_BACKEND="${KERNEL_BACKEND:-auto}"
OPTIMIZER="${OPTIMIZER:-sr}"
SR_SOLVER="${SR_SOLVER:-auto}"
# Optional BFGS controls; SR also checks importance-weight ESS during line-search.
WAVEFUNCTION_RADIUS="${WAVEFUNCTION_RADIUS:-0.1}"
VALIDATION_FRACTION="${VALIDATION_FRACTION:-0.25}"
VALIDATION_SIGMA="${VALIDATION_SIGMA:-0}"
MAX_BACKTRACKS="${MAX_BACKTRACKS:-12}"
MIN_ESS_FRACTION="${MIN_ESS_FRACTION:-0.3}"
# Training schedule. Edit the defaults here when submitting without --export.
SCHEDULE="${SCHEDULE:-three-stage}"
if [[ "$SCHEDULE" == four-stage ]]; then
  # 120 + 140 + 60 + 40 anchor steps; 50 + 70 + 60 + 40 continuation.
  ANCHOR_ITER="${ANCHOR_ITER:-360}"
  ANCHOR_SWITCH1="${ANCHOR_SWITCH1:-120}"
  ANCHOR_SWITCH2="${ANCHOR_SWITCH2:-260}"
  ANCHOR_SWITCH3="${ANCHOR_SWITCH3:-320}"
  CONT_ITER="${CONT_ITER:-220}"
  CONT_SWITCH1="${CONT_SWITCH1:-50}"
  CONT_SWITCH2="${CONT_SWITCH2:-120}"
  CONT_SWITCH3="${CONT_SWITCH3:-180}"
  TRAIN_SAMPLES_REFINE="${TRAIN_SAMPLES_REFINE:-8192}"
  ANCHOR_LR_MID="${ANCHOR_LR_MID:-0.02}"
  ANCHOR_SHIFT_REFINE="${ANCHOR_SHIFT_REFINE:-${SR_SHIFT:-0.03}}"
  CONT_SHIFT_REFINE="${CONT_SHIFT_REFINE:-${SR_SHIFT:-0.03}}"
else
  ANCHOR_ITER="${ANCHOR_ITER:-230}"
  ANCHOR_SWITCH1="${ANCHOR_SWITCH1:-80}"
  ANCHOR_SWITCH2="${ANCHOR_SWITCH2:-180}"
  CONT_ITER="${CONT_ITER:-160}"
  CONT_SWITCH1="${CONT_SWITCH1:-50}"
  CONT_SWITCH2="${CONT_SWITCH2:-120}"
fi
TRAIN_SAMPLES_EARLY="${TRAIN_SAMPLES_EARLY:-1024}"
TRAIN_SAMPLES_LATE="${TRAIN_SAMPLES_LATE:-2048}"
TRAIN_SAMPLES_REFINE="${TRAIN_SAMPLES_REFINE:-4096}"
TRAIN_SAMPLES_TRANSITION="${TRAIN_SAMPLES_TRANSITION:-4096}"
ANCHOR_LR="${ANCHOR_LR:-0.03}"
ANCHOR_LR_MID="${ANCHOR_LR_MID:-0.015}"
ANCHOR_LR_REFINE="${ANCHOR_LR_REFINE:-0.005}"
CONT_LR="${CONT_LR:-0.015}"
CONT_LR_MID="${CONT_LR_MID:-0.0075}"
CONT_LR_REFINE="${CONT_LR_REFINE:-0.003}"
ANCHOR_LR_TRANSITION="${ANCHOR_LR_TRANSITION:-0.01}"
CONT_LR_TRANSITION="${CONT_LR_TRANSITION:-0.005}"
# SR_SHIFT overrides every omitted stage default, for legacy/custom scripts.
ANCHOR_SHIFT="${ANCHOR_SHIFT:-${SR_SHIFT:-0.10}}"
ANCHOR_SHIFT_MID="${ANCHOR_SHIFT_MID:-${SR_SHIFT:-0.05}}"
ANCHOR_SHIFT_REFINE="${ANCHOR_SHIFT_REFINE:-${SR_SHIFT:-0.05}}"
CONT_SHIFT="${CONT_SHIFT:-${SR_SHIFT:-0.10}}"
CONT_SHIFT_MID="${CONT_SHIFT_MID:-${SR_SHIFT:-0.05}}"
CONT_SHIFT_REFINE="${CONT_SHIFT_REFINE:-${SR_SHIFT:-0.05}}"
ANCHOR_SHIFT_TRANSITION="${ANCHOR_SHIFT_TRANSITION:-${SR_SHIFT:-0.03}}"
CONT_SHIFT_TRANSITION="${CONT_SHIFT_TRANSITION:-${SR_SHIFT:-0.03}}"
if [[ "$SCHEDULE" != three-stage && "$SCHEDULE" != four-stage && "$SCHEDULE" != constant ]]; then
  echo "SCHEDULE must be three-stage, four-stage or constant" >&2; exit 2
fi
if [[ "$DIRECTION" != up && "$DIRECTION" != down ]]; then
  echo "DIRECTION must be up or down" >&2; exit 2
fi
if [[ "$SCAN_MODE" != continuation && "$SCAN_MODE" != independent ]]; then
  echo "SCAN_MODE must be continuation or independent" >&2; exit 2
fi
if [[ "$SCHEDULE" == four-stage ]]; then
  OUT_ROOT="${OUT_ROOT:-$REPO/results/periodic72_${L1}x${L2}_four_stage}"
else
  OUT_ROOT="${OUT_ROOT:-$REPO/results/periodic72_${L1}x${L2}}"
fi
OUT="$OUT_ROOT/$SCAN_MODE/$DIRECTION/seed_$SEED"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-3}"
export OMP_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export MKL_NUM_THREADS="$OPENBLAS_NUM_THREADS"
if [[ -n "${V_VALUES:-}" || -n "${V:-}" ]]; then
  if [[ -n "${V_MIN:-}${V_MAX:-}${V_STEP:-}" ]]; then
    echo "Use V_VALUES (or V) OR V_MIN/V_MAX/V_STEP" >&2; exit 2
  fi
  read -r -a V_LIST <<< "${V_VALUES:-$V}"
  V_ARGS=(--V-values "${V_LIST[@]}")
else
  V_ARGS=(--V-min "${V_MIN:-0.5}" --V-max "${V_MAX:-3.5}" --V-step "${V_STEP:-0.2}")
fi
CMD=(python -u ed_benchmark/vmc_zeroT/run_periodic72_vscan.py
  --L1 "$L1" --L2 "$L2" "${FILLING_ARGS[@]}"
  --t "${T:-1}" --t1 "${T1:--0.5}" --t2 "${T2:-0.5}"
  "${V_ARGS[@]}" --direction "$DIRECTION" --scan-mode "$SCAN_MODE"
  --ansatz pfaffian --optimizer "$OPTIMIZER"
  --seeds "${PRESET_LIST[@]}" --random-seeds "$RANDOM_SEEDS" --random-kind "$RANDOM_KIND"
  --random-amplitude "$RANDOM_AMPLITUDE" --seed-index "$INDEX"
  --sr-solver "$SR_SOLVER" --sr-dual-max-rows "${SR_DUAL_MAX_ROWS:-4096}"
  --sr-preconditioner "${SR_PRECONDITIONER:-auto}" --sr-precondition-rank "${SR_PRECONDITION_RANK:-64}"
  --sr-shift "${SR_SHIFT:-0.05}" --cg-tol "${CG_TOL:-1e-6}" --cg-maxiter "${CG_MAXITER:-100}"
  --max-step-norm "${MAX_STEP_NORM:-0.5}"
  --max-jacobian-mib "${MAX_JACOBIAN_MIB:-32768}"
  --seed-amplitude "${SEED_AMPLITUDE:-0.09}" --jitter "${JITTER:-0.01}"
  --backflow "${BACKFLOW:-bond}" --bfgs-depth "${BFGS_DEPTH:-10}"
  --amplitude-kernel "$AMPLITUDE_KERNEL"
  --kernel-backend "$KERNEL_BACKEND"
  --wavefunction-radius "$WAVEFUNCTION_RADIUS" --validation-fraction "$VALIDATION_FRACTION"
  --validation-sigma "$VALIDATION_SIGMA" --max-backtracks "$MAX_BACKTRACKS"
  --min-ess-fraction "$MIN_ESS_FRACTION"
  --eval-samples "${EVAL_SAMPLES:-8192}" --chains "${CHAINS:-16}"
  --burn "${BURN:-16}" --eval-burn "${EVAL_BURN:-128}" --thin "${THIN:-2}"
  --pair-samples "${PAIR_SAMPLES:-128}" --pair-origins "${PAIR_ORIGINS:-4}"
  --chunk-size "${CHUNK_SIZE:-32}"
  --progress-interval "$PROGRESS_INTERVAL"
  --log-level "$LOG_LEVEL"
  --rng-seed "${RNG_SEED:-2026}" --output "$OUT")
if [[ "$SCHEDULE" == three-stage || "$SCHEDULE" == four-stage ]]; then
  CMD+=(--schedule "$SCHEDULE"
    --anchor-iter "$ANCHOR_ITER" --anchor-switch1 "$ANCHOR_SWITCH1" --anchor-switch2 "$ANCHOR_SWITCH2"
    --cont-iter "$CONT_ITER" --cont-switch1 "$CONT_SWITCH1" --cont-switch2 "$CONT_SWITCH2"
    --train-samples-early "$TRAIN_SAMPLES_EARLY" --train-samples-late "$TRAIN_SAMPLES_LATE"
    --train-samples-refine "$TRAIN_SAMPLES_REFINE"
    --anchor-lr "$ANCHOR_LR" --anchor-lr-mid "$ANCHOR_LR_MID" --anchor-lr-refine "$ANCHOR_LR_REFINE"
    --cont-lr "$CONT_LR" --cont-lr-mid "$CONT_LR_MID" --cont-lr-refine "$CONT_LR_REFINE"
    --anchor-shift "$ANCHOR_SHIFT" --anchor-shift-mid "$ANCHOR_SHIFT_MID" --anchor-shift-refine "$ANCHOR_SHIFT_REFINE"
    --cont-shift "$CONT_SHIFT" --cont-shift-mid "$CONT_SHIFT_MID" --cont-shift-refine "$CONT_SHIFT_REFINE")
  if [[ "$SCHEDULE" == four-stage ]]; then
    CMD+=(--anchor-switch3 "$ANCHOR_SWITCH3" --cont-switch3 "$CONT_SWITCH3"
      --train-samples-transition "$TRAIN_SAMPLES_TRANSITION"
      --anchor-lr-transition "$ANCHOR_LR_TRANSITION" --cont-lr-transition "$CONT_LR_TRANSITION"
      --anchor-shift-transition "$ANCHOR_SHIFT_TRANSITION" --cont-shift-transition "$CONT_SHIFT_TRANSITION")
  fi
else
  CMD+=(--schedule constant --steps "${STEPS:-100}" --samples "${SAMPLES:-1024}"
    --learning-rate "${LEARNING_RATE:-0.05}")
fi
if [[ -f "$OUT/settings.json" && "${RESUME:-auto}" != "0" ]]; then CMD+=(--resume); fi
if [[ "$SWEEP_SIZE" != auto ]]; then CMD+=(--sweep-size "$SWEEP_SIZE"); fi
if [[ -n "${TIME_BUDGET:-}" ]]; then CMD+=(--time-budget "$TIME_BUDGET"); fi
echo "[array] seed=$SEED, index=$INDEX/${#SEEDS[@]}, 72-site cells=${L1}x${L2}, Ns=$((72*L1*L2)), optimizer=$OPTIMIZER"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  srun "${CMD[@]}"
else
  "${CMD[@]}"
fi
