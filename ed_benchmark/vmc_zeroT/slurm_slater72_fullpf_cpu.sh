#!/bin/bash
#SBATCH --job-name=ruby_slater72_fullpf_sr
#SBATCH --array=0-31
#SBATCH --cpus-per-task=3
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --output=logs/ruby_slater72_fullpf_sr_%A_%a.log
#SBATCH --partition=C064M0256G
#SBATCH --nodes=1
#SBATCH --qos=low

set -euo pipefail
# Submit from repository root after mkdir -p logs. Ns=72*L1*L2.
# Default: 12 presets + 20 EXTRA random seeds => --array=0-31.
# For N random seeds, submit --array=0-$((11+N)).
# L1=L2=2 is the SAME 288-site torus as historical ring3 L1=L2=4.
# Slater uses 72-site Bloch blocks; Pf uses all full-space F parameters.
# Legacy pf_s/pf_dplus labels start from normal Slater; Pf transfer is exact by default.
REPO="${REPO:-$PWD}"
cd "$REPO"
if [[ -n "${CONDA_BASE:-}" ]]; then
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV:-rubycgw}"
fi
RANDOM_SEEDS="${RANDOM_SEEDS:-20}"
RANDOM_K_MODE="${RANDOM_K_MODE:-balanced}"
RANDOM_AMPLITUDE="${RANDOM_AMPLITUDE:-0.5}"
PRESET_SEEDS="${PRESET_SEEDS:-normal sd isd ps_co_even ps_co_odd lc_same lc_opposite sdw pf_s pf_dplus random_normal random_pair}"
read -r -a PRESET_LIST <<< "$PRESET_SEEDS"
mapfile -t SEEDS < <(python ed_benchmark/vmc_zeroT/run_slater72_fullpf_vscan.py \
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
DIRECTION="${DIRECTION:-down}"
SCAN_MODE="${SCAN_MODE:-continuation}"
# Moves per chain in one sweep; auto preserves the default Nf moves.
SWEEP_SIZE="${SWEEP_SIZE:-auto}"
PROGRESS_INTERVAL="${PROGRESS_INTERVAL:-150}"
LOG_LEVEL="${LOG_LEVEL:-compact}"
# Exact cached low-rank updates; full is the independent recomputation check.
AMPLITUDE_KERNEL="${AMPLITUDE_KERNEL:-cached}"
KERNEL_BACKEND="${KERNEL_BACKEND:-auto}"
OPTIMIZER="${OPTIMIZER:-sr}"
DERIVATIVE_KERNEL="${DERIVATIVE_KERNEL:-auto}"
SR_REGULARIZATION="${SR_REGULARIZATION:-absolute}"
SR_DIAGONAL_FLOOR="${SR_DIAGONAL_FLOOR:-1e-6}"
SR_SOLVER="${SR_SOLVER:-auto}"
# Optional BFGS controls; SR also checks importance-weight ESS during line-search.
WAVEFUNCTION_RADIUS="${WAVEFUNCTION_RADIUS:-0.1}"
VALIDATION_FRACTION="${VALIDATION_FRACTION:-0.25}"
VALIDATION_SIGMA="${VALIDATION_SIGMA:-0}"
MAX_BACKTRACKS="${MAX_BACKTRACKS:-12}"
MIN_ESS_FRACTION="${MIN_ESS_FRACTION:-0.3}"
# Independent four-stage LR decay schedule. Switches are cumulative step counts.
SCHEDULE=slater-pf-decay
# Exact Pf transfer preserves each Slater endpoint; a random kick is optional.
ANCHOR_SOURCE="${ANCHOR_SOURCE:-}"
if [[ -n "$ANCHOR_SOURCE" ]]; then
  WORKFLOW="${WORKFLOW:-pf-only}"
else
  WORKFLOW="${WORKFLOW:-slater-pf}"
fi
ANCHOR_SOURCE_KIND="${ANCHOR_SOURCE_KIND:-auto}"
PAIRING_JITTER="${PAIRING_JITTER:-0}"
LC_SAME_INITIALIZATION="${LC_SAME_INITIALIZATION:-legacy18}"
REFINE_DECAY_PARTS="${REFINE_DECAY_PARTS:-3}"
REFINE_DECAY_FACTOR="${REFINE_DECAY_FACTOR:-${LR_DECAY_FACTOR:-0.8409}}"
SLATER_OPTIMIZER="${SLATER_OPTIMIZER:-sr}"
SLATER_BACKFLOW="${SLATER_BACKFLOW:-none}"
SLATER_EVAL_SAMPLES="${SLATER_EVAL_SAMPLES:-2048}"
SLATER_ITER="${SLATER_ITER:-160}"
SLATER_SWITCH1="${SLATER_SWITCH1:-60}"
SLATER_SWITCH2="${SLATER_SWITCH2:-110}"
SLATER_SWITCH3="${SLATER_SWITCH3:-140}"
SLATER_SAMPLES_EARLY="${SLATER_SAMPLES_EARLY:-1024}"
SLATER_SAMPLES_LATE="${SLATER_SAMPLES_LATE:-1024}"
SLATER_SAMPLES_TRANSITION="${SLATER_SAMPLES_TRANSITION:-2048}"
SLATER_SAMPLES_REFINE="${SLATER_SAMPLES_REFINE:-2048}"
SLATER_LR="${SLATER_LR:-0.03}"
SLATER_LR_MID="${SLATER_LR_MID:-0.02}"
SLATER_LR_TRANSITION="${SLATER_LR_TRANSITION:-0.01}"
SLATER_LR_REFINE="${SLATER_LR_REFINE:-0.005}"
SLATER_SHIFT="${SLATER_SHIFT:-0.10}"
SLATER_SHIFT_MID="${SLATER_SHIFT_MID:-0.05}"
SLATER_SHIFT_TRANSITION="${SLATER_SHIFT_TRANSITION:-0.05}"
SLATER_SHIFT_REFINE="${SLATER_SHIFT_REFINE:-0.05}"
LR_DECAY_PARTS="${LR_DECAY_PARTS:-5}"
LR_DECAY_FACTOR="${LR_DECAY_FACTOR:-0.8409}"
ANCHOR_PF_ITER="${ANCHOR_PF_ITER:-240}"
ANCHOR_PF_SWITCH1="${ANCHOR_PF_SWITCH1:-60}"
ANCHOR_PF_SWITCH2="${ANCHOR_PF_SWITCH2:-140}"
ANCHOR_PF_SWITCH3="${ANCHOR_PF_SWITCH3:-200}"
CONT_ITER="${CONT_ITER:-220}"
CONT_SWITCH1="${CONT_SWITCH1:-50}"
CONT_SWITCH2="${CONT_SWITCH2:-120}"
CONT_SWITCH3="${CONT_SWITCH3:-180}"
TRAIN_SAMPLES_EARLY="${TRAIN_SAMPLES_EARLY:-1024}"
TRAIN_SAMPLES_LATE="${TRAIN_SAMPLES_LATE:-2048}"
TRAIN_SAMPLES_TRANSITION="${TRAIN_SAMPLES_TRANSITION:-4096}"
TRAIN_SAMPLES_REFINE="${TRAIN_SAMPLES_REFINE:-8192}"
ANCHOR_PF_LR="${ANCHOR_PF_LR:-0.005}"
ANCHOR_PF_LR_MID="${ANCHOR_PF_LR_MID:-0.003}"
ANCHOR_PF_LR_TRANSITION="${ANCHOR_PF_LR_TRANSITION:-0.0015}"
ANCHOR_PF_LR_REFINE="${ANCHOR_PF_LR_REFINE:-0.00075}"
CONT_LR="${CONT_LR:-0.015}"
CONT_LR_MID="${CONT_LR_MID:-0.0075}"
CONT_LR_TRANSITION="${CONT_LR_TRANSITION:-0.00375}"
CONT_LR_REFINE="${CONT_LR_REFINE:-0.001875}"
# Hold later shifts fixed by default to assess the LR schedule separately.
ANCHOR_PF_SHIFT="${ANCHOR_PF_SHIFT:-${SR_SHIFT:-0.05}}"
ANCHOR_PF_SHIFT_MID="${ANCHOR_PF_SHIFT_MID:-${SR_SHIFT:-0.05}}"
ANCHOR_PF_SHIFT_TRANSITION="${ANCHOR_PF_SHIFT_TRANSITION:-${SR_SHIFT:-0.05}}"
ANCHOR_PF_SHIFT_REFINE="${ANCHOR_PF_SHIFT_REFINE:-${SR_SHIFT:-0.05}}"
CONT_SHIFT="${CONT_SHIFT:-${SR_SHIFT:-0.10}}"
CONT_SHIFT_MID="${CONT_SHIFT_MID:-${SR_SHIFT:-0.05}}"
CONT_SHIFT_TRANSITION="${CONT_SHIFT_TRANSITION:-${SR_SHIFT:-0.05}}"
CONT_SHIFT_REFINE="${CONT_SHIFT_REFINE:-${SR_SHIFT:-0.05}}"
if [[ "$DIRECTION" != up && "$DIRECTION" != down ]]; then
  echo "DIRECTION must be up or down" >&2; exit 2
fi
if [[ "$SCAN_MODE" != continuation ]]; then
  echo "This workflow requires SCAN_MODE=continuation" >&2; exit 2
fi
OUT_ROOT="${OUT_ROOT:-$REPO/results/slater72_fullpf_exact_${L1}x${L2}}"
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
  V_ARGS=(--V-min "${V_MIN:-1.5}" --V-max "${V_MAX:-3.5}" --V-step "${V_STEP:-0.2}")
fi
CMD=(python -u ed_benchmark/vmc_zeroT/run_slater72_fullpf_vscan.py
  --L1 "$L1" --L2 "$L2" "${FILLING_ARGS[@]}"
  --t "${T:-1}" --t1 "${T1:--0.5}" --t2 "${T2:-0.5}"
  "${V_ARGS[@]}" --direction "$DIRECTION" --scan-mode "$SCAN_MODE"
  --ansatz pfaffian --optimizer "$OPTIMIZER"
  --workflow "$WORKFLOW" --pairing-jitter "$PAIRING_JITTER"
  --lc-same-initialization "$LC_SAME_INITIALIZATION"
  --slater-optimizer "$SLATER_OPTIMIZER" --slater-backflow "$SLATER_BACKFLOW"
  --slater-eval-samples "$SLATER_EVAL_SAMPLES"
  --slater-iter "$SLATER_ITER" --slater-switch1 "$SLATER_SWITCH1"
  --slater-switch2 "$SLATER_SWITCH2" --slater-switch3 "$SLATER_SWITCH3"
  --slater-samples-early "$SLATER_SAMPLES_EARLY" --slater-samples-late "$SLATER_SAMPLES_LATE"
  --slater-samples-transition "$SLATER_SAMPLES_TRANSITION" --slater-samples-refine "$SLATER_SAMPLES_REFINE"
  --slater-lr "$SLATER_LR" --slater-lr-mid "$SLATER_LR_MID"
  --slater-lr-transition "$SLATER_LR_TRANSITION" --slater-lr-refine "$SLATER_LR_REFINE"
  --slater-shift "$SLATER_SHIFT" --slater-shift-mid "$SLATER_SHIFT_MID"
  --slater-shift-transition "$SLATER_SHIFT_TRANSITION" --slater-shift-refine "$SLATER_SHIFT_REFINE"
  --sr-regularization "$SR_REGULARIZATION" --sr-diagonal-floor "$SR_DIAGONAL_FLOOR"
  --derivative-kernel "$DERIVATIVE_KERNEL"
  --seeds "${PRESET_LIST[@]}" --random-seeds "$RANDOM_SEEDS" --random-k-mode "$RANDOM_K_MODE"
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
  --eval-samples "${EVAL_SAMPLES:-16384}" --chains "${CHAINS:-16}"
  --burn "${BURN:-16}" --eval-burn "${EVAL_BURN:-128}" --thin "${THIN:-2}"
  --pair-samples "${PAIR_SAMPLES:-128}" --pair-origins "${PAIR_ORIGINS:-4}"
  --chunk-size "${CHUNK_SIZE:-32}"
  --progress-interval "$PROGRESS_INTERVAL"
  --log-level "$LOG_LEVEL"
  --rng-seed "${RNG_SEED:-2026}" --output "$OUT")
CMD+=(--schedule "$SCHEDULE" --lr-decay-parts "$LR_DECAY_PARTS" --lr-decay-factor "$LR_DECAY_FACTOR"
  --refine-decay-parts "$REFINE_DECAY_PARTS" --refine-decay-factor "$REFINE_DECAY_FACTOR"
  --anchor-pf-iter "$ANCHOR_PF_ITER" --anchor-pf-switch1 "$ANCHOR_PF_SWITCH1" --anchor-pf-switch2 "$ANCHOR_PF_SWITCH2"
  --anchor-pf-switch3 "$ANCHOR_PF_SWITCH3"
  --cont-iter "$CONT_ITER" --cont-switch1 "$CONT_SWITCH1" --cont-switch2 "$CONT_SWITCH2"
  --cont-switch3 "$CONT_SWITCH3"
  --train-samples-early "$TRAIN_SAMPLES_EARLY" --train-samples-late "$TRAIN_SAMPLES_LATE"
  --train-samples-transition "$TRAIN_SAMPLES_TRANSITION" --train-samples-refine "$TRAIN_SAMPLES_REFINE"
  --anchor-pf-lr "$ANCHOR_PF_LR" --anchor-pf-lr-mid "$ANCHOR_PF_LR_MID"
  --anchor-pf-lr-transition "$ANCHOR_PF_LR_TRANSITION" --anchor-pf-lr-refine "$ANCHOR_PF_LR_REFINE"
  --cont-lr "$CONT_LR" --cont-lr-mid "$CONT_LR_MID"
  --cont-lr-transition "$CONT_LR_TRANSITION" --cont-lr-refine "$CONT_LR_REFINE"
  --anchor-pf-shift "$ANCHOR_PF_SHIFT" --anchor-pf-shift-mid "$ANCHOR_PF_SHIFT_MID"
  --anchor-pf-shift-transition "$ANCHOR_PF_SHIFT_TRANSITION" --anchor-pf-shift-refine "$ANCHOR_PF_SHIFT_REFINE"
  --cont-shift "$CONT_SHIFT" --cont-shift-mid "$CONT_SHIFT_MID"
  --cont-shift-transition "$CONT_SHIFT_TRANSITION" --cont-shift-refine "$CONT_SHIFT_REFINE")
if [[ -n "$ANCHOR_SOURCE" ]]; then
  CMD+=(--anchor-source "$ANCHOR_SOURCE" --anchor-source-kind "$ANCHOR_SOURCE_KIND")
fi
if [[ "${ALLOW_SOURCE_V_MISMATCH:-0}" == 1 ]]; then CMD+=(--allow-source-V-mismatch); fi
if [[ "${SLATER_MEASURE_ORDERS:-0}" == 1 ]]; then CMD+=(--slater-measure-orders); fi
if [[ -f "$OUT/settings.json" && "${RESUME:-auto}" != "0" ]]; then CMD+=(--resume); fi
if [[ "$SWEEP_SIZE" != auto ]]; then CMD+=(--sweep-size "$SWEEP_SIZE"); fi
if [[ -n "${TIME_BUDGET:-}" ]]; then CMD+=(--time-budget "$TIME_BUDGET"); fi
echo "[array] seed=$SEED, index=$INDEX/${#SEEDS[@]}, 72-site cells=${L1}x${L2}, Ns=$((72*L1*L2)), optimizer=$OPTIMIZER, schedule=$SCHEDULE"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  srun "${CMD[@]}"
else
  "${CMD[@]}"
fi
