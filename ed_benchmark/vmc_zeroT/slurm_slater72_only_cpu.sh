#!/bin/bash
#SBATCH -J ruby72_slater
#SBATCH --array=0-31
#SBATCH --cpus-per-task=3
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --output=logs/ruby72_slater_%A_%a.log
#SBATCH --partition=C064M0256G
#SBATCH --nodes=1
#SBATCH --qos=low

set -euo pipefail
# Submit at repo root after: mkdir -p logs
# Each array index is one seed; each task scans all V values with Slater only.
# To compare chain counts fairly, use different OUT_ROOT and the same seeds,
# training sample totals, burn, thin, sweep size, and random seed.
REPO="${REPO:-$PWD}"
cd "$REPO"
if [[ -n "${CONDA_BASE:-}" ]]; then
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV:-rubycgw}"
fi
PROGRAM=ed_benchmark/vmc_zeroT/run_slater72_vscan.py
PRESET_SEEDS="${PRESET_SEEDS:-normal sd isd ps_co_even ps_co_odd lc_same lc_opposite sdw pf_s pf_dplus random_normal random_pair}"
RANDOM_SEEDS="${RANDOM_SEEDS:-20}"
read -r -a PRESETS <<< "$PRESET_SEEDS"
mapfile -t SEEDS < <(python "$PROGRAM" --seeds "${PRESETS[@]}" --random-seeds "$RANDOM_SEEDS" --list-seeds | cut -f2)
INDEX="${SLURM_ARRAY_TASK_ID:-0}"
if (( INDEX < 0 || INDEX >= ${#SEEDS[@]} )); then
  echo "Array index must be 0..$((${#SEEDS[@]} - 1))" >&2
  exit 2
fi
SEED="${SEEDS[$INDEX]}"
L1="${L1:-2}"
L2="${L2:-2}"
CHAINS="${CHAINS:-32}"
if [[ -n "${NF:-}" ]]; then
  FILLING_ARGS=(--nf "$NF")
else
  FILLING_ARGS=(--filling "${FILLING:-1/4}")
fi
if [[ -n "${V_VALUES:-}" ]]; then
  read -r -a V_LIST <<< "$V_VALUES"
  V_ARGS=(--V-values "${V_LIST[@]}")
else
  V_ARGS=(--V-min "${V_MIN:-1.5}" --V-max "${V_MAX:-3.5}" --V-step "${V_STEP:-0.2}")
fi
DIRECTION="${DIRECTION:-down}"
OUT_ROOT="${OUT_ROOT:-$REPO/results/slater72_chains${CHAINS}_${L1}x${L2}}"
OUT="$OUT_ROOT/$DIRECTION/seed_$SEED"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-3}"
export MKL_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export OMP_NUM_THREADS="$OPENBLAS_NUM_THREADS"

CMD=(python -u "$PROGRAM" --workflow slater-only
  --L1 "$L1" --L2 "$L2" "${FILLING_ARGS[@]}"
  --t "${T:-1}" --t1 "${T1:--0.5}" --t2 "${T2:-0.5}"
  "${V_ARGS[@]}" --direction "$DIRECTION" --scan-mode continuation
  --seeds "${PRESETS[@]}" --random-seeds "$RANDOM_SEEDS" --seed-index "$INDEX"
  --random-k-mode "${RANDOM_K_MODE:-balanced}"
  --random-amplitude "${RANDOM_AMPLITUDE:-0.5}"
  --lc-same-initialization "${LC_SAME_INITIALIZATION:-legacy18}"
  --slater-optimizer "${SLATER_OPTIMIZER:-sr}"
  --slater-backflow "${SLATER_BACKFLOW:-bond}"
  --slater-iter "${SLATER_ITER:-160}"
  --slater-switch1 "${SLATER_SWITCH1:-60}"
  --slater-switch2 "${SLATER_SWITCH2:-110}"
  --slater-switch3 "${SLATER_SWITCH3:-140}"
  --slater-samples-early "${SLATER_SAMPLES_EARLY:-1024}"
  --slater-samples-late "${SLATER_SAMPLES_LATE:-1024}"
  --slater-samples-transition "${SLATER_SAMPLES_TRANSITION:-2048}"
  --slater-samples-refine "${SLATER_SAMPLES_REFINE:-8192}"
  --slater-lr "${SLATER_LR:-0.03}"
  --slater-lr-mid "${SLATER_LR_MID:-0.02}"
  --slater-lr-transition "${SLATER_LR_TRANSITION:-0.01}"
  --slater-lr-refine "${SLATER_LR_REFINE:-0.005}"
  --slater-shift "${SLATER_SHIFT:-0.10}"
  --slater-shift-mid "${SLATER_SHIFT_MID:-0.05}"
  --slater-shift-transition "${SLATER_SHIFT_TRANSITION:-0.05}"
  --slater-shift-refine "${SLATER_SHIFT_REFINE:-0.03}"
  --lr-decay-parts "${LR_DECAY_PARTS:-5}"
  --lr-decay-factor "${LR_DECAY_FACTOR:-0.8409}"
  --refine-decay-parts "${REFINE_DECAY_PARTS:-3}"
  --refine-decay-factor "${REFINE_DECAY_FACTOR:-0.8409}"
  --slater-eval-samples "${SLATER_EVAL_SAMPLES:-16384}"
  --chains "$CHAINS" --burn "${BURN:-16}" --eval-burn "${EVAL_BURN:-128}"
  --thin "${THIN:-2}" --chunk-size "${CHUNK_SIZE:-32}"
  --sr-solver "${SR_SOLVER:-auto}" --sr-dual-max-rows "${SR_DUAL_MAX_ROWS:-4096}"
  --sr-regularization "${SR_REGULARIZATION:-absolute}"
  --sr-preconditioner "${SR_PRECONDITIONER:-auto}"
  --sr-precondition-rank "${SR_PRECONDITION_RANK:-64}"
  --cg-tol "${CG_TOL:-1e-6}" --cg-maxiter "${CG_MAXITER:-100}"
  --max-step-norm "${MAX_STEP_NORM:-0.5}"
  --max-jacobian-mib "${MAX_JACOBIAN_MIB:-32768}"
  --seed-amplitude "${SEED_AMPLITUDE:-0.09}" --jitter "${JITTER:-0.01}"
  --amplitude-kernel "${AMPLITUDE_KERNEL:-cached}"
  --kernel-backend "${KERNEL_BACKEND:-auto}"
  --derivative-kernel "${DERIVATIVE_KERNEL:-auto}"
  --min-ess-fraction "${MIN_ESS_FRACTION:-0.3}"
  --max-backtracks "${MAX_BACKTRACKS:-12}"
  --progress-interval "${PROGRESS_INTERVAL:-150}"
  --log-level "${LOG_LEVEL:-compact}"
  --rng-seed "${RNG_SEED:-2026}" --output "$OUT")
if [[ "${SWEEP_SIZE:-auto}" != auto ]]; then CMD+=(--sweep-size "$SWEEP_SIZE"); fi
if [[ -n "${TIME_BUDGET:-}" ]]; then CMD+=(--time-budget "$TIME_BUDGET"); fi
if [[ -f "$OUT/settings.json" && "${RESUME:-auto}" != 0 ]]; then CMD+=(--resume); fi
echo "[array] seed=$SEED, index=$INDEX/${#SEEDS[@]}, Ns=$((72*L1*L2)), chains=$CHAINS, V-direction=$DIRECTION"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  srun "${CMD[@]}"
else
  "${CMD[@]}"
fi
