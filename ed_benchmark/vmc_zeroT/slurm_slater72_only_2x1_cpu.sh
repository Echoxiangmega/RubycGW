#!/bin/bash
#SBATCH -J ruby72_slater_2x1
#SBATCH --array=0-27
#SBATCH --cpus-per-task=3
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --output=logs/ruby72_slater_2x1_%A_%a.log
#SBATCH --partition=C064M0256G
#SBATCH --nodes=1
#SBATCH --qos=low

set -euo pipefail
# Submit at repo root after: mkdir -p logs
# Default: 8 ordered seeds + 20 random seeds => array 0-27.
# Each array index is one seed; each task scans all V with Slater only.
# Slater final observables include CO, LC, density, bonds and pseudospin correlations.
# Pair correlations are disabled by the Slater-only runner (pair_samples=0).
# Saved V_3p5/slater/SEED/sr can later be passed as ANCHOR_SOURCE to the
# existing slurm_slater72_fullpf_cpu.sh with WORKFLOW=pf-only, PAIRING_JITTER=0
# and a NEW OUT_ROOT; that workflow then starts from the Slater endpoint.
REPO="${REPO:-$PWD}"
cd "$REPO"
if [[ -n "${CONDA_BASE:-}" ]]; then
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV:-rubycgw}"
fi
PROGRAM=ed_benchmark/vmc_zeroT/run_slater72_vscan.py
PRESET_SEEDS="${PRESET_SEEDS:-normal sd isd ps_co_even ps_co_odd lc_same lc_opposite sdw}"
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
L2="${L2:-1}"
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
OUT_ROOT="${OUT_ROOT:-$REPO/results/slater72_only_${L1}x${L2}_chains${CHAINS}}"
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
  --slater-iter "${SLATER_ITER:-155}"
  --slater-switch1 "${SLATER_SWITCH1:-55}"
  --slater-switch2 "${SLATER_SWITCH2:-105}"
  --slater-switch3 "${SLATER_SWITCH3:-140}"
  --slater-samples-early "${SLATER_SAMPLES_EARLY:-1024}"
  --slater-samples-late "${SLATER_SAMPLES_LATE:-2048}"
  --slater-samples-transition "${SLATER_SAMPLES_TRANSITION:-4096}"
  --slater-samples-refine "${SLATER_SAMPLES_REFINE:-8192}"
  --slater-lr "${SLATER_LR:-0.035}"
  --slater-lr-mid "${SLATER_LR_MID:-0.021}"
  --slater-lr-transition "${SLATER_LR_TRANSITION:-0.013}"
  --slater-lr-refine "${SLATER_LR_REFINE:-0.007}"
  --slater-shift "${SLATER_SHIFT:-0.10}"
  --slater-shift-mid "${SLATER_SHIFT_MID:-0.05}"
  --slater-shift-transition "${SLATER_SHIFT_TRANSITION:-0.05}"
  --slater-shift-refine "${SLATER_SHIFT_REFINE:-0.03}"
  --slater-cont-iter "${SLATER_CONT_ITER:-100}"
  --slater-cont-switch1 "${SLATER_CONT_SWITCH1:-30}"
  --slater-cont-switch2 "${SLATER_CONT_SWITCH2:-65}"
  --slater-cont-switch3 "${SLATER_CONT_SWITCH3:-85}"
  --slater-cont-samples-early "${SLATER_CONT_SAMPLES_EARLY:-1024}"
  --slater-cont-samples-late "${SLATER_CONT_SAMPLES_LATE:-2048}"
  --slater-cont-samples-transition "${SLATER_CONT_SAMPLES_TRANSITION:-4096}"
  --slater-cont-samples-refine "${SLATER_CONT_SAMPLES_REFINE:-8192}"
  --slater-cont-lr "${SLATER_CONT_LR:-0.020}"
  --slater-cont-lr-mid "${SLATER_CONT_LR_MID:-0.012}"
  --slater-cont-lr-transition "${SLATER_CONT_LR_TRANSITION:-0.007}"
  --slater-cont-lr-refine "${SLATER_CONT_LR_REFINE:-0.0035}"
  --slater-cont-shift "${SLATER_CONT_SHIFT:-0.10}"
  --slater-cont-shift-mid "${SLATER_CONT_SHIFT_MID:-0.05}"
  --slater-cont-shift-transition "${SLATER_CONT_SHIFT_TRANSITION:-0.05}"
  --slater-cont-shift-refine "${SLATER_CONT_SHIFT_REFINE:-0.03}"
  --lr-decay-parts "${LR_DECAY_PARTS:-5}"
  --lr-decay-factor "${LR_DECAY_FACTOR:-0.8409}"
  --refine-decay-parts "${REFINE_DECAY_PARTS:-3}"
  --refine-decay-factor "${REFINE_DECAY_FACTOR:-0.8409}"
  --slater-eval-samples "${SLATER_EVAL_SAMPLES:-16384}"
  --chains "$CHAINS" --burn "${BURN:-16}" --eval-burn "${EVAL_BURN:-128}"
  --thin "${THIN:-1}" --chunk-size "${CHUNK_SIZE:-32}"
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
if [[ "${SWEEP_SIZE:-50}" != auto ]]; then CMD+=(--sweep-size "${SWEEP_SIZE:-50}"); fi
if [[ -n "${TIME_BUDGET:-}" ]]; then CMD+=(--time-budget "$TIME_BUDGET"); fi
if [[ -f "$OUT/settings.json" && "${RESUME:-auto}" != 0 ]]; then CMD+=(--resume); fi
echo "[array] seed=$SEED, index=$INDEX/${#SEEDS[@]}, Ns=$((72*L1*L2)), chains=$CHAINS, V-direction=$DIRECTION"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  srun "${CMD[@]}"
else
  "${CMD[@]}"
fi
