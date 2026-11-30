#!/bin/bash
#SBATCH --job-name=ruby_ring3_kbfgs
#SBATCH --array=0-11
#SBATCH --cpus-per-task=3
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --output=logs/ruby_ring3_kbfgs_%A_%a.log
#SBATCH --partition=C064M0256G
#SBATCH --nodes=1
#SBATCH --qos=low

set -euo pipefail
# Submit from the repository root after mkdir -p logs. Ns=18*L1*L2.
REPO="${REPO:-$PWD}"
cd "$REPO"
if [[ -n "${CONDA_BASE:-}" ]]; then
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV:-rubycgw}"
fi
SEEDS=(normal sd isd ps_co_even ps_co_odd lc_same lc_opposite sdw pf_s pf_dplus random_normal random_pair)
INDEX="${SLURM_ARRAY_TASK_ID:-0}"
if (( INDEX < 0 || INDEX >= ${#SEEDS[@]} )); then
  echo "Array index must be 0..11" >&2
  exit 2
fi
SEED="${SEED:-${SEEDS[$INDEX]}}"
L1="${L1:-4}"
L2="${L2:-4}"
DIRECTION="${DIRECTION:-up}"
SCAN_MODE="${SCAN_MODE:-continuation}"
if [[ "$DIRECTION" != up && "$DIRECTION" != down ]]; then
  echo "DIRECTION must be up or down" >&2; exit 2
fi
if [[ "$SCAN_MODE" != continuation && "$SCAN_MODE" != independent ]]; then
  echo "SCAN_MODE must be continuation or independent" >&2; exit 2
fi
OUT_ROOT="${OUT_ROOT:-$REPO/results/unrestricted_ring3_${L1}x${L2}}"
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
CMD=(python -u ed_benchmark/vmc_zeroT/run_unrestricted_supercell.py
  --L1 "$L1" --L2 "$L2" --filling "${FILLING:-1/4}"
  --t "${T:-1}" --t1 "${T1:--0.5}" --t2 "${T2:-0.5}"
  "${V_ARGS[@]}" --direction "$DIRECTION" --scan-mode "$SCAN_MODE"
  --ansatz pfaffian --optimizer bfgs --seeds "$SEED"
  --seed-amplitude "${SEED_AMPLITUDE:-0.09}" --jitter "${JITTER:-0.01}"
  --backflow "${BACKFLOW:-bond}" --bfgs-depth "${BFGS_DEPTH:-10}"
  --steps "${STEPS:-100}" --samples "${SAMPLES:-1024}"
  --eval-samples "${EVAL_SAMPLES:-8192}" --chains "${CHAINS:-16}"
  --burn "${BURN:-16}" --eval-burn "${EVAL_BURN:-128}" --thin "${THIN:-2}"
  --pair-samples "${PAIR_SAMPLES:-128}" --pair-origins "${PAIR_ORIGINS:-4}"
  --chunk-size "${CHUNK_SIZE:-32}" --learning-rate "${LEARNING_RATE:-0.05}"
  --rng-seed "${RNG_SEED:-2026}" --output "$OUT")
if [[ -f "$OUT/settings.json" && "${RESUME:-auto}" != "0" ]]; then CMD+=(--resume); fi
if [[ -n "${TIME_BUDGET:-}" ]]; then CMD+=(--time-budget "$TIME_BUDGET"); fi
srun "${CMD[@]}"
