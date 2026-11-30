#!/bin/bash
#SBATCH --job-name=ruby_full_vmc
#SBATCH --cpus-per-task=3
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --output=logs/ruby_full_vmc_%j.log
#SBATCH --partition=C064M0256G
#SBATCH --nodes=1
#SBATCH --qos=low

set -euo pipefail
# Submit from the repository root after: mkdir -p logs
# L1*L2 counts SIX-site primitive cells: 2x2 -> 24 sites; 4x4 -> 96.
REPO="${REPO:-$PWD}"
L1="${L1:-2}"
L2="${L2:-2}"
OUT="${OUT:-$REPO/results/unrestricted_${L1}x${L2}}"
cd "$REPO"
if [[ -n "${CONDA_BASE:-}" ]]; then
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-3}"
export OMP_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export MKL_NUM_THREADS="$OPENBLAS_NUM_THREADS"
# No JAX/NetKet required. Each optimizer runs in a fresh child process.
CMD=(python -u ed_benchmark/vmc_zeroT/run_unrestricted_vmc.py
  --L1 "$L1" --L2 "$L2" --filling "${FILLING:-1/4}"
  --t "${T:-1}" --t1 "${T1:--0.5}" --t2 "${T2:-0.5}"
  --V-values "${V:-1.5}" --ansatz "${ANSATZ:-both}" --optimizer "${OPTIMIZER:-both}"
  --seeds "${SEED:-random}" --backflow "${BACKFLOW:-bond}"
  --mode "${MODE:-mc}" --steps "${STEPS:-100}" --samples "${SAMPLES:-1024}"
  --eval-samples "${EVAL_SAMPLES:-8192}" --chunk-size "${CHUNK_SIZE:-64}"
  --learning-rate "${LEARNING_RATE:-0.05}" --rng-seed "${RNG_SEED:-2026}"
  --max-jacobian-mib "${MAX_JACOBIAN_MIB:-32768}" --output "$OUT")
if [[ -n "${BFGS_DEPTH:-}" ]]; then CMD+=(--bfgs-depth "$BFGS_DEPTH"); fi
if [[ "${ED:-auto}" == "1" || ( "${ED:-auto}" == "auto" && "$L1" == "2" && "$L2" == "2" ) ]]; then CMD+=(--ed); fi
if [[ "${RESUME:-0}" == "1" ]]; then CMD+=(--resume); fi
if [[ -n "${TIME_BUDGET:-}" ]]; then CMD+=(--time-budget "$TIME_BUDGET"); fi
srun "${CMD[@]}"
