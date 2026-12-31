#!/bin/bash
#SBATCH -J pf-order
#SBATCH --cpus-per-task=3
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/pf_order_%j.log
set -euo pipefail
cd "${REPO:-$PWD}"
if [[ -n "${CONDA_BASE:-}" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${STATE:?Set STATE to a completed physical PAV/VAP state directory}"
OUT="${OUT:-${STATE%/}/order_independent}"
args=("$STATE" --output "$OUT" --threads "${SLURM_CPUS_PER_TASK:-3}"
      --chains "${CHAINS:-32}" --samples "${ORDER_SAMPLES:-16384}"
      --seed "${RNG_SEED:-848915}" --eval-burn "${EVAL_BURN:-96}"
      --thin "${EVAL_THIN:-2}" --origins "${ORIGINS:-2}"
      --basis "${PAIR_BASIS:-ab}" --pair-estimator "${PAIR_ESTIMATOR:-local}"
      --pair-removals "${PAIR_REMOVALS:-1}" --rho-removals "${RHO_REMOVALS:-1}"
      --conditional-density-diagonal "${CONDITIONAL_DENSITY_DIAGONAL:-psd}"
      --probes "${ORDER_PROBES:-0}" --correlation-probes "${CORRELATION_PROBES:-0}")
if [[ -n "${ORDER_MICRO:-}" ]]; then args+=(--micro "$ORDER_MICRO"); fi
if [[ -n "${CORRECTION_SPAN:-}" ]]; then args+=(--correction-span "$CORRECTION_SPAN"); fi
if [[ "${COMPETITION_ONLY:-0}" == 1 ]]; then args+=(--competition-only); fi
if [[ "${SKIP_QUANTUM_NUMBERS:-0}" == 1 ]]; then args+=(--skip-quantum-numbers); fi
if [[ "${SKIP_CORRELATIONS:-0}" == 1 ]]; then args+=(--skip-correlations); fi
python -u ed_benchmark/vmc_zeroT/measure_fullpf_vap.py "${args[@]}"
