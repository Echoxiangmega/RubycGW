#!/bin/bash
#SBATCH -J vmc-refine-scan
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/vmc_refine_scan_%j.log
set -euo pipefail
cd "${REPO:-$PWD}"
if [[ -n "${CONDA_BASE:-}" ]];then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${PLAN_PATH:?Set frozen candidate plan}"
: "${OUT_ROOT:?Set refinement output root}"
args=(--plan "$PLAN_PATH" --output "$OUT_ROOT")
if [[ "${REQUIRE_COMPLETE:-0}" == 1 ]];then args+=(--require-complete);fi
if [[ "${NO_PLOT:-0}" == 1 ]];then args+=(--no-plot);fi
python ed_benchmark/vmc_zeroT/collect_vmc_refinements.py "${args[@]}"
