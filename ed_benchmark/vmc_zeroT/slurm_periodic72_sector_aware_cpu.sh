#!/bin/bash
#SBATCH -J pf-sector-aware
#SBATCH --array=0-28
#SBATCH --cpus-per-task=3
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/pf_sector_aware_%A_%a.log
set -euo pipefail
cd "${REPO:-$PWD}"
# New-run defaults only. Keep the existing legacy hybrid shell for a
# previously started mixed/sector run with its original seed roster.
export L1="${L1:-2}" L2="${L2:-1}"
export RANDOM_KIND="${RANDOM_KIND:-sector_irrep}" RANDOM_SEEDS="${RANDOM_SEEDS:--1}"
export PRESET_SEEDS="${PRESET_SEEDS:-normal sd isd ps_co_even ps_co_odd lc_same lc_opposite sdw}"
export OUT_ROOT="${OUT_ROOT:-results/periodic72_sector_aware_${L1}x${L2}}"
# For L1=L2=2, the default roster is 53 seeds: submit --array=0-52.
# PLAN_ONLY=1 always prints the actual seed roster and last array index.
exec bash ed_benchmark/vmc_zeroT/slurm_periodic72_hybrid_cpu.sh
