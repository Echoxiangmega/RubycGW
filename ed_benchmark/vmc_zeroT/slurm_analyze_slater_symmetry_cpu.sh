#!/bin/bash
#SBATCH -J slater-analyze
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/slater_analyze_%j.log
set -euo pipefail
cd "${REPO:-$PWD}"
if [[ -n "${CONDA_BASE:-}" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u ed_benchmark/vmc_zeroT/analyze_slater_symmetry_scan.py --root "${OUT_ROOT:-results/slater_symmetry_2x1}"
root="${OUT_ROOT:-results/slater_symmetry_2x1}"
if [[ -f "$root/scan/correlation_scan.csv" ]];then
    python -u ed_benchmark/vmc_zeroT/plot_vmc_energy_vs_order.py "$root/scan/correlation_scan.csv" --output "$root/scan/energy_vs_order_all_V.png"
fi
python -u ed_benchmark/vmc_zeroT/report_vmc_runtime.py "$root"
python -u ed_benchmark/vmc_zeroT/report_vmc_convergence.py "$root"
