#!/bin/bash
#SBATCH -J pf-symmetry-analysis
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/pf_symmetry_analysis_%j.log
set -euo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ -n "${CONDA_BASE:-}" ]];then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
: "${OUT_ROOT:?Set OUT_ROOT to the result directory}"
code=ed_benchmark/vmc_zeroT
# Shared physical normalization excludes intra-triangle local pieces.
python -u "$code/collect_fullpf_symmetry_stages.py" "$OUT_ROOT" \
   --x-order "${X_ORDER:-competition_LC_opposite_intertriangle_qmax}" \
   --y-order "${Y_ORDER:-competition_CO_full_intertriangle_qmax}" \
   --plot-workers "${PLOT_WORKERS:-${SLURM_CPUS_PER_TASK:-1}}"
args=("$OUT_ROOT")
if [[ -n "${RAW_ROOT:-}" ]];then args+=(--raw-root "$RAW_ROOT");fi
python -u "$code/collect_fullpf_vap_scan.py" "${args[@]}"
shopt -s nullglob
for csv in "$OUT_ROOT"/scan/correlation_scan.csv "$OUT_ROOT"/scan/model_*/correlation_scan.csv;do
    [[ -f "$csv" ]] || continue
    python -u "$code/plot_vmc_energy_vs_order.py" "$csv" --output "$(dirname "$csv")/energy_vs_order_all_V.png"
done
python -u ed_benchmark/vmc_zeroT/report_vmc_runtime.py "$OUT_ROOT"
python -u ed_benchmark/vmc_zeroT/report_vmc_convergence.py "$OUT_ROOT"
