#!/bin/bash
#SBATCH -J sector-vap
#SBATCH --nodes=1
#SBATCH --cpus-per-task=3
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/sector_vap_%A_%a.log
set -euo pipefail
cd "${REPO:-$SLURM_SUBMIT_DIR}"
if [[ -n "${CONDA_BASE:-}" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
if [[ -n "${RAW_INPUT:-}" ]];then
    [[ "${SLURM_ARRAY_TASK_COUNT:-1}" == 1 ]] || { echo "RAW_INPUT mode requires one task, not an array" >&2;exit 2; }
    [[ -z "${SECTOR_PLAN:-}" ]] || { echo 'Choose RAW_INPUT or SECTOR_PLAN' >&2;exit 2; }
    mode=(--raw "$RAW_INPUT")
    if [[ -n "${OUT_ROOT:-}" ]];then mode+=(--output "$OUT_ROOT");fi
    if [[ -n "${SECTOR_LABELS:-}" ]];then read -r -a labels <<< "$SECTOR_LABELS";mode+=(--sector-labels "${labels[@]}");fi
else
    : "${SECTOR_PLAN:?Supply SECTOR_PLAN pointing to a frozen sector plan JSON, or RAW_INPUT}"
    mode=(--plan "$SECTOR_PLAN" --job-index "${SLURM_ARRAY_TASK_ID:-0}")
fi
threads="${SLURM_CPUS_PER_TASK:-3}"
args=("${mode[@]}"
      --sector-steps "${SECTOR_STEPS:-60}" --tr-steps "${TR_STEPS:-24}"
      --release-steps "${RELEASE_STEPS:-12}" --intermediate-order-samples "${INTERMEDIATE_ORDER_SAMPLES:-2048}"
      --screen-samples "${SECTOR_SCREEN_SAMPLES:-1024}"
      --samples "${SAMPLES:-8192}" --eval-samples "${EVAL_SAMPLES:-16384}"
      --order-samples "${ORDER_SAMPLES:-16384}" --chains "${CHAINS:-32}"
      --micro "${SWEEP_SIZE:-124}" --thin "${THIN:-1}" --eval-thin "${EVAL_THIN:-2}"
      --correction-span "${CORRECTION_SPAN:-1}"
      --burn "${BURN:-6}" --raw-burn "${RAW_BURN:-64}" --eval-burn "${EVAL_BURN:-96}"
      --threads "$threads" --sr-blas-threads "${SR_BLAS_THREADS:-$threads}"
      --batch "${BATCH:-64}" --max-mib "${MAX_MIB:-8192}"
      --lr "${LR:-0.01}" --shift "${SHIFT:-0.05}" --basis "${BASIS:-ab}"
      --release-jitter "${RELEASE_JITTER:-0.005}" --no-auto-scan)
if [[ "${DEFER_RELEASE:-1}" == 0 ]]; then args+=(--no-defer-release); fi
if [[ "${SCREEN_ONLY:-0}" == 1 ]]; then args+=(--screen-only); fi
if [[ "${TR:-1}" == 0 ]]; then args+=(--no-tr); fi
if [[ -n "${SR_SCRATCH_DIR:-}" ]]; then args+=(--sr-scratch-dir "$SR_SCRATCH_DIR"); fi
if [[ -n "${SR_MIXED_ITERATIONS:-}" ]]; then args+=(--sr-mixed-iterations "$SR_MIXED_ITERATIONS"); fi
if [[ "${SR_MIXED_DUAL:-0}" == 1 ]]; then args+=(--sr-mixed-dual); fi
if [[ -n "${SR_PARAMETER_ROW_RANK:-}" ]]; then args+=(--sr-parameter-row-rank "$SR_PARAMETER_ROW_RANK"); fi
if [[ -n "${ORDER_SWEEP_SIZE:-}" ]]; then args+=(--order-micro "$ORDER_SWEEP_SIZE"); fi
if [[ -n "${ORDER_THIN:-}" ]]; then args+=(--order-thin "$ORDER_THIN"); fi
if [[ "${ORDER_COMPETITION_ONLY:-0}" == 1 ]]; then args+=(--order-competition-only);fi
if [[ "${OPTIMAL_TR_PHASE:-0}" == 1 ]]; then args+=(--optimal-tr-phase);fi
if [[ "${GAUGE_SECTORS:-0}" == 1 ]]; then args+=(--gauge-sectors);fi
if [[ -n "${CONTROL_SUBSET_SAMPLES:-}" ]]; then args+=(--control-subset-samples "$CONTROL_SUBSET_SAMPLES" --control-subset-sigma "${CONTROL_SUBSET_SIGMA:-4}"); fi
if [[ "${CONTROL_SUBSET_PROGRESSIVE:-0}" == 1 ]]; then args+=(--control-subset-progressive); fi
if [[ -n "${SECTOR_SCREEN_METHOD:-}" ]]; then args+=(--sector-screen-method "$SECTOR_SCREEN_METHOD"); fi
if [[ -n "${TR_PHASE_BUDGET:-}" ]]; then args+=(--tr-phase-budget "$TR_PHASE_BUDGET"); fi
if [[ -n "${VAP_OVERLAP_FRACTION:-}" ]]; then args+=(--projected-overlap-fraction "$VAP_OVERLAP_FRACTION");fi
exec python -u ed_benchmark/vmc_zeroT/run_fullpf_sector_search.py "${args[@]}"
