#!/bin/bash
#SBATCH -J fullpf-vap
#SBATCH --cpus-per-task=3
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/fullpf_vap_%A_%a.log
set -euo pipefail

# Launch from repository root. Supply RAW=/path/to/sr or one path per
# line in RUN_LIST. For multiple starts, pass --array=0-(n-1) to sbatch.
cd "${REPO:-$PWD}"
if [[ -n "${CONDA_BASE:-}" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-rubycgw}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
code=ed_benchmark/vmc_zeroT
id=${SLURM_ARRAY_TASK_ID:-0}
if [[ -n "${RUN_LIST:-}" ]]; then
    mapfile -t runs < "$RUN_LIST"
    RAW="${runs[$id]:?No input at this array index}"
fi
: "${RAW:?Set RAW to a completed full-space Pfaffian run}"
: "${OUT_ROOT:?Set a fresh OUT_ROOT per campaign}"
threads=${SLURM_CPUS_PER_TASK:-3}
seed=$(( ${SEED:-30800} + id*10 ))
dir="$OUT_ROOT/run_$id"
mkdir -p "$dir"
test -f "$RAW/final_params.npz" || { echo "Missing $RAW/final_params.npz" >&2; exit 2; }
# New default: same per-level workflow as --restore-symmetry in raw VMC.
# Set STAGED_SYMMETRY=0 for the historical single-target continuation.
if [[ "${STAGED_SYMMETRY:-1}" == 1 ]]; then
    if [[ "${SCREEN:-0}" == 1 && ! -f "$dir/weights.csv" ]]; then
        opts=()
        if [[ "${SCREEN_POINT:-1}" == 1 ]]; then opts+=(--point); fi
        if [[ "${SCREEN_ENERGY:-0}" == 1 ]]; then opts+=(--energy); fi
        python -u "$code/screen_fullpf_sectors.py" "$RAW" --threads "$threads" \
            --seed "$seed" --samples "${SCREEN_SAMPLES:-1024}" "${opts[@]}" --output "$dir/weights.csv"
    fi
    staged=(python -u "$code/run_fullpf_symmetry_stages.py" "$RAW" --output "$dir/stages"
        --threads "$threads" --chains "${CHAINS:-32}" --seed "${SEED:-30800}"
        --momentum "${MOMENTUM:-gamma}" --point "${POINT:-A1}" --phase "${PHASE:-0}"
        --translation-steps "${TRANSLATION_STEPS:-${STEPS:-24}}"
        --point-steps "${POINT_STEPS:-${STEPS:-24}}" --tr-steps "${TR_STEPS:-${STEPS:-24}}"
        --samples "${SAMPLES:-512}" --eval-samples "${EVAL_SAMPLES:-4096}" --order-samples "${ORDER_SAMPLES:-2048}"
        --eval-burn "${EVAL_BURN:-96}" --raw-burn "${RAW_BURN:-64}" --thin "${THIN:-2}"
        --eval-thin "${EVAL_THIN:-4}" --burn "${BURN:-6}" --lr "${LR:-0.01}" --shift "${SHIFT:-0.05}"
        --correction-span "${CORRECTION_SPAN:-1}" --eval-probes "${EVAL_PROBES:-0}"
        --balanced-probability "${BALANCED:-0.4}" --probes "${PROBES:-0}" --full-from "${FULL_FROM:-0}"
        --correlation-probes "${CORRELATION_PROBES:-0}" --order-probes "${ORDER_PROBES:-0}"
        --origins "${ORIGINS:-2}" --basis "${BASIS:-ab}" --intermediate-basis "${INTERMEDIATE_BASIS:-off}"
        --batch "${BATCH:-16}" --max-mib "${MAX_MIB:-3072}" --sr-blas-threads "${SR_BLAS_THREADS:-0}"
        --sr-precondition-rank "${SR_PRECONDITION_RANK:-64}" --sr-parameter-row-rank "${SR_PARAMETER_ROW_RANK:-0}" --sr-mixed-iterations "${SR_MIXED_ITERATIONS:-0}"
        --x-order "${X_ORDER:-S_LC_opposite}" --y-order "${Y_ORDER:-CO_ps_xy_qmax}"
        --scan-root "${SCAN_ROOT:-$OUT_ROOT}")
    if [[ "${TR:-1}" == 0 ]]; then staged+=(--no-tr); fi
    if [[ "${AUTO_SCAN:-1}" == 0 ]]; then staged+=(--no-auto-scan); fi
    if [[ "${SR_MIXED_DUAL:-0}" == 1 ]]; then staged+=(--sr-mixed-dual); fi
    if [[ "${GLOBAL_FILTER:-0}" == 1 ]]; then staged+=(--global-filter); fi
    if [[ "${LOCAL_FILTER:-0}" == 1 ]]; then staged+=(--local-filter); fi
    if [[ -n "${MICRO:-}" ]]; then staged+=(--micro "$MICRO"); fi
    if [[ -n "${SR_SCRATCH_DIR:-}" ]]; then staged+=(--sr-scratch-dir "$SR_SCRATCH_DIR"); fi
    "${staged[@]}"
    exit
fi
base=(--threads "$threads" --chains "${CHAINS:-32}" --samples "${SAMPLES:-512}"
      --eval-samples "${EVAL_SAMPLES:-4096}" --eval-burn "${EVAL_BURN:-96}"
      --raw-burn "${RAW_BURN:-64}" --thin "${THIN:-2}" --eval-thin "${EVAL_THIN:-4}"
      --burn "${BURN:-6}" --lr "${LR:-0.01}" --shift "${SHIFT:-0.05}"
      --correction-span "${CORRECTION_SPAN:-1}" --eval-probes "${EVAL_PROBES:-0}"
      --balanced-probability "${BALANCED:-0.4}" --batch "${BATCH:-16}" --max-mib "${MAX_MIB:-3072}"
      --sr-blas-threads "${SR_BLAS_THREADS:-0}" --sr-precondition-rank "${SR_PRECONDITION_RANK:-64}" --sr-parameter-row-rank "${SR_PARAMETER_ROW_RANK:-0}" --sr-mixed-iterations "${SR_MIXED_ITERATIONS:-0}"
      --momentum "${MOMENTUM:-gamma}")
if [[ "${SR_MIXED_DUAL:-0}" == 1 ]]; then base+=(--sr-mixed-dual); fi
if [[ "${GLOBAL_FILTER:-0}" == 1 ]]; then base+=(--global-filter); fi
if [[ "${LOCAL_FILTER:-0}" == 1 ]]; then base+=(--local-filter); fi
if [[ "${SKIP_BEFORE:-0}" == 1 ]]; then base+=(--skip-before); fi
if [[ -n "${MICRO:-}" ]]; then base+=(--micro "$MICRO"); fi
if [[ -n "${SR_SCRATCH_DIR:-}" ]]; then base+=(--sr-scratch-dir "$SR_SCRATCH_DIR"); fi
run_vap() {
    local src=$1 out=$2 n=$3 stream=$4
    shift 4
    local restart=()
    if [[ -f "$out/checkpoint.npz" ]]; then
        restart=(--resume)
        if [[ "${REUSE_COMPLETE:-0}" == 1 ]]; then restart+=(--reuse-complete); fi
    fi
    python -u "$code/run_fullpf_vap.py" "$src" --output "$out" --steps "$n" \
        --seed "$((seed+stream))" "${base[@]}" "${restart[@]}" "$@"
}
if [[ "${SCREEN:-0}" == 1 ]]; then
    opts=()
    if [[ "${SCREEN_POINT:-1}" == 1 ]]; then opts+=(--point); fi
    if [[ "${SCREEN_ENERGY:-0}" == 1 ]]; then opts+=(--energy); fi
    python -u "$code/screen_fullpf_sectors.py" "$RAW" --threads "$threads" \
        --seed "$seed" --samples "${SCREEN_SAMPLES:-1024}" "${opts[@]}" --output "$dir/weights.csv"
fi
src=$RAW
# Optional translation-only stage. Otherwise start directly in the specified irrep.
if (( ${TRANSLATION_STEPS:-0} > 0 )); then
    run_vap "$src" "$dir/translation" "$TRANSLATION_STEPS" 1 \
        --full-from "${TRANSLATION_FULL_FROM:-0}" --probes "${TRANSLATION_PROBES:-${PROBES:-0}}"
    src="$dir/translation"
fi
point=${POINT:-none}
args=(--point "$point" --probes "${PROBES:-0}" --full-from "${FULL_FROM:-0}")
if [[ "${TR:-0}" == 1 ]]; then args+=(--tr --phase "${PHASE:-0}"); fi
run_vap "$src" "$dir/target" "${STEPS:-24}" 2 "${args[@]}"
if [[ "${MEASURE:-0}" == 1 ]]; then
    python -u "$code/measure_fullpf_vap.py" "$dir/target" --output "$dir/order" \
        --threads "$threads" --chains "${CHAINS:-32}" --seed "$((seed+3))" \
        --samples "${ORDER_SAMPLES:-2048}" --origins "${ORIGINS:-2}" \
        --correction-span "${ORDER_CORRECTION_SPAN:-${CORRECTION_SPAN:-1}}" --probes "${ORDER_PROBES:-0}" --correlation-probes "${CORRELATION_PROBES:-0}" \
        --basis "${BASIS:-ab}" --pair-estimator "${PAIR_ESTIMATOR:-local}" \
        --pair-removals "${PAIR_REMOVALS:-1}" --rho-removals "${RHO_REMOVALS:-1}" \
        --conditional-density-diagonal "${CONDITIONAL_DENSITY_DIAGONAL:-psd}"
    # Rebuild scan curves as each array task finishes; the collector locks
    # its output so the last completed measurement includes preceding ones.
    if [[ "${AUTO_SCAN:-1}" == 1 ]]; then
        scan_opts=()
        if [[ -n "${SCAN_RAW_ROOT:-}" ]]; then scan_opts+=(--raw-root "$SCAN_RAW_ROOT"); fi
        python -u "$code/collect_fullpf_vap_scan.py" "${SCAN_ROOT:-$OUT_ROOT}" "${scan_opts[@]}"
    fi
fi
