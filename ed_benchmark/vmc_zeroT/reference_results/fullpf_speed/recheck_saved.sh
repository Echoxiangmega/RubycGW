#!/usr/bin/env bash
# Re-evaluate saved states without updating model parameters or training directories.
# Usage: bash recheck_saved.sh FRESH_OUTPUT_DIRECTORY [energy|order|both]
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${1:?Provide a fresh output directory}"
mode=${2:-energy}
case "$mode" in
    energy|order|both) ;;
    *) echo "Choose energy, order or both" >&2; exit 2 ;;
esac
mkdir -p "$(dirname "$1")"
mkdir "$1"
out=$(cd "$1" && pwd)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
d=reference_results/fullpf_speed
if [[ $mode != order ]]; then
    opts=(--steps 0 --threads 1 --chains 32 --eval-burn 192 --eval-thin 4 --raw-burn 64
          --balanced-probability .4 --global-filter --correction-span 2)
    python -u run_fullpf_vap.py "$d/hole_long" --output "$out/control" --momentum off \
        --eval-samples 8192 --seed 793888 "${opts[@]}"
    python -u run_fullpf_vap.py "$d/hole_gamma" --output "$out/gamma216" --momentum gamma \
        --eval-samples 4096 --seed 793628 "${opts[@]}"
    python -u run_fullpf_vap.py "$d/electron_gamma" --output "$out/gamma288" --momentum gamma \
        --eval-samples 4096 --seed 793110 "${opts[@]}"
    screen=(--energy --threads 1 --chains 32 --burn 192 --thin 4 --samples 8192)
    python -u screen_fullpf_sectors.py "$d/hole_gamma" --output "$out/after216.csv" \
        --seed 794218 "${screen[@]}"
    python -u screen_fullpf_sectors.py "$d/electron_gamma" --output "$out/after288.csv" \
        --seed 791238 "${screen[@]}"
fi
if [[ $mode != energy ]]; then
    for ns in 216 288; do
        if [[ $ns = 216 ]]; then
            run="$d/hole_gamma"
            first=938816
            second=718196
        else
            run="$d/electron_gamma"
            first=938812
            second=718190
        fi
        common=(--threads 1 --chains 16 --origins 1 --basis ab --samples 1024
                --thin 4 --eval-burn 192 --correction-span 2)
        python -u measure_fullpf_vap.py "$run" --output "$out/order$ns" \
            --seed "$first" --probes 6 "${common[@]}"
        python -u measure_fullpf_vap.py "$run" --output "$out/fullorder$ns" \
            --seed "$second" --probes 0 "${common[@]}"
        python project_fullpf_mode.py "$out/order$ns" "$out/fullorder$ns" \
            --independent --output "$out/fixed$ns.json"
    done
fi
