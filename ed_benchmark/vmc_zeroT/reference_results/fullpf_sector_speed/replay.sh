#!/usr/bin/env bash
# Compare two vmc_zeroT directories without importing either tree in its peer.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
new=$(cd "$here/../.." && pwd)
old=$(cd "${1:?provide the 09ffbe1 vmc_zeroT directory}" && pwd)
mkdir -p "${2:?provide an output directory}"
out=$(cd "$2" && pwd)
mode=${3:-maps}
[[ -f $old/run_fullpf_vap.py && -f $new/run_fullpf_vap.py && $old != "$new" ]] || exit 2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
unset PYTHONPATH
# A single core within the current Slurm allocation is optional.
pin=()
if [[ -n ${BENCH_CPU:-} ]]; then pin=(--cpu "$BENCH_CPU"); fi
select_version() {
    tree="$new"
    if [[ $1 == old ]]; then tree="$old"; fi
    export PYTHONPATH="$tree" NUMBA_CACHE_DIR="$out/cache/$1"
    mkdir -p "$NUMBA_CACHE_DIR"
}
case "$mode" in
    maps)
        for v in old new; do
            select_version "$v"
            python "$here/time_maps.py" | tee "$out/maps-$v.txt"
        done
        diff <(awk '{print $1,$2,$3,$4,$7}' "$out/maps-old.txt") \
             <(awk '{print $1,$2,$3,$4,$7}' "$out/maps-new.txt")
        ;;
    sr|order|draw)
        flags=()
        if [[ $mode == order ]]; then flags=(--samples 64); fi
        if [[ $mode == draw ]]; then flags=(--samples 256); fi
        python -u "$here/paired.py" --trees "old=$old" "new=$new" \
            --raw "$here/raw144" "$here/raw288" --mode "$mode" \
            --cache "$out/cache" --output "$out/$mode.csv" \
            "${pin[@]}" "${flags[@]}" \
            | tee "$out/$mode.log"
        ;;
    production)
        for n in 144 216 288; do
            raw="$here/raw$n"
            count=8192
            if [[ $n == 216 ]]; then
                raw="$old/reference_results/fullpf_speed/hole_raw"
                count=4096
            fi
            for v in old new; do
                select_version "$v"
                flags=()
                if [[ $v == new ]]; then flags=(--compare "$out/old$n"); fi
                python -u "$here/production.py" "$raw" --samples "$count" \
                    --output "$out/$v$n" "${flags[@]}" | tee "$out/production-$v$n.log"
            done
        done
        ;;
    flow144|flow216|flow288)
        n=${mode#flow}
        raw="$here/raw$n"
        chains=16; blas=1; rawburn=16; burn=6; evalburn=16
        case "$n" in
            144)
                chains=32; blas=3; rawburn=64; burn=12; evalburn=48
                screen=8192; samples=1024; evals=1024; order=512; mid=128
                steps=12; release=4; tr=4 ;;
            216)
                raw="$old/reference_results/fullpf_speed/hole_raw"
                screen=512; samples=64; evals=128; order=64; mid=32
                steps=2; release=1; tr=1 ;;
            288)
                screen=256; samples=128; evals=128; order=64; mid=32
                steps=3; release=1; tr=1 ;;
        esac
        for v in old new; do
            select_version "$v"
            target="$out/$mode-$v"
            if [[ -e $target ]]; then echo "Choose a fresh output directory for $target" >&2; exit 2; fi
            { time python -u "$tree/run_fullpf_sector_search.py" --raw "$raw" --output "$target" \
                --sector-steps "$steps" --release-steps "$release" --tr-steps "$tr" \
                --screen-samples "$screen" --sector-budget 2 --samples "$samples" \
                --eval-samples "$evals" --order-samples "$order" --intermediate-order-samples "$mid" \
                --threads 3 --chains "$chains" --sr-blas-threads "$blas" --basis ab --origins 1 \
                --micro 55 --thin 2 --eval-thin 3 --raw-burn "$rawburn" --burn "$burn" \
                --eval-burn "$evalburn" --no-auto-scan; } 2>&1 | tee "$target.log"
        done
        python "$here/compare.py" "$out/$mode-old" "$out/$mode-new"
        if [[ $n == 144 ]]; then
            python "$here/prefix.py" "$raw" "$out/$mode-new/raw_sector_screen.json"
        fi
        ;;
    *) echo "Use maps, sr, draw, order, production, flow144, flow216 or flow288" >&2; exit 2 ;;
esac
