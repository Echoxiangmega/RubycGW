#!/usr/bin/env bash
# Reproduce the spinless 6 x 6 primitive-torus experiment starting from scratch.
# Usage: bash reproduce_hole.sh FRESH_OUTPUT_DIRECTORY
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${1:?Provide a fresh output directory}"
mkdir -p "$(dirname "$1")"
mkdir "$1"
out=$(cd "$1" && pwd)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

python -u run_fullpf_only_vscan.py --geometry primitive --L1 6 --L2 6 \
    --filling 11/36 --V-values 4 --t 1 --t1 -.5 --t2 .5 --mode mc \
    --seeds lc_opposite --random-seeds 0 --rng-seed 214031 --mc-seed 841132 \
    --backflow bond --pf-threads 1 --kernel-backend numba --amplitude-kernel cached \
    --global-probability .01 --balanced-probability .4 --global-filter --local-filter \
    --pair-basis off --pair-samples 0 --chains 16 --burn 6 --thin 2 --eval-burn 128 \
    --eval-samples 2048 --anchor-iter 48 --anchor-switch1 20 --anchor-switch2 34 \
    --anchor-switch3 42 --train-samples-early 256 --train-samples-late 256 \
    --train-samples-transition 384 --train-samples-refine 512 --output "$out/base"
raw="$out/base/V_4/pfaffian/lc_opposite/sr"
test -s "$raw/final_params.npz"
python -u screen_fullpf_sectors.py "$raw" --output "$out/momenta.csv" --chains 16 \
    --samples 4096 --threads 1 --seed 712542 --burn 128 --thin 3 --energy

opts=(--threads 1 --chains 16 --samples 256 --eval-samples 2048 --raw-burn 64
      --eval-burn 192 --eval-thin 4 --thin 3 --burn 6 --lr .02 --shift .05
      --seed 812314 --correction-span 2 --balanced-probability .4
      --global-filter --local-filter)
python -u run_fullpf_vap.py "$raw" --output "$out/gamma" --momentum gamma \
    --steps 20 --probes 6 --full-from 15 "${opts[@]}"
python -u run_fullpf_vap.py "$raw" --output "$out/control" --momentum off \
    --steps 20 --probes 0 "${opts[@]}"
# Preserve the original 20-step comparison when extending the control.
cp -R "$out/control" "$out/control_long"
python -u run_fullpf_vap.py "$raw" --output "$out/control_long" --momentum off \
    --resume --steps 100 --probes 0 "${opts[@]}"
cp -R "$out/control_long" "$out/control_128"
python -u run_fullpf_vap.py "$raw" --output "$out/control_128" --momentum off \
    --resume --steps 128 --probes 0 "${opts[@]}"
