# December 31 PF conditional PSD recovery reproduction

All benchmarks here use main 8582764 (conditional estimator already in
84c3fbf) and the exact tracked 12-step raw PF checkpoint parameters.
Read the Chinese technical summary for interpretation. The prior 2048
strong-LC benchmark was interrupted; do not merge its incomplete old timing
with these independently recreated frozen-state measurements.

From ed_benchmark/vmc_zeroT, with repository dependencies:

    export PYTHONPATH="$PWD:$PYTHONPATH"
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    python reference_results/pf_conditional_psd_20261231_pm/recovery/benchmark_recovered_pf_conditional.py \
      reference_results/fullpf_sector_speed/raw144 reference_results/fullpf_sector_speed/raw288 \
      --sectors '0,1/2:lg_A1' '5/6,1/3:lg_A1' --samples 256 --chains 32 --threads 2 \
      --origins 2 --seed 882731 --removals 1 2 --use-multi --save-blocks blocks \
      --output recovered_144_288_256.json

    python reference_results/pf_conditional_psd_20261231_pm/recovery/benchmark_recovered_pf_conditional.py reference_results/fullpf_sector_speed/raw144 \
      --sectors '0,1/2:lg_A1' --samples 1024 --chains 32 --threads 2 --origins 2 \
      --seed 421997 --removals 1 2 --use-multi --fixed-mode-json recovered_144_288_256.json \
      --save-blocks blocks_1024 --output recovered_144_1024.json

    python reference_results/pf_conditional_psd_20261231_pm/recovery/benchmark_recovered_pf_conditional.py reference_results/fullpf_sector_speed/raw288 \
      --sectors '5/6,1/3:lg_A1' --samples 1024 --chains 32 --threads 2 --origins 2 \
      --seed 592311 --removals 1 2 --use-multi --fixed-mode-json recovered_144_288_256.json \
      --save-blocks blocks_1024 --output recovered_288_1024.json

The 256-sample evaluations use first 16 old discovery and remaining16
heldout chains. The independent 1024 samples use the old 256 discovery
mode, all32 new chains held out. The larger 288 fixture has Nf104 (electron
doping) and is not the earlier missing Nf88 LC checkpoint.

Analyze one timing file, substituting its matching blocks directory:

    python reference_results/pf_conditional_psd_20261231_pm/recovery/bootstrap_recovered.py --timing recovered_288_1024.json --blocks blocks_1024 \
      --repo-benchmark reference_results/fullpf_sector_speed --output bootstrap_288_1024.json
    python reference_results/pf_conditional_psd_20261231_pm/recovery/trace_diagnostic_recovered.py --timing recovered_288_1024.json --blocks blocks_1024 \
      --repo-benchmark reference_results/fullpf_sector_speed --seed 592311 --output trace_288_1024.json
    python reference_results/pf_conditional_psd_20261231_pm/recovery/pure_psd_comparison.py --timing recovered_288_1024.json --blocks blocks_1024 \
      --repo-benchmark reference_results/fullpf_sector_speed --output pure_psd_288_1024.json

Separate full NPZ files retain the exact sampled x/logs and per-chain raw
pair/rho/spatial matrices plus all conditional source IDs. The benchmark
source file includes fixed-mode support and both independent-removal budgets.
The optional ordinary measurement path is now integrated in main; independent smoke JSON files are included here.
