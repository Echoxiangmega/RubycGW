# Independent fixed-mode continuation of the recovery benchmark

The 1024-root pool uses seed 421997, independent of the original recovery
256-root pool, and the same explicitly supported 144-site Nf44 short-trained
raw PF checkpoint/sector. The old 256-pool discovery mode (K prime) is
held fixed; all 32 new independent chain means are used in evaluation.
No re-selection of q or mode. Old origins=2, conditional one-site removal
and one/two independent pair removals, nested source RNG. Full projected
roots/logs and per-chain raw blocks are retained in the separate NPZ.

Run from ed_benchmark/vmc_zeroT with repository dependencies:

    python benchmark_recovered_pf_conditional.py reference_results/fullpf_sector_speed/raw144 \
      --sectors '0,1/2:lg_A1' --samples 1024 --chains 32 --threads 2 \
      --origins 2 --seed 421997 --removals 1 2 --use-multi \
      --fixed-mode-json recovered_144_288_256.json --save-blocks recovery_blocks_1024 \
      --output recovered_144_1024.json

Bootstrap resamples paired independent chain means, using the same fixed
mode. A variance ratio is not a confidence statement about unseen states
or a full VAP iteration. The three estimators have the same exact
expectation; actual sample means differ statistically.
