# PF conditional RDM recovery benchmark, December 31
The earlier 2048-sample independent LC benchmark was interrupted when the
execution environment reset. Only the baseline finished (1297.54 CPU s,
702.03 wall s); no final conditional result or mode comparison survived.
Do not interpret it as completed high-statistics evidence.

This independent recovery script uses the repository's tracked short-trained
raw PF reference states. The 144 fixture is Nf=44, lc_opposite, while the
288 fixture is Nf=104, pf_dplus (electron doping). Neither is claimed to be
an optimized global ground state. Explicit known physical sectors are
taken from reference_results/fullpf_sector_speed/production.csv, independent
raw norm support is checked, and the exact periodic quotient is validated.
The old pair/rho estimator uses two origins; conditional estimates use
one site removal, one or two independent pair removals, nested random draws.
Both use the same projected samples. Interpret 16 heldout chain means as a
small timing/statistics benchmark, not production thermodynamic evidence.

From the repository's ed_benchmark/vmc_zeroT directory, install its documented
NumPy/SciPy/Numba/threadpoolctl dependencies and execute:

    export PYTHONPATH="$PWD:$PYTHONPATH"
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    python benchmark_recovered_pf_conditional.py \
      reference_results/fullpf_sector_speed/raw144 \
      reference_results/fullpf_sector_speed/raw288 \
      --sectors '0,1/2:lg_A1' '5/6,1/3:lg_A1' \
      --samples 256 --chains 32 --threads 2 --origins 2 --seed 882731 \
      --removals 1 2 --use-multi --save-blocks recovered_blocks \
      --output recovered_144_288_256.json

The benchmark script is compatible with main commit 8582764 or its
conditional-PSD predecessor 84c3fbf. Production defaults are unchanged.
