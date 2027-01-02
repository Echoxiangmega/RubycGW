# Exact raw Pfaffian sampling: reuse fixed-theta orbital products

The existing finite cache of sparse-row orbital contractions is now
also used within raw identity/unrestricted PF walks, for complete
proposals and signed saved-frame amplitudes. Accepted complete moves
with an active table reuse the already built trial matrix when
rebuilding their inverse. The physical occupancy, proposal weights,
acceptance criterion, accepted-move rebuild clocks and all random
choices are unchanged. Table construction consumes no RNG, is private
to the fixed parameter draw, and the original matrix path is used
for unsupported maps or a short pool.

For larger roots (Ns>=288) the raw walk prefers the five-neighborhood
compact table (zero or one occupied neighbor, with the original
fallback for every other pattern). A full sixteen-neighborhood table
was not reliably faster at 288. The memory budget for the compact
288 table is about 6.3 MiB. The existing projected inner-chain path
and outer image table behavior are deliberately unchanged, because
wider sharing there did not reliably improve timing.

## Actual fixed-stream sampler comparison

Periodic72, Ns=288, Nf=88, LC opposite seed, t1=-0.5,t2=+0.5,
8192 samples, 32 chains, micro=120, burn=6, thin=1,
3 threads on AMD EPYC 7763. Three alternating baseline/new
matched pairs compared the old raw walk with the compact table.
All sample and signed-log hashes, endpoints, RNG state and every
sampler counter compared byte-for-byte identical.

- Median sampler wall: 16.70 s -> 14.39 s (1.16x).
- Median sampler CPU: 46.96 s -> 39.88 s (1.18x).

This is a sampler-only improvement, not a 1.16x full VMC iteration.
The full-table 144 raw comparison was a small improvement
(5.12 -> 4.96 s median); the full-table 288 comparison was not
robust, motivating the compact cache. No projected sampling gain
is claimed. Exact node/filtered/global/local proposal handling was
also exercised in regression.

Reproduce from repository root with a clean baseline checkout at
f7220ff1ddcdb391bcb37b435625525182e3a5d6 and this checkout:

```bash
python -u ed_benchmark/vmc_zeroT/benchmark_pf_raw_draw_table.py \
    results/bench_raw_table.jsonl --base /path/to/baseline --new "$PWD" \
    --cache /path/to/jit_cache --pairs 3 --cases 288/raw/8192
```

See `reference_results/pf_raw_table_20270102/288_compact.jsonl`
for the complete paired outputs and exact identity digests.
