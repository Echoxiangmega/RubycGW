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

There are two raw sampling drivers: the standalone compiled
Metropolis driver (fullpf_kernels.draw) prefers the five-neighborhood
compact table for Ns>=288 (about 6.3 MiB at 288), whereas the hybrid
VAP identity driver (ProjectedSampler.draw) uses image_table's default
24 MiB budget and therefore a sixteen-neighborhood table at 288 (about
20.25 MiB). Missing cached patterns always use the exact original
contraction. The projected inner-chain path and outer image table
behavior are deliberately unchanged, because wider sharing there did
not reliably improve timing.

## Actual fixed-stream sampler comparison

Periodic72, Ns=288, Nf=88, LC opposite seed, t1=-0.5,t2=+0.5,
8192 samples, 32 chains, micro=120, burn=6, thin=1,
3 threads on AMD EPYC 7763. Three alternating baseline/new
matched pairs compared the old hybrid VAP raw walk with its orbital
table (sixteen neighborhoods at Ns=288). The filename 288_compact.json
is a historical label, not a claim that the hybrid driver selected five
lanes.
All sample and signed-log hashes, endpoints, RNG state and every
sampler counter compared byte-for-byte identical.

- Median sampler wall: 16.70 s -> 14.39 s (1.16x).
- Median sampler CPU: 46.96 s -> 39.88 s (1.18x).

This is a sampler-only improvement, not a 1.16x full VMC iteration.
The full-table 144 raw comparison was a small improvement
(5.12 -> 4.96 s median). No projected sampling gain is claimed. Exact node/filtered/global/local proposal handling was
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

## Explicit cache-layout audit (2027-01-03)

On the integrated hybrid identity driver, 288 sites / 88 particles,
8192 samples, 32 chains, micro=120, three threads, compare explicitly
forced cache layouts on the actual same complete random stream. Three
reordered repeats per layout:

| Raw cache | Median wall (s) | Median CPU (s) |
| --- | ---: | ---: |
| 16 neighborhoods (current hybrid default) | 13.230 | 36.814 |
| 5 neighborhoods | 14.021 | 39.098 |
| 11 neighborhoods (experimental, includes all two-occupied-neighbor cases) | 13.155 | 36.874 |

All sampled configurations, signed logs, chain endpoints, RNG state and
counters were byte-for-byte identical. The five cache lanes cover
85.08% of the actual occupied neighborhoods; eleven cover 98.74%.
On a separate exact fixed gauge-TR projected 96-root pool, median
energy/gradient kernel 16/5/11/no-cache = 8.525/9.654/10.269/11.068 s.
Energy-only medians 7.176/7.225/7.309/7.244 s. All output hashes were
identical. There is no robust advantage to replacing the full table
in hybrid raw, and the full table is preferred for these projected
root evaluations. **No production change** from the experimental
eleven-lane layout.

The earlier matched full-step integration and raw timing results
remain valid; this audit clarifies the actual driver/layout and avoids
attributing measured speedups to the wrong cache representation.
Reproducible optional experiment patch, script, and fixed-stream JSON:
reference_results/pf_raw_table_20270102/layout_audit/.
