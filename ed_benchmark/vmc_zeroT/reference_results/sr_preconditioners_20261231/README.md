# Fixed-physical-state SR research benchmarks (not production options)

All measurements solve the same requested ridge equation at shift 0.05,
tolerance 1e-6, with 8192 actual samples, 32 chains, sweep124, 3 CPU.
Raw 288 restricted design = 16384 x 20463. The 144 real-TR full-space
test has 4671 unique roots and design 4671 x 20607, starting from an
expanded periodic intrinsic state (no release perturbation).

Results:
- Norm rank32/64/128/256: comparable Krylov iterations 416/416/408/408
  and exact residuals <1e-6. No justification to change rank64 default.
- Sample pivoted Cholesky and whitened randomized Nyström low-rank
  preconditioner: 64/128 ranks 408–424 iterations, no meaningful
  convergence improvement over norm selection. Parameter diagonal and
  parameter Nyström (0/64/128/256) all failed original tolerance after
  600 iterations; residual 1.60e-4 to 1.15e-5. Rejected for production.
- Repeated mixed-precision blocks: exact residual 3.79e-7 but 700
  iterations (400 single precision), 37.42 s vs exact 31.82 s. Rejected.
- Early low-precision matvecs before the existing reliable restart;
  original double precision equation independently checked. At 288,
  exact baseline 26.47 s / 416 iter / 7.68e-7; early 100 single
  25.67 s / 416 / 8.45e-7; early 300 single 21.26 s / 472 / 6.77e-7.
  Difference from exact direction norm relative 5.73e-7. 144 TR
  exact 2.73 s, early mixed 1.54–1.47 s with 64 iter, residual2.88e-7,
  direction relative3.32e-7. Extra single precision storage ~0.5x
  original design. These are SR solver times, not complete VAP steps.
  Further numeric guards, memory limit and actual multistep tests
  required before any default production use.

The patches are explicitly experimental, preserving the main production
solver. Reconstruct a standalone module e.g.
```bash
cd ed_benchmark/vmc_zeroT
D=reference_results/sr_preconditioners_20261231
patch -o /tmp/sr_early_mixed_experimental.py unrestricted_sr.py < "$D"/early_mixed.patch
patch -o /tmp/unrestricted_sr_sketch_experimental.py unrestricted_sr.py < "$D"/sketch.patch
PYTHONPATH="$PWD:/tmp:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 \
python "$D"/benchmark_pf_sr_early_mixed_experimental.py --output /tmp/mixed.json
```

## Optional guarded production path

The early-mixed variant was refined into an opt-in setting
`SR_MIXED_ITERATIONS=300` (or raw-only `RAW_SR_MIXED_ITERATIONS=300`).
Default zero reproduces the existing exact solver. Compact complex and
real-TR designs copy only the matrix-vector operator in single precision
for early Krylov iterations, and the original FP64 force, preconditioner,
damping and residual equation are retained. Reproject an accepted mixed
direction through the original matrix or explicitly restart in FP64.
A memory cap or unsupported/overflowing FP32 copy skips this option;
an unsuccessful mixed solve retries the original exact sample CG at
the same shift *before* ordinary checked fallback. No approximation of
the accepted energy or the physical group projection is performed.

Actual matched entire-step tests, 8192 samples, 32 chains, sweep124,
3 CPU, V/t=4, requested shift .05:
- 288 raw72-chart: 54.70 -> 53.07 s full step; SR 26.27 -> 24.21 s;
  exact same sampled endpoint and energy, relative update difference
  5.71e-7, original FP64 residual6.77e-7, extra FP32 copy 639.5 MiB.
- 144 released full 48-image Q=(0,1/2)/A1/TR: 39.32 -> 38.72 s full;
  SR .773 -> .616 s; exact same sampled endpoint/initial E and
  relative update difference2.24e-7, original residual4.16e-7,
  extra copy181.5 MiB. The release perturbation is the benchmark's
  explicit full-parameter noise, not a claim of a trained ground state.

The whole-step improvements are modest; the larger SR-only improvement
seen in the previous fixed-pool experiments is not a universal wall
speedup. Keep this optional when SR is a meaningful fraction of cost.
Synthetic full dense-reference, both compact layouts, overflow/memory
guards, forced exact retry and original ill-conditioned regressions pass.
