# Exact backflow kernel optimization, 288 sites / 1024 training samples

Sequential two-step SR timings on AMD EPYC 9V74 with 3 BLAS threads.
Same 72-site translation encoding, physical 288-site torus, Nf=72, V=3.5,
t=1, t1=-0.5, t2=0.5, Pfaffian + bond backflow, 16 chains, burn=16,
thin=2, sweep-size=72, chunk-size=32, SR learning-rate=0.03.
Both before and after already use Woodbury SR and exact low-rank hop ratios.
The before run is recorded in `../periodic72_sr_288_1024/benchmark.json`.

| Seconds | Before | After |
|---|---:|---:|
| Step 1 total (starts at zero backflow) | 66.630 | 47.336 |
| Step 2 sampling + current local energy | 83.398 | 55.235 |
| Step 2 derivative calculation | 6.327 | 6.124 |
| Step 2 SR direction | 0.817 | 0.789 |
| Step 2 line-search | 23.454 | 13.534 |
| Step 2 total (nonzero backflow) | 113.997 | 75.682 |

Step-2 total time decreases 33.61%, a 1.51x speedup. Sampling plus current
energy decreases 33.77%; candidate line-search energy time decreases 42.30%.
No changes to sample count, burn, thin, wavefunction, backflow range or guards.
These are single timings, not an asymptotic performance or convergence claim.

## Exact implementation changes

- Cache the current `F R.T`, where `R` is the configuration-dependent backflow
  transformation. For a hop, construct only the sparse change `dR`, retaining
  every term in `dA = dR F R.T + R F dR.T + dR F dR.T`.
- Update cached projection columns only after acceptance. A small column
  permutation maps canonical occupied order to storage, avoiding an Ns-by-Nf
  copy/reorder on every accepted move.
- Generate the same sorted empty-site list with an occupancy bitmap, using
  the same RNG calls as the original set-difference implementation.
- For Metropolis probabilities only, use the exact identity
  `log|Pf(A)| = 0.5 log|det(A)|`. Complex hopping ratios and accepted-state
  phase caches still evaluate the Pfaffian directly. No phase/sign is
  reconstructed by taking a complex square root.

Existing periodic reconstruction, residual/conditioning checks and full
fallbacks remain. No new dependencies or production options are required;
the default `--amplitude-kernel cached` selects the optimized path.
Caches are rebuilt from theta and configurations on resume; checkpoint
formats and Markov/RNG state are unchanged.

An additional fixed-rank-three/six-dimensional Pfaffian update was tested.
It was algebraically correct but slower on this NumPy workload (about
80.0 s for step 2) and was not selected for production.

## Numerical checks

Compared against full transformed matrices, including complex backflow,
singular-root fallbacks, repeated inverse updates and a 288-site/Nf=72 case.
Sampler/energy/fused-observable/continuation/resume regressions passed.
For the production-sized before/after benchmark:

- Initial parameters and step-1 parameters match bit for bit.
- Chain endpoints and RNG states match after both steps.
- Both recorded pre-update MC energies match exactly.
- Final parameter maximum absolute difference is 1.39e-17.
- Both iterations accept their first line-search candidate.

Numerical checks, component timings and source hashes are in `comparison.json`.

To measure the selected implementation on another machine:

```bash
python ed_benchmark/vmc_zeroT/benchmark_periodic72_steps.py \
  --variants periodic72 --samples 1024 --steps 2 --threads 3 \
  --output results/backflow_kernel_timing
```

Setup and separate final evaluation are excluded from per-step times.
