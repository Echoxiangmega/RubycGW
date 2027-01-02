# Optional mixed-precision warm start for parameter-row SR

When SR chooses the parameter-space row-block CG solver, a nonzero
`--sr-mixed-iterations` (or its existing raw-only override) now permits a
bounded single-precision **warm start**. The preconditioner still uses the
original double-precision design. The warm-start proposal is checked
against the full original double-precision normal equation, and only
retained if its true residual improves on the original starting point.
The final CG and residual acceptance use the original double-precision
operator at the original shift. If the warm-start trajectory fails the
accuracy guard, retry exact CG from the original start; the original
fallback solver remains available.

This is not a float32 variational ansatz, rank cutoff, or a sample/sector
reduction. It can change the final SR direction by the existing numerical
solver tolerance. It defaults to off, and the extra compact float32
copy is guarded by the memory budget.

For **new** 144-site raw training, the following existing launcher flags
are worth testing, as a pair, against the same seed and model:

```bash
export RAW_SR_PARAMETER_ROW_RANK=256
export RAW_SR_MIXED_ITERATIONS=200
```

With a 3-thread 144-site, Nf=44, 8192-sample raw SR test, this combination
reduced the checked solve cost relative to row rank 64. Timing does not
implicitly carry over to 288 sites or to every seed / shift / stage. The
automatic solver may instead select sample-space CG, particularly at
large parameter counts and small sample budgets. Prior sample-space
mixed-precision support is unchanged: do not enable it indiscriminately.
Check the recorded `sr_cg_space`, `sr_mixed_iterations_used`,
`sr_fixed_shift_relative_residual` and effective shift. The previous
default `RAW_SR_MIXED_ITERATIONS=0` remains exact and unchanged.

Changing these optimizer options on an existing result root changes its
training identity. Keep the existing options if resuming a previously
computed stage, or create a new output root for the changed settings.

`cg_iterations` counts the final double-precision iterations (and any
exact retry); `sr_mixed_iterations_used` separately records warm-start
iterations, `sr_mixed_seconds` records warm-start elapsed time, and
`sr_mixed_warm_accepted` indicates whether that proposed start improved
the original residual. The final accepted residual remains
`sr_fixed_shift_relative_residual`.

Regression: `pytest -q test_sr_parameter_row_mixed.py
test_sr_parameter_row_preconditioner.py test_sr_mixed_precision.py`.

## Matched full-step evidence (not a converged scan)

On AMD EPYC 7763, 3 PF and BLAS threads, Python 3.12.16, NumPy 2.3.5,
SciPy 1.17.0, Numba 0.68.1, the warmed same-state/seed full raw-step
benchmark used periodic72, Ns=144, Nf=44, V/t=4, t1=-0.5, t2=+0.5,
8192 samples, 32 chains, micro=120, burn=6, thin=1, LC opposite seed.
The order of modes was A/B/C then C/B/A. No other heavy benchmarks ran.
All six sampled energies, random-stream endpoint counters and occupations
matched, with the original 0.05 SR shift and residual <= 1e-6.

| row rank | mixed iterations | median full step (s) | median SR (s) |
| ---: | ---: | ---: | ---: |
| 64 | 0 | 23.69 | 13.77 |
| 256 | 0 | 20.10 | 11.48 |
| 256 | 200 | 15.42 | 7.70 |

This is 1.54x for the measured full raw iteration and 1.79x for its SR
part, not a projected-stage or whole-scan speedup. Compared with rank
256 alone the full step was 1.30x. The maximum difference in the accepted
parameter update relative to the rank-64 solve was 1.06e-6 in L2 norm.
The full output is in
`reference_results/pf_mixed_row_20270102/144_lc_8192.json`.

```bash
python -u ed_benchmark/vmc_zeroT/benchmark_pf_mixed_row.py \
    --output results/benchmark_144_lc.json --sites 144 --samples 8192 \
    --seed lc_opposite --passes 2
```

This benchmark replays identical initial parameters and chain RNG for each
mode; it does not measure long-run convergence or Monte Carlo autocorrelation.

## 288-site raw late-budget follow-up

With the same three threads, geometry and couplings, using Nf=88,
16384 samples and a PS-CO-even seed (32 chains, micro=120, burn=6,
thin=1), the automatic solver chose parameter-space CG. The two
matched A/B/C then C/B/A repetitions measured:

| row rank | mixed iterations | median full step (s) | median SR (s) |
| ---: | ---: | ---: | ---: |
| 64 | 0 | 127.36 | 79.03 |
| 256 | 0 | 113.77 | 67.15 |
| 256 | 200 | 94.47 | 49.08 |

The combination was 1.35x for the measured full raw iteration and
1.61x for SR. All six sampled energies, occupations and RNG endpoints
were identical; the requested shift was 0.05, all residuals below
1e-6 and the largest accepted parameter-update L2 difference relative
to the rank-64 solve was 9.86e-7. The cumulative process RSS peaked at
about 4.14 GiB for these mixed runs. The raw evidence is
`reference_results/pf_mixed_row_20270102/288_psco_16384.json`.

```bash
python -u ed_benchmark/vmc_zeroT/benchmark_pf_mixed_dual.py \
    --output results/benchmark_288_psco_16384.json --sites 288 \
    --samples 16384 --seed ps_co_even --passes 2 \
    --modes 64:0:0 256:0:0 256:200:0
```

For a new 288-site run that alternates large and smaller raw sample
budgets, the optional `RAW_SR_MIXED_DUAL=1` from
`README_PF_MIXED_DUAL_SR.md` can be used along with the row settings:
when the sample space is smaller the guarded compact sample factor
has priority, and when the parameter space is smaller the row solver
uses its guarded mixed warm start. If the mixed direct factor fails,
the pre-existing sample solver settings govern the fallback; actual
factor use and residual should be checked in the trace.
