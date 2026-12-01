# 288-site / 1024-sample SR comparison

Measured on 2026-12-01, sequential fresh worker processes, AMD EPYC 9V74,
3 BLAS threads. Both variants use the same 288-site physical torus, Nf=72,
t=1, t1=-0.5, t2=0.5, V=3.5 and Pfaffian + bond backflow.
The unconstrained variant is historical ring3 4x4; periodic72 is 2x2 cells.

Controls: 1024 training samples, 16 chains, burn=16, thin=2, sweep-size=72,
chunk-size=32, learning-rate=0.03, SR shift=0.05, tolerance=1e-6.
Both already use exact cached low-rank updates and Woodbury SR (2048 rows).
Final evaluation is a separate 16-sample check and is excluded from timings.

Both begin at exactly the same F/Jastrow/backflow matrix and sampler RNG.
The first-draw chain endpoints and RNG states matched exactly, and the
first-pool energies were identical. Both measured steps accepted trial 1.
Step 1 starts at zero backflow; step 2 starts at nonzero backflow. The two
optimizers have different tangent spaces, hence different updated parameters
and second-step sample trajectories. These are single timings, not a repeated
statistical benchmark or a measurement of time to convergence.

| Quantity | Unrestricted | Periodic72 |
|---|---:|---:|
| Real parameters | 82671 | 20463 |
| Step 1 total, seconds | 69.199 | 66.630 |
| Step 2 total, seconds | 120.750 | 113.997 |
| Step 2 sampling + current energy, seconds | 85.617 | 83.398 |
| Step 2 derivatives, seconds | 8.569 | 6.327 |
| Step 2 SR direction, seconds | 3.210 | 0.817 |
| Step 2 line-search, seconds | 23.354 | 23.454 |
| SR Jacobian, MiB | 1291.734 | 319.734 |
| Training process peak RSS, MiB | 1572.844 | 538.730 |

Per-step time decreased 3.71% on step 1 and 5.59% on step 2; speedup factors
are 1.039 and 1.059. The SR direction is about 3.9x faster, but sampling and
local energies still operate on the full physical configuration matrices.
The factor-of-four reduction in Jacobian storage is not a factor-of-four
reduction in end-to-end training time. Source hashes are retained in the JSON.

Reproduce from repository root, using a new output directory:

```bash
python ed_benchmark/vmc_zeroT/benchmark_periodic72_steps.py \
  --steps 2 --samples 1024 --threads 3 \
  --output results/periodic72_sr_1024_timing
```

The benchmark also supports `--initial-backflow 0.01` for starting both
branches at the same nonzero-backflow state.

`benchmark.json` includes a separate check of the production defaults:
`random_0000` and `random_0001`, with the stable RNGs derived from 2026,
both report `pair_shell_randomized=true`, selecting 5 of 9 degenerate pair
modes. Their initial block populations are respectively (18,18,18,18) and
(18,16,18,20). These are initialization diagnostics, not optimization masks.
