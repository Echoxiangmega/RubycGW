# Fixed-shift SR at 288 sites and 8192 training samples

Intel Xeon Platinum 8370C, 3 BLAS threads, NumPy 2.3.5, SciPy 1.17.0,
Numba 0.68.1. Number-projected periodic72 Pfaffian, 2x2 supercells,
Nf=72, 20463 real parameters, bond backflow, V=3.5, t=1, t1=-0.5, t2=0.5.
16 chains, burn=16, thin=2, sweep-size=90, chunk-size=32, lr=0.005,
requested shift=0.05, original parameter-space relative tolerance=1e-6.

Both solvers use the identical parameters, samples, local energies, full
Jacobian and gradient. The start is the nonzero-backflow checkpoint after
the previous four-step benchmark (parameter SHA256 in JSON), not the user's
unavailable step-170 checkpoint. Training sample count and numerical
precision are unchanged. Kernel and optimizer source hashes are archived.

| Measurement | Legacy parameter CG | Preconditioned sample CG |
|---|---:|---:|
| SR solve, seconds | 226.575 | 117.775 |
| CG iterations, including retries | 838 | 344 |
| Requested absolute shift | 0.05 | 0.05 |
| Actual absolute shift | 5 | 0.05 |
| Extra relative diagonal regularization | 0.01 | 0 |
| Adaptive regularization retries | 2 | 0 |
| Residual with requested, unchanged regularization | 1.93e-4 (failed) | 9.99e-7 (passed) |
| Line search, seconds | 66.384 | 60.885 |
| Line-search trials | 1 | 1 |
| Reweighting ESS / 8192 | 8022 | 7934 |

The old solver's final residual 7.82e-7 applies to the **changed** regularizer
5 I + 0.01 diag(S). The new solver certifies (S + 0.05 I)x=g itself. Its
64-column preconditioner took 0.783 seconds. It approximates only the
preconditioner, never the SR matrix, force, wavefunction or observables.
Acceptance checks the original parameter-space residual. The requested
100-iteration budget can extend to 400 at the same shift before fallback.

SR time decreased by about 48% (1.92x speedup). Shared setup components:
sampling 345.182 s, current local energy 78.069 s, derivatives 73.444 s.
Adding these to each method's solver and line-search times gives
789.654 versus 675.354 seconds, about 14.5% less time. These are component
sums sharing a single pool, not two independent end-to-end worker runs.
Sampling and derivatives were not accelerated by this change. Timings are
single-run measurements and must not be transferred directly to other CPUs.

Both line searches accepted, but their reweighted energies are not independent
validation of energy improvement or long-run convergence. Fixed-shift solving
does not guarantee that every state will avoid damping. If sample CG fails
the original residual check, the existing checked parameter CG and explicit
adaptive damping remain available; all failures preserve the checkpoint.

Reproduce on a new output directory, optionally using a saved compatible
periodic72 checkpoint:

```bash
python ed_benchmark/vmc_zeroT/benchmark_periodic72_refine.py \
  --checkpoint PATH/TO/checkpoint.npz --samples 8192 --threads 3 \
  --output results/refine_8192_check
```

Without `--checkpoint`, the script initializes an lc_same seed. `--save-pool`
saves the full Jacobian (about 2.5 GiB) for later `--pool DIR` comparisons.
The production default is `SR_PRECONDITIONER=auto`; `diagonal` restores the
legacy CG path. Complete diagnostics remain in history.csv with compact logs.
