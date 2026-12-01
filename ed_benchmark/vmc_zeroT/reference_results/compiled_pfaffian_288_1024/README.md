# Strict compiled Pfaffian kernels: 288 sites / 1024 training samples

AMD EPYC 9V74, 3 BLAS threads, Nf=72, Pfaffian + bond backflow, 72-site
translation encoding on a 2x2 supercell torus. V=3.5, t=1, t1=-0.5, t2=0.5,
16 chains, burn=16, thin=2, sweep-size=72, chunk-size=32, learning-rate=0.03.
No sampling, wavefunction or regularization parameters were reduced/relaxed.
Numba 0.68.1, NumPy 2.3.5, SciPy 1.17.0; source hashes are in the JSON.

| Seconds | Previous NumPy cache | Compiled, same second step |
|---|---:|---:|
| Sampling + current local energy | 55.235 | 23.335 |
| Derivatives | 6.124 | 5.995 |
| SR solve | 0.789 | 1.024 |
| Line search | 13.534 | 4.368 |
| Complete SR step | 75.682 | 34.723 |

The initial step took 30.234 s. Nonzero-backflow steps 2/3/4 took
34.723/34.334/33.495 s (mean 34.184 s). The comparable second-step speedup
is 2.18x, with time reduced by 54.12%. Warm-step mean speedup is 2.21x.
Both reference iterations and all four compiled iterations accepted trial 1.
These are local single-run timings, not promises for different hardware,
later sample stages, arbitrary states, or time to convergence.
Peak training RSS was about 654 MiB, including the compiler/runtime.

## What is compiled

The original exact coordinate-row update is retained. Compiled kernels
remove Python loops, temporary indexed copies and repeated small-array
construction from Pfaffian elimination, sparse transformed matrices,
projection rebuilds, hop proposals and accepted inverse/projection updates.
Tied F derivatives accumulate the sparse upper triangle directly instead
of constructing a full Ns-by-Ns derivative per sample.

All kernels use float64/complex128, `fastmath=False`, no parallel reductions
and no RNG. The Python Generator, proposal distribution and acceptance rule
are unchanged. Residual/conditioning checks, periodic reconstruction and
full-ratio fallbacks remain. NumPy is retained as an independent backend.
Current compiled acceleration targets Pfaffian paths; Slater keeps its
existing numerical implementation.

## Accuracy and SR damping

A production-sized replay starts from the same reference step-1 checkpoint
and executes the next 1024-sample SR step using the compiled backend:

- Same chain endpoints and RNG states.
- Pre-update MC energy identical; correlated candidate energy difference
  2.84e-14.
- Final parameter maximum difference 1.47e-17, relative norm difference
  1.95e-16.
- All four benchmark steps use Woodbury at requested absolute shift 0.05,
  zero relative shift and zero adaptive-regularization retries. Relative
  residuals range from 1.83e-15 to 2.85e-15.

An unregularized SR metric is rank deficient when there are 20463 real
parameters and only 1024 complex samples: its rank is at most 2046 after
centering. Routine `SR_SHIFT=0.05` is not an error. Rare near-node derivatives
or an unsuccessful solve can still trigger extra adaptive damping later.
Compiled kernels do not remove that mathematical issue or disable checks.

The existing solver first checks Woodbury against the parameter-space
equation, falls back to checked CG if needed, and retries/increases absolute
and relative diagonal regularization when necessary. Logs report
`[SR damping]`; `history.csv` records `sr_shift_effective`,
`sr_relative_shift`, `sr_regularization_retries`, and
`cg_relative_residual`. The tolerance is not loosened. Adaptive damping
changes the optimization direction/trajectory, not the fixed-state energy
or observable formula. Persistent damping is not evidence of convergence.
If all attempts fail, the checkpoint is preserved and the run stops rather
than applying an inaccurate direction.

## Enable and reproduce

Install once in the same environment used by the batch job:

```bash
python -m pip install 'numba>=0.59'
# Alternatively, from the repository root:
python -m pip install -e '.[perf]'
```

The production script defaults to `KERNEL_BACKEND=auto`: Numba when available,
NumPy otherwise. Use `KERNEL_BACKEND=numba` to require the compiled backend;
`KERNEL_BACKEND=numpy` selects the reference. The actual backend is printed
in `[init]` and saved in `summary.json`. First use can compile/cache kernels;
fresh workers reuse disk caches. No checkpoint-format change is required.

```bash
python ed_benchmark/vmc_zeroT/benchmark_periodic72_steps.py \
  --variants periodic72 --kernel-backend numba --steps 4 --samples 1024 \
  --threads 3 --output results/compiled_pfaffian_timing
```

Setup and separate final measurements are excluded from per-step times;
any compilation occurring inside a timed step is included.
