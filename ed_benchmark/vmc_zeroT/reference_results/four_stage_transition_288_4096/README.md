# Four-stage transition settings: fixed-pool solver check

This checks the proposed intermediate 4096-sample stage on the 288-site
periodic72 Pfaffian (Nf=72, 20463 real parameters, nonzero bond backflow).
Settings: lr=0.01, requested shift=0.03, original SR tolerance=1e-6,
16 chains, burn=16, thin=2, sweep-size=90, chunk-size=32, three BLAS threads.
The checkpoint and sample RNG are the same construction used by the earlier
refinement benchmark; this is not the unavailable random_0001 step-281 state.
Hardware and source hashes are in benchmark.json.

| Measurement | Legacy diagonal parameter CG | Preconditioned sample CG |
|---|---:|---:|
| Solver time / seconds | 39.355 | 3.971 |
| Iterations including retries | 929 | 88 |
| Actual absolute shift | 3 | 0.03 |
| Extra relative diagonal shift | 0.01 | 0 |
| Residual for requested regularizer | 4.50e-4 (failed) | 7.83e-7 (passed) |
| Line-search trials | 1 | 1 |
| Reweighting ESS / 4096 | 3677 | 3605 |

No sampling or precision reduction. The low-rank approximation is only a
preconditioner, and the original parameter-space equation is checked. The
legacy final residual 8.81e-7 belongs to its changed regularizer, not the
requested shift 0.03. Both candidates passed correlated line search.

This single-state check establishes feasibility of the transition settings,
not that four stages converge faster or reach lower independent energies.
The test is on a different CPU from the earlier 8192-sample benchmark; do
not compare absolute times across those reports. Production damping guards
remain in place for other states.

```bash
python ed_benchmark/vmc_zeroT/benchmark_periodic72_refine.py \
  --checkpoint PATH/TO/periodic72/checkpoint.npz \
  --samples 4096 --shift 0.03 --learning-rate 0.01 --threads 3 \
  --output results/transition_solver_check
```
