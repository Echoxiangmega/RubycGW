# Guarded coherent projection derivative accumulation

For the larger full-space projected PF calculation (at least 288
orbitals), the full pairing derivative from each regular image may be
accumulated directly into the coherent numerator, weighting its sparse
row outer products as they are written. This avoids zeroing an entire
full derivative scratch row and reading it again to multiply by the image
weight. It is the same algebraic complex128 sum, with a different
floating-point association. Jastrow and backflow derivatives retain the
same arithmetic. No image, physical configuration or variational
coordinate is removed; the initial conditions, sampler, all-sector
coverage and exact SR control are unchanged.

The optimized path is used only for complete image quadrature with
multiple image roots, appropriately full pairing rows, and adequately
conditioned coherent amplitude (absolute denominator >= 1e-6 times
the sum of moduli of weighted image amplitudes). The raw one-image
path, smaller lattices, stochastic probes, restricted orbit scatter,
single-image blocks, near-cancelling projections and node-safe
amplitude fallback retain the original arithmetic. If a periodic
restriction is being folded from full rows, the original signed orbit
map still applies only after the sum.

## Actual fixed-pool comparison

288 sites, 88 particles, V/t=4, t1=-.5, t2=.5,
nonzero Jastrow/backflow and perturbed periodic LC initial state.
Actual 192 sampled configurations per fixed pool, 3 PF threads,
all projector images, two reversed-order pairs:

| Projected gradient/energy kernel | Base median (s) | New median (s) |
| --- | ---: | ---: |
| Ordinary projection, 288 images | 28.891 | 26.425 |
| Gauge-compensated TR projection, 192 images | 23.492 | 21.241 |

All energies agreed exactly; gradient maximum absolute difference
8.54e-14 and relative L2 below 7e-16; Jastrow derivatives exact.
This is about 1.09–1.11x for the measured energy/gradient kernel.
A 144-site trial showed no speed benefit, motivating the size guard.
It is not a full VAP step or scan speedup.

Six selected regression tests passed including direct weighted full
derivative vs completed unweighted-row reduction, end-to-end signed TR
multi-image vs single-image batching, near cancellation guard, gauge
sectors and the existing exact kernel tests.

Replay:
```bash
PFOPT_CACHE_NEW=cache_stream python -u ed_benchmark/vmc_zeroT/benchmark_pf_projected_stream.py \
    results/projected_stream.jsonl --base /path/to/4f53b86-checkout \
    --new /path/to/new-checkout --jit-root /path/to/numba-cache \
    --pairs 2 --cases grad/288/192 gradgauge/288/192
```
Raw fixed-pool results: reference_results/pf_projected_stream_20270103/.
