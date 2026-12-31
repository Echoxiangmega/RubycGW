# Exact full-channel triangle correlation optimization

Extend the existing one-hop Pfaffian minor reuse to standalone full
LC/pseudospin/bond measurements (four operator channels). If every
triangle is an explicit anchor, all bilinear products on distinct
triangles commute, so an operator product needs only one orientation.
Mirror the full Gram matrix by simultaneously exchanging triangle and
operator-channel indices. Do not mirror products on the same triangle
(noncommuting), or use this shortcut with incomplete anchors.

This does not restrict the wavefunction, quantum sectors, or measured
operators; no image probes are introduced. The earlier exact
competition-only LC route retains its arithmetic. The full-channel
cache is not enabled in joint pair-origin measurement because the
pair estimator dominates cost there and measured benefit was unstable.
The all-anchor mirror remains an exact operator identity irrespective
of joint or separate measurement.

## Actual 144-site V/t=4 frozen Pfaffian replay

64 draws on the same pool, three alternated calls, one CPU per kernel,
individual-image and Gram output compared to the original complete
kernel.

| intrinsic / physical state | images | anchors | old/new median CPU s | gain |
|---|---:|---:|---:|---:|
| LC source raw | 1 | 48 | 1.711/.603 | 2.836x |
| LC signed M/sg_A1 real | 96 | 2 | 5.919/4.566 | 1.296x |
| CO source raw | 1 | 48 | 1.628/.568 | 2.869x |
| CO Gamma/lg_A1 | 48 | 2 | 4.478/3.607 | 1.241x |

All projected outputs bitwise equal; raw mirror changes the roundoff
summation order, maximum discrepancy 1.31e-15. These are correlation
kernel timings, **not whole VMC job speedups**.

Joint exploratory test (16 draws, one pair origin) returned all seven
output arrays bitwise identical, but caching the full triangle channel
inside the joint pair sweep had only 1.033x LC and .962x CO CPU gain.
This is why the default joint path does not enable that extra cache.

Independent exact Fock projected correlation and signed full
bond/pair/pseudospin/joint/native regressions passed. Additional Ns144
sparse intrinsic-image nodes with active backflow (323 ordinary,
465 signed real) yielded bitwise identical full-channel outputs. The
raw all-anchor full mirror sparse test matched within 2.8e-17.
The near-cancelled projected root fallback remains unchanged.

Reproduce with your supported frozen projected PF checkpoint directories:
```bash
python benchmark_pf_full_corr_cache.py RUN --modes raw projected --output replay.json
python test_fullpf_lc_cache.py
python test_fullpf_projected_correlations.py
python test_gauge_vmc_full_orders.py
```

## 288-site embedded-state replay (additional evidence)

The source checkpoints here are frozen Slater states converted via the
exact determinant/Pfaffian embedding, **not trained 288-site PF ground
states**. Same backflow and Jastrow. Raw runs:64 draws, all96 anchors.
Projected runs:16 draws, two anchors, actual independently established
supported primitive sectors; two alternated CPU timings.

| state | mode | computed images | unique | old/new median CPU s | gain | max output difference |
|---|---|---:|---:|---:|---:|---:|
| LC opposite | raw | 1 | 64 | 7.348/2.826 | 2.600x | 1.89e-15 |
| CO even | raw | 1 | 64 | 8.064/3.495 | 2.307x | 3.92e-16 |
| LC opposite | K/lg_A1 quotient | 72 | 16 | 6.079/5.235 | 1.161x | 0 |
| CO even | Q=(3/4,1/4), none | 48 | 14 | 3.880/3.412 | 1.137x | 0 |

Both projected outputs bitwise equal. Gamma is excluded for the CO raw fixture (nonzero supercell Bloch character); no forced-Gamma comparison. The benchmark now requires explicit --embedded-projectors for raw Slater input. These are isolated full-channel correlation kernel timings, not whole-VAP speedup.
