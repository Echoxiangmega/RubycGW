# Negative experiment: recycling the previous parameter direction in sample-CG

Two candidate dual starting vectors constructed in the CURRENT sample space,
then scaled to minimize the original parameter residual. They are allowed
only if that residual is <0.8 times the zero-start residual. The target
matrix, force, exact ridge shift 0.05, tolerance, and acceptance check are
unchanged.

Synthetic correlated sample matrices preserved the exact direction but did
not reduce 24 CG iterations. Mature 288-site raw PF from the same exact
Slater embedding, 4096 samples, 32 chains, 1 CPU, two successive independent
pools: both candidate starts rejected by residual guard. Cold 120 iterations,
7.90 / 8.06 seconds, recycled attempt 120 iterations, 8.11 / 8.15 seconds;
directions exactly equal. Do not enable in production. This does not establish
the result for all warm-start/preconditioning strategies.

Reproduction: add the repository vmc_zeroT and this directory to PYTHONPATH;
run test_sr_recycle_experimental.py or benchmark_pf_sr_recycle_experimental.py
with a completed 288-site Slater raw chart source. This is an archived
prototype, not a driver feature.
