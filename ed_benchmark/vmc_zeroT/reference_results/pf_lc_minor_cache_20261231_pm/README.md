# Reusing one-hop factors in exact triangle-current correlations

The local transition ratio for a backflow Pfaffian move can be written
as a Pfaffian of a small skew matrix (rank at most three orbital changes
for one hop). For two hops on separate triangles, if neither endpoint
appears in any orbital row support of the other hop, their orbital
changes are additive. Store each one-hop small-block contraction and
form only the cross blocks in the corresponding two-hop minor. The
original combined moving-slot/response-column ordering, scalar
contractions and small Pfaffian pivot ordering are retained.

The optimized path is used only for the exact competition-only LC
measurement with at least 144 sites and active backflow. It does not
change Hamiltonian, wavefunction, physical projector, MC samples, pair
order measurements or SR training. Shared endpoints, overlapping
backflow maps, intrinsic image nodes, unsafe inverses, tiny or invalid
transition ratios and nearly-cancelled projected amplitudes all use the
original complete calculation. No image probes or reduced operator
basis are introduced beyond the existing competition-only mode.

## Tests

- 3537 independent additive two-hop pairs across 72/144/288 sites:
  single- and two-hop ratio differences zero to printed precision.
- Actual 144-site sparse NF=2 backflow projected roots with 323 ordinary
  and 465 signed-real intrinsic image nodes: all four output arrays
  identical to the original kernel. Artificial nearly-cancelled root
  (not a physical projector) used only to verify the numerical fallback
  gives identical arrays.
- Existing exact projected Fock operator-product regression, including
  shared sites and raw nodes, passes at max error <= 1.9e-15.
- Existing signed full bonds/pseudospin/pair/joint/native comparisons
  pass versus direct Fock calculations, including 528 sparse nodes.

## Matched frozen-state correlation kernel timings

One CPU per kernel call, 64 draws, deduplicated unique roots, three
alternated repeats, existing physical LC/CO competitors at V/t=4.
The reference 288-site trials are exact Pfaffian embeddings of frozen
Slater backflow states (not optimized PF ground states).
These are LC kernel timings, not whole-job speedups. Timings were
recorded before the final conservative near-cancellation fallback;
the added fallback is separately exercised by the regression above.

| Sites | State / physical projection | Unique roots | Images | old/new median CPU s | gain |
|---|---|---:|---:|---:|---:|
|144|LC opposite, signed M=(0,1/2), sg_A1 real|41|96|5.763/4.348|1.326x|
|144|CO even, Gamma/lg_A1 complex|52|48|3.686/2.734|1.348x|
|288|LC opposite, K/lg_A1, exact 72 quotient|62|72|18.586/15.374|1.209x|
|288|CO even, Q=(3/4,1/4), translation only|54|48|11.519/9.645|1.194x|

Means, correlation Gram matrices and per-frame second moments matched
the original kernel (maximum absolute difference 1.11e-16 in the
four physically supported cases).

Important: the 288 CO fixture has nonzero supercell Bloch character.
Gamma is mathematically excluded; do not benchmark or infer physics
from its numerically almost-zero Gamma projection. The supported
primitive Q=(3/4,1/4) was chosen by an independent raw overlap screen,
not from the seed name. The benchmark requires explicit projectors for
raw Slater input fixtures.

Reproduce the numerical regression:
```bash
python test_fullpf_lc_cache.py
python test_fullpf_projected_correlations.py
python test_gauge_vmc_full_orders.py
```

Frozen replay with your own checkpoint directories:
```bash
python benchmark_pf_lc_cache.py PF_PROJECTED_RUN --output replay.json
python benchmark_pf_lc_cache.py RAW_SLATER_RUN --embedded-projectors 3/4,1/4:none --output replay.json
```
Use the actual supported momentum/irrep of your own raw state, not the
example label if it has different boundary conditions. CPU vs wall
timings differ with executor load.
