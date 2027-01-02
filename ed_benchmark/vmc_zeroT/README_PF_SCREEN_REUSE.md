# Reuse the raw draw on a guarded commuted-screen fallback

The `commuted-guarded` sector-screen method first estimates every
permitted sector using the commuted Hamiltonian estimator. If its existing
numerical / noise guard requests direct PAV, the direct estimator now
uses the already drawn raw configurations, image logs of the identity,
and sampler counters. The original seed and stream are exactly the same
as the fresh raw draw that the direct fallback previously repeated.
The order and multiplicity of the samples are preserved; direct
Hamiltonian numerators, projectors, uncertainty and completeness checks
are unchanged. If the first draw itself fails, direct fallback keeps
the previous redraw behavior. Direct-only and guard-pass paths do not
skip any scientific work.

This improvement affects only cases where guarded screening actually
falls back, not VAP/SR iteration time. It does not change the sector
shortlist rule or drop any sector.

A 144-site, Nf=44, V/t=4, periodic72, 256-sample, 32-chain,
micro=120, 3-thread frozen-state test compared the direct fallback
with a fresh draw vs the same draw reused (two reversed-order pairs).
All returned sector values, uncertainties, completeness and sampler
statistics compared exactly equal. The direct part was 2.74 s fresh
vs 2.12 s reused (1.29x), excluding the preceding commuted screen.
The actual guard passed in that test, so this is a simulated fallback
benchmark, not a claim that every job benefits.

Tests:
```bash
pytest -q test_pf_screen_reuse.py test_fullpf_sector_search.py test_vmc_screen_commuted.py
```

The same test at 288 sites / Nf=88 resolved 96 ordinary and
gauge-compensated sectors (144 unique images). The commuted guard
actually requested direct PAV in both pairs. Full guarded-screen time
including the first draw and commuted calculation was 40.00 s fresh
vs 37.63 s reused (1.06x), and the direct fallback itself was
27.10 s vs 24.73 s (1.10x). Every result dictionary agreed exactly.
The guard remains the original one; no thresholds were changed.

Reproduce on the same 3-thread frozen seed:
```bash
python -u ed_benchmark/vmc_zeroT/benchmark_pf_screen_reuse.py \
    --output results/screen_reuse_bench.json --sites 144 288 --samples 256
```
The raw paired rows are in
`reference_results/pf_screen_reuse_20270102/actual_144_288.json`.
