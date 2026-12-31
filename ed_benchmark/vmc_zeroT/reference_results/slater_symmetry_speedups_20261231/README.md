Synthetic, reproducible kernel and single-step timings on the same cloud CPU
configuration (3 threads, BLAS configured per script). These are not converged
physical energies or a phase diagram.

- sparse_288_matched_8192.jsonl: prior/current determinant sparse cache
  (before shared Jastrow Green reuse), 8192 samples, 32 chains,
  sweep124, burn6. Raw and exact 12-image Bloch quotient, same initial
  wavefunction, same RNG/endpoint. Same requested SR damping; raw update
  tolerance induces small numerical differences. Full quotient derivative
  and reweighted E match within numerical precision.
- slater_pf_identical_wavefunction_128.jsonl: embed Slater determinant
  into rank-N Pf for scalar local energy comparison, no pairing optimization.
  Actual same configurations, full physical projector, identical signed wave
  amplitude. Derivatives use different parameter charts and are not required
  to agree; timings are illustrative and not whole-run speed ratios.
- shared_jastrow_green_288_replay.txt: median 3 alternating timings on
  identical 256-sample pools and RNG trajectories; exact known-log and
  verified invariant-Jastrow field sharing, reuse Q A^-1 for backflow tangent.

Run benchmark_slater_matched_steps.py, benchmark_slater_pf_same_state.py and
benchmark_slater_sparse_replay.py to reproduce under current hardware. For the
baseline module, extract the actual version of slater_projected.py with git
show d1aa45d:... or f109a10:... respectively.

### 同一初始 Slater 物理状态的 72-site 多步优化检查

72-site / 22 particles, V/t=4, t1/t=-0.5, t2/t=0.5，两个起点分别
为 LC opposite 与 CO even 的扇区引导 determinant。PF 将同一状态
按 rank-N 外积嵌入；初始样本逐点能量一致。每种 30 raw + 16 VAP
步、1024 training samples、32 chains、sweep55、3 CPU；独立能量
8192 samples 和关联 1024 samples。提前固定 LC K/A2、CO Gamma/A1
以检验工作流，而非全部扇区寻优。

|起点|ansatz|raw E/N|VAP E/N|VAP SE|LC intertriangle|CO intertriangle|
|---|---|---:|---:|---:|---:|---:|
|LC|Slater|-0.347414|-0.349094|0.000196|0.3513|0.0619|
|LC|PF|-0.333344|-0.348804|0.000268|0.3982|0.0410|
|CO|Slater|-0.344783|-0.346930|0.000864|0.0468|0.2093|
|CO|PF|-0.321034|-0.330635|0.001056|0.0318|0.1582|

PF 变分空间包含 Slater 的初始物理状态，但有限优化步数不保证
优化到同一或更低能量。LC 的 VAP 差约 0.87 个合并标准误；CO 的
PF 仍明显欠收敛。不能据此判断哪个热力学相稳定，也不能保证
PF 因表达能力大便有更快的收敛。四组逐步数据见 CSV，
独立评价与初态误差见 `convergence72_summary.json`。

### Cached raw occupancy/backflow and conservative inverse guard

The PF sampler reuses its occupied-site mask, candidate backflow-row buffer
and unchanged row entries. It updates/reverts the two occupations exactly,
while global replacement rebuilds the rows. This is not a change of
proposal distribution, Metropolis probabilities, or sweep length.
The old and cached kernels had identical whole sample sequences and
all acceptance/rebuild counters in all four 144/288-site raw 8192-sample
(32 chains, sweep124, 3 threads) test cases. Wall times 144 raw
11.69→10.28 s (uniform), 11.50→11.03 s (balanced and factorized filters);
288 35.32→34.45 s and 22.57→22.86 s respectively. The latter two are
small/mixed improvements, not a universal speedup. Independent 72/144/288
full row reconstruction/dense replay with and without bond backflow passed.

The Slater inverse check now uses the existing generic conservative
l1 complex majorant and checked residual instead of several dense
absolute-value/identity temporaries. It cannot relax the conditioning
threshold. At 144/288 the alternate same physical 2048-sample projected
tests had identical samples, logs, energy and derivatives; timings were
mixed under concurrent CPU workloads. Alternating single-thread inverse
microbenchmarks isolate the guard (see JSONL). Further, reusing existing
occupancy in ranked/ balanced proposals avoids rebuilding the mask.
The experimental option that maintained all of Q A^-1 during sampling
was *rejected*: it preserved identical sequences but cost 1.48–2.48x as
much because accepted steps must update the dense Green matrix.

Reproduction: save each baseline source at commit `d2e9abfc` with
`git show`, then use the corresponding `benchmark_fullpf_raw_rowcache.py`,
`benchmark_slater_guard.py`, or `benchmark_slater_guard_micro.py`.
All raw records retain the kernel label used during the experiment.

The full 262144-sample frozen Slater energy remeasurement completed after
an explicit pause at 65536 and resume, 32 chains, sweep55, thin2, 72
physical images. The source is a two-step functional check, not a converged
state. E/N=-0.25724499996, chain SE=9.43e-5, block SE=1.31e-4,
split R-hat=0.999974, estimated ESS=262144; cumulative evaluation wall
1086 s. See `slater_frozen_262144.json` and the smaller earlier PF test.

The exact Slater -> full PF extension is independently validated for
72 K/A2 and both 144 projected real-TR and nonzero supercell Q.
The real phase is preserved, all local-energy difference <5e-14.
The 72 case completed two PF optimization steps. It remains an optional
new start, not a replacement for independent original PF competitors.

Additional 288 production step with occupancy cache: sampling
23.05→22.47 s, but overall 67.74→74.43 s on concurrent cloud workload
(SR 31.95→37.71 s without any SR code change). The exact same endpoint,
E, reweighted E and SR direction norm/residual were obtained. Therefore
we do not claim this extra row cache guarantees a total-step speedup.

On the 288 matched Slater production steps after the conservative guard /
cached occupancy change, raw 37.27→28.18 s (1.32x), VAP
123.68→116.34 s (1.06x); exact same sample endpoint, local energy,
reweighted energy, and optimizer parameter vector. This is a single
matched comparison under variable cloud load.

Warm start benchmark: Slater raw30 + PF VAP16 from exactly same determinant
physical state rather than direct PF raw30 + VAP16, identical training
budget and independent 8192-sample energy. LC warm E/N=-0.350195(247) vs
direct -0.348804(268), training 143 s vs148 s. CO warm
-0.346308(776) vs direct -0.330635(1056), training 72 s vs142 s.
The warm start improves finite-budget convergence; it does not imply
a thermodynamic phase, or a universal time ratio. No explicit pairing
source is inserted. See `pf_warmstart72_summary.json`.

### 144-site MCMC mixing, rather than just timing

40-step Bloch72 Slater raw sources at V/t=4, Nf44, constant LR .02,
shift .05, 2048 training samples, 32 chains, sweep55. The LC source
has raw E/N=-.35034 and LC intertriangle .384; CO source is independent.
Exact common determinant embedding for PF. Complete physical screen
selects LC Q=(0,1/2)/A1 (weight .930) and CO Gamma/A1 (weight .780).
Compare 2048 sampled configurations in two independent runs, and CO projected with
8192 samples. All records include E, energy ESS/Rhat, diagonal
CO-even/odd and CDW-odd proxy ESS/Rhat. These are not LC-square
mixing diagnostics and must not be used to claim ground-state order.

At 2048 samples the LC projected Slater min ESS/s among the density
proxies improves from about 27 (sweep55) to72 (sweep124), while PF
improves from40 to73. CO mixing is slower: energy Rhat may look excellent
while density proxies are still >1.2. At 8192 CO projected Slater
sweep124→248 raises even-density proxy ESS from371→915 and
Rhat1.079→1.031; PF 971→2779 and Rhat1.024→1.010. Longer sweeps
increase energy wall time but improve slow order sampling. Use shorter
raw sweeps selectively; do not shorten the physically important
projected/final-order sampling just for the energy throughput.
Separate raw/VAP sweep and thin controls are now available.

### Exact competition-only measurement

An opt-in fast path keeps the complete physical projector and exact
two-current LC operator products; CO/CDW are computed from the exact
diagonal occupation covariance. It skips unrelated orbital-pseudospin
products and bond/pair maps. When every triangle is explicitly measured
(no translation anchor reduction), two disjoint even current operators
commute on each sampled ket, so the LC product is computed once and
mirrored exactly. No image probes or factorization. Native Slater and
PF embedding, projected nodes and signed-Fock tests pass.

A 72 K/A2 actual fixed pool (128 samples, 72 images, 1 CPU, excluding
JIT): Slater entire measurement 3.69→2.37 s (1.56x), PF5.07→3.79 s
(1.34x), normalized common fields match <1.4e-17. Actual mature 144 LC
Q=(0,1/2)/A1 quotient, 256 samples, 24 computed images, 2 anchors,
alternating single CPU fixed-pool kernel replay: Slater full old/new/fast
medians 4.61/4.39/3.72 s, PF7.70/7.65/6.48s. LC Gram exact bitwise,
no resolved full default regression. With all 48 raw anchors (64
samples, no subgroup reduction), Slater new full/fast .921/.410 s;
PF1.131/.472 s, LC Gram error <1.2e-16. Old-vs-new full raw short
timings have load variance. No claim that an entire VAP optimization
step is sped up by these correlation-only measurements.


### Additional exact Jastrow pair-matrix class reuse (rejected)

The feature pair matrices have two exact pullback classes in actual signed
144 (48 images each) and one for ordinary 288, but floating row-sum order
can give different row values. The experiment explicitly retained the
per-image linear row terms and factored only exact identical pair matrices.
PF local energies/derivatives/candidate signed roots agree to ~1e-13 or
better. 144 signed 64-sample gradient/joint CPU ratio .948/1.154; larger
512-sample joint .964, sampler .964 with exactly identical RNG configurations.
288 64-sample gradient/joint .897/1.054. Native Slater signed144 128-sample
gradient/joint 1.018/.907. These are mixed/negative, so no production changes.
Raw records PF_jclasses*.json and slater_jclasses144.json.
