# Exact deferred inverse products in spinless PF sampler

A one-hop backflow move writes the skew update as a rank-2r Pfaffian
lemma with r<=3, sparse U, dense rows D, and the old checked
inverse A^-1. The U.T inv U and mixed contractions only need the
few indices in the support of U. For the skew D inv D.T block the last
row of D inv is redundant; it is recovered by antisymmetry. Compute
that row and complete the full inv U vectors only when a proposal is
accepted. Near cancellation or extreme scales, the existing checked
small-Pfaffian polynomial guard rejects the lazy result and recomputes
the original complete contractions. No truncation, probes, precision
change, modified proposal distribution, or changed residual/rebuild
clock is involved. Floating summation association can differ slightly.
The new spinless raw/projected sampler uses this by default for Nf>=40;
a direct low-level caller retains the full-product default. Benchmark
scripts can set trial.pf_lazy_moves=False for an exact reference.

## Validation and timing

test_fullpf_lazy_moves.py checks 1,440 rank1/2/3 proposals and inverse
commits on 72/144/288 sites; max scaled ratio error 2.04e-14, inverse
difference 7.13e-14, updated matrix identical. Raw and projected streams
at micro=7/55/124, correction spans1/2, with/without the early filter
match every configuration, counter, RNG state and amplitude to the
stated tolerance. The existing test_fullpf_exact_speedups.py also
passes, including dense hop/commit/energy, Jastrow invariance, and
raw replay.

Matched 8192-sample raw chain replays (32 chains, micro124, two CPU
threads, same frozen PF parameters; 288 states are exact embeddings of
mature Slater states) retained every configuration, acceptance and
rebuild counter across both routes. CPU time gain is 1.08–1.33x
in measured 144/288 LC and CO cases; wall time varies with cloud load.
See actual_chain_replay.json for all eight matched cases. All
used identical draws. These are sampler timings, not full-VAP speedup factors.

Actual 144-site signed real M/sg_A1 LC trial, 2048 train samples,
32 chains, micro124, both full raw and full projected user-facing
run_fullpf_vap.step, exact candidate energy control:

| phase | sampler wall old/new (s) | total CPU old/new (s) | total wall old/new (s) |
|---|---:|---:|---:|
| raw | 5.12 / 4.44 | 11.68 / 9.22 | 14.97 / 11.59 |
| signed projected, 96 images | 27.13 / 23.57 | 138.20 / 128.74 | 151.26 / 112.17 |

Both accepted first proposal and matched energies, gradient norms,
endpoints and final parameters bitwise. The large wall differences in
SR/control are unrelated to this sampler change and reflect shared load;
the more defensible production evidence is the matched sampler gain.

Reproduce with a frozen PF or Slater checkpoint of your own:

```bash
python benchmark_pf_lazy_moves.py RUN --samples 8192 --threads 2 --output replay.json
python benchmark_pf_lazy_steps.py RUN --samples 2048 --threads 2 --modes raw projected --output steps.json
python test_fullpf_lazy_moves.py
```
