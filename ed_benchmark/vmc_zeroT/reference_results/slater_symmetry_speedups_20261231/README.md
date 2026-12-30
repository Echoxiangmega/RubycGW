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
