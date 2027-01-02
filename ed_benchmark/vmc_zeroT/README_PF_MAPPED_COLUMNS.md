# Exact selected-column gather on mapped Pfaffian derivatives

The compact derivative buffer of a full-space 288-site seed at 16384 unique
roots can exceed 10 GiB. If it is on disk (`SR_SCRATCH_DIR`), collecting the
few high-norm columns of the sample-CG preconditioner via repeated strided
column scans may reread the same memory-mapped pages hundreds of times.

For a **mapped** `PfDesign.z` of at least 256 MiB and at least eight ordinary
nonnegative integer column indices, the new implementation gathers the
same real/imaginary and Jastrow columns by contiguous sample rows. Numba is
optional; if not installed, the previous NumPy path remains. Small or
RAM-resident designs are unchanged. This is only the exact selected-column
gather; the preconditioner selection, shift, linear equation, convergence
guard, and Markov samples are unchanged. No approximation or discarded
parameters. The two new mapped-column checks (including an actual mmap
of 256 MiB) and twelve existing SR/real-TR checks all passed.

## Measured component, not a full VMC speedup

Actual full space: 288 sites, 88 particles, 16384 retained and unique
configurations; original compact derivative 10,835,853,312 bytes, mapped on
a local 9.7-GiB RAM machine. Original and row-oriented gathered columns
are exactly equal by `np.array_equal`.

- Rank 256 ABBA, strided 393.836 and 513.873 s, row-oriented 5.574 and
  4.148 s. Median 453.855 → 4.861 s for **column gathering alone**.
- Rank 64: early/cold 25.063 s strided versus 5.163 s row-oriented;
  on a subsequent warm access both were about 0.06 s. Page state has a
  large effect; these timings are not universal disk or whole-step speedups.
- RAM actual column gathering was already milliseconds. No RAM default change.

The production code only includes the exact gather change. An experimental
RAM single-precision approximate inverse of an original FP64 **mapped**
matrix (same 10.09 GiB design) completed in 807.43 s and passed the original
FP64 fixed-shift residual 7.09e-8 at shift .05. An exact sample-CG replay
on the same matrix, with the new gather to avoid artificially slowing it,
was stopped incomplete after approximately 971 s. This is an experimental
result, not a released solver or a matched completed timing comparison.
The original FP64 products were the dominant mapped cost. Prefer adequately
allocated RAM for full-space calculations whenever possible.

Evidence and scripts: `reference_results/pf_20270103_mapped_columns/`.
