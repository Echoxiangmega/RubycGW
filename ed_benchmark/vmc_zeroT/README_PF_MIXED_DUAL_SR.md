# Optional mixed compact sample-space factor for PF SR

When a compact PF design has fewer real sample rows than parameters and
the automatic solver would use large sample-space CG, the optional
mixed-direct solver uses a single-precision Cholesky factor of the
compact sample metric to propose corrections. For each correction it
accumulates the parameter direction with the original double-precision
design; it recomputes the original sample defect and checks the full
original **parameter-space** normal-equation residual. The requested
absolute shift is unchanged. The final accepted direction is not an
approximate float32 SR solution. No parameter, image or sample is
discarded.

The method falls back to the original checked solver at the requested
shift on a memory, nonfinite factor or convergence failure. The original
automatic selection and all old stage identities are unchanged when
this option is off. Both compact holomorphic PfDesign and real
time-reversal design are supported; large real-TR production speed
has not yet been established.

For a **new** 288-site run with 8192 raw samples:
```bash
export RAW_SR_MIXED_DUAL=1
# Keep the existing raw sample count, chains and sweep settings.
sbatch ed_benchmark/vmc_zeroT/slurm_periodic72_hybrid_cpu.sh
```
Use the updated launcher; a previously copied launcher may not pass
this new flag. The command-line equivalent is `--raw-sr-mixed-dual`.
The global projected-stage flag is `--sr-mixed-dual` (or
`SR_MIXED_DUAL=1`); use it only after verifying projected-stage
timing/availability. For sample pools smaller than the original
dual threshold, the existing solver remains preferred. If the
parameter space is smaller than the sample space, the existing
parameter-row solver is preferred instead.

The extra factor/copy can use more memory than iterative CG. The
conservative preflight is compared with MAX_MIB; do not lower or
ignore the memory budget just to force this method. If changing a
training option, use a fresh output root rather than altering the
identity of an already completed raw stage.

## Actual matched raw step

AMD EPYC 7763, 3 PF and BLAS threads, Python 3.12.16, NumPy 2.3.5,
SciPy 1.17.0, Numba 0.68.1; periodic72, Ns=288, Nf=88, V/t=4,
t1=-0.5,t2=+0.5, 8192 samples, 32 chains, micro=120, burn=6, thin=1,
LC opposite seed. Two warm AB/BA matched pairs:

| Solver | full step median (s) | SR median (s) | original residual |
| --- | ---: | ---: | ---: |
| checked sample CG, rank64 | 66.80 | 38.88 | 8.26e-7 |
| compact mixed factor, double correction | 52.63 | 25.75 | 2.02e-9 |

This is 1.27x whole raw step and 1.51x SR for this actual replay, not
a whole V scan. Both modes use shift 0.05, identical sampled energy,
occupation endpoints and RNG stream; accepted parameter updates
differ by 1.28e-8 in L2 norm. Peak cumulative RSS was approximately
3.14 GiB in the mixed test process (including both modes), compared
with about 1.98 GiB through the first baseline-only step.
The independent fixed-pool prototype isolated the solve at about
35.5 s vs 17.8 s, but the full-step timing above is the relevant
end-to-end measurement.

```bash
python -u ed_benchmark/vmc_zeroT/benchmark_pf_mixed_dual.py \
    --output results/benchmark_288_dual.json --sites 288 --samples 8192 --passes 2
```

The raw results are in
`reference_results/pf_mixed_dual_20270102/288_lc_8192.json`.
Inspect `sr_mixed_dual_used`, `sr_mixed_dual_refinements`,
`sr_mixed_dual_fallback`, and `sr_fixed_shift_relative_residual` in
the trace rather than assuming this route was used at every step.

## Projected real-TR follow-up (SR component only)

On the saved `reference_results/fullpf_sector_speed/raw144` LC seed
(144 sites, Nf=44, V/t=4), with a 0.005 release perturbation,
q=(0,1/2), actual gauge-compensated sg_B1 little-group irrep and
TR, 96 images, 8192 samples, 32 chains, micro=120, balanced=0.4,
the same actual pool contained 4584 unique configurations. The
matched **real-TR** SR solve was 4.37 s median exact sample CG
versus 2.68 s mixed-direct (1.63x); both used shift 0.05, with
original parameter residuals 7.28e-7 and 4.18e-7 respectively.
The difference in direction L2 norm was 7.16e-6.

The measured sampler and exact energy/gradient themselves took
16.53+52.55 s, so this is not a 1.63x full projected iteration.
It demonstrates the real-TR factor route in addition to the raw
complex-layout test. A smaller 4096-sample pool from a different
initial state had only 1171 unique configurations and retained the
original small exact Woodbury solver, as intended.

```bash
python -u ed_benchmark/vmc_zeroT/benchmark_pf_projected_mixed_dual.py \
    --output results/benchmark_projected_ref_dual.json --samples 8192
```
The raw fixed-pool comparison is in
`reference_results/pf_mixed_dual_20270102/144_projected_ref_8192.json`.
