# Parallel rendering of symmetry-path figures

The stage collector still verifies manifests, source parameter hashes,
physical model, projections, step budgets and the actual checkpoint
ancestry in its parent process; energy ranking and CSV output are
unchanged. Only independent PNG rendering is delegated to subprocesses
with already-verified selected rows. The collector waits for all plots
before reporting success, and retains the original directory lock.

Default is one process. For a finished long scan, request 3 CPUs from
Slurm for the analysis job:

```bash
OUT_ROOT=results/your_scan PLOT_WORKERS=3 \
    sbatch --cpus-per-task=3 ed_benchmark/vmc_zeroT/slurm_analyze_fullpf_symmetry_cpu.sh
```

If PLOT_WORKERS is absent, the updated analysis launcher uses
SLURM_CPUS_PER_TASK (defaults to one). Do not allocate 3 render workers
on a 1-CPU job. To run only the stage collector:

```bash
python -u ed_benchmark/vmc_zeroT/collect_fullpf_symmetry_stages.py \
    results/your_scan --plot-workers 3
```

This does not resample or optimize any state. Other collectors, disk
reads, energy-vs-order plots and runtime/convergence reports are not
accelerated by this flag. For the complete analysis workflow prefer
running it once after the array writers finish.

## Reproducible verification

Synthetic 13 V values, eight separate verified seed histories per V,
26 figures and 14 CSV/text files, exact same selections and byte
SHA-256 digests of every PNG and CSV/text between 1 and 3 workers.
Warm AB/BA median wall 9.224 s versus 4.110 s (2.24x), including the
collector itself. AMD EPYC 7763, NumPy 2.3.5, Python 3.12.16; these
are synthetic manifests, not a measured Lustre or full-job speedup.

```bash
python -u ed_benchmark/vmc_zeroT/benchmark_pf_plot_workers.py . \
    results/plot_worker_fixture results/plot_worker_bench.json
```

Raw timings: reference_results/pf_plot_workers_20270103/synthetic13v.json.
