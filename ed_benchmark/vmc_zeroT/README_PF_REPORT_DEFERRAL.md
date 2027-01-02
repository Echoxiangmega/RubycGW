# Defer duplicate PF array reports without changing a resume key

When every array worker writes the same scan root, automatic reporting may
serialize otherwise completed jobs behind the report locks. This affects
post-processing, not the PF/SR iteration kernel.

For a new result tree, the existing `AUTO_SCAN=0` option still works. For an
**existing** result tree that was created with `AUTO_SCAN=1`, do not change
that option: it belongs to the historical stage identity. Use the runtime-only
environment switch instead:

```bash
# From the repository root, keep all old training flags and output paths.
sbatch --export=ALL,FULLPF_DEFER_AUTO_SCAN=1 old_pf_job.sh
```

This switch defaults to off and affects only the two automatic report
collector calls. It does not change model parameters, symmetry sectors,
sample counts, optimizer settings or checkpoints. It does not alter a
job already submitted to Slurm. Make sure the launcher imports the
updated repository.

After all array workers are finished, run the usual independent analyzer:

```bash
OUT_ROOT='results/your_existing_scan_root' \
    sbatch ed_benchmark/vmc_zeroT/slurm_analyze_fullpf_symmetry_cpu.sh
```

Alternatively, submit it with `--dependency=afterok:<array_job_id>` if all
workers must succeed. `afterany:<array_job_id>` also runs when some array
workers fail; check failed/missing jobs and sector coverage before interpreting
such an incomplete analysis. If multiple arrays write the same root, wait for
all of them. The independent analyzer ignores FULLPF_DEFER_AUTO_SCAN.

Do not infer a fixed runtime speedup from this switch. It removes redundant
aggregate reports; individual training costs and all scientific results are
unchanged.
