# Avoid repeated checkpoint hashing within one PF report

The symmetry-stage and VAP collectors may encounter the same raw
ancestor or selected training state many times. A collector now
retains a verified **actual theta SHA256** only for that invocation.
Each use checks the resolved path's identity (device, inode, size,
mtime and ctime) and independently compares the current expected
hash. A changed identity is re-read and re-hashed. A file that changes
during the verification is rejected, and failed reads are not cached.
No persistent trust cache is kept across independent analyses; model,
projection, parent and coverage checks are unchanged.

The VAP collector also reuses its initial directory walk as the
measurement scan's starting snapshot, avoiding a second traversal of
the same root. If report writers are still active this is an interim
snapshot, not a complete scan. Prefer the deferred single analyzer
after all training jobs finish.

Tests used synthetic 288-site-sized theta arrays with 32 different
completed projected states sharing a single raw ancestor. The cached
and uncached collector outputs and warnings compared exactly equal;
NPZ hash reads reduced from 64 to 33. Tests also cover a changed
expected hash, in-place corruption preserving mtime/size,
atomic replacement and a file changed during the read. This is a
count of avoided verification reads, not a measured Lustre speedup
or any change to the VMC kernel.

```bash
pytest -q test_pf_report_digest_cache.py test_collect_fullpf_vap_scan.py \
    test_fullpf_symmetry_stages.py
```
