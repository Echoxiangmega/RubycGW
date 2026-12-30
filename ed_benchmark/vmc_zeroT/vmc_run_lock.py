"""Small POSIX checkpoint-writer lock for Slurm jobs sharing an output."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import fcntl

@contextmanager
def writer_lock(root,branch):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    tag=hashlib.sha256(str(branch).encode()).hexdigest()[:16]
    with (root/f'.writer_{tag}.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Output branch {branch!r} is already running. Stop the other job before resuming.') from exc
        yield
