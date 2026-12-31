"""Compare exact PF steps in two checkouts. Sequential workers, alternating order."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

WORKER = Path(__file__).resolve().with_name("sector_run.py")
CASES = ["144/periodic/256/4", "144/release/128/4", "216/raw/512/4",
         "288/periodic/96/4", "144/imag/128/2", "216/release/64/2"]
CHECK = ("ns", "nf", "phase", "q", "point", "tr", "images", "parameters", "samples",
         "endpoint", "start", "update", "E_per_site", "reweighted_E_per_site", "accepted",
         "backtracks", "ess_fraction", "gradient_norm", "inner_acceptance", "acceptance",
         "unique", "raw_hops", "full_sum", "probes")


def measure(roots, cases, out):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", MALLOC_ARENA_MAX="2",
               MALLOC_TRIM_THRESHOLD_="524288", PYTHONDONTWRITEBYTECODE="1")
    workers = {}

    def call(version, size, phase, samples, warm=False):
        worker = workers[version]
        worker.stdin.write(f"{size} {phase} {samples} 1\n")
        worker.stdin.flush()
        row = json.loads(worker.stdout.readline())
        if worker.stdout.readline().strip() != "done":
            raise RuntimeError(f"Unexpected worker output for {version}")
        if not warm:
            print(json.dumps(dict(version=version, **row)), file=out, flush=True)
        print("warm" if warm else "run", version, size, phase, samples,
              round(row["total_seconds"], 3), row["endpoint"][:10], flush=True)

    try:
        for version, root in roots.items():
            workers[version] = subprocess.Popen(
                [sys.executable, "-u", str(WORKER)], cwd=root.resolve()/"ed_benchmark/vmc_zeroT",
                env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        for version in workers:
            if any("/raw/" in case for case in cases):
                call(version, 216, "raw", 32, True)
            if any("/raw/" not in case for case in cases):
                call(version, 144, "periodic", 32, True)
        for case in cases:
            size, phase, samples, repeats = case.split("/")
            for i in range(int(repeats)):
                for version in (list(workers)[::-1] if i%2 else list(workers)):
                    call(version, size, phase, samples)
    finally:
        for worker in workers.values():
            worker.stdin.close()
            worker.wait()


def summarize(path):
    rows = defaultdict(list)
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            rows[r["ns"],r["phase"],r["samples"]].append(r)
    for key, records in rows.items():
        versions = list(dict.fromkeys(r["version"] for r in records))
        if len(versions) != 2 or len(records)%2:
            raise ValueError(f"Incomplete pair for {key}")
        for a,b in zip(records[::2], records[1::2]):
            if a["version"] == b["version"]:
                raise ValueError(f"Repeated version in {key}")
            different = [k for k in CHECK if a[k] != b[k]]
            if different:
                raise ValueError(f"Mismatch in {key} for {different}")
        print(*key, "images", records[0]["images"], "pairs", len(records)//2)
        for stage in ("sampling","energy_gradient","sr","control","total","cpu"):
            a,b = (median(r[stage+"_seconds"] for r in records if r["version"] == v)
                   for v in versions)
            print(f"  {stage:16s} {a:9.4f} -> {b:9.4f} s    {a/b:.3f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--new", type=Path)
    parser.add_argument("--cases", nargs="+", default=CASES)
    args = parser.parse_args()
    if args.base or args.new:
        if not (args.base and args.new):
            parser.error("Supply both --base and --new, or neither for a saved log")
        with args.output.open("x") as stream:
            measure({"base":args.base,"v3":args.new}, args.cases, stream)
    summarize(args.output)
