"""Read full-Pfaffian SR timers from existing checkpoints and print CSV.

No wavefunction, image arrays or pickle data are loaded. Report only committed
training steps. Screening, validation, order measurements, I/O and queuing are
outside these timers. Results are wall seconds summed within each checkpoint.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics
import sys
from zipfile import BadZipFile

import numpy as np


PARTS = ('sampling', 'energy_gradient', 'sr', 'control')


def timings(path, last=0):
    """Group a checkpoint's most recent steps by sample count and projection settings."""
    with np.load(path, allow_pickle=False) as data:
        if 'history' not in data:
            return
        history = json.loads(str(data['history']))
    if not isinstance(history, list):
        raise ValueError('expected a list of steps')
    if not history or not any(isinstance(r, dict) and 'energy_gradient_seconds' in r
                              for r in history):
        return  # e.g. zero-step PAV or a different ansatz
    groups = defaultdict(list)
    for r in history[-last:]:
        if not isinstance(r, dict):
            raise ValueError('invalid training step')
        key = (int(r['samples']), r.get('probes'), r.get('correction_span'))
        timers = [float(r[p + '_seconds']) for p in PARTS] + [float(r['total_seconds'])]
        if (key[0] < 1 or any(x < 0 or not math.isfinite(x) for x in timers)
                or timers[-1] == 0):
            raise ValueError('invalid sample count or step time')
        groups[key].append(timers)
    for (samples, probes, span), rows in groups.items():
        columns = list(zip(*rows))
        sums = [math.fsum(col) for col in columns]
        yield dict(samples=samples, probes=probes, correction_span=span, steps=len(rows),
                   total_s=sums[-1], median_step_s=statistics.median(columns[-1]),
                   samples_per_s=samples*len(rows)/sums[-1],
                   largest=PARTS[np.argmax(sums[:-1])],
                   **{p + '_s': s for p, s in zip(PARTS, sums)},
                   **{p + '_pct': 100*s/sums[-1] for p, s in zip(PARTS, sums)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='one checkpoint.npz or a results directory')
    parser.add_argument('--last', type=int, default=0, help='last N steps per checkpoint, 0 for all')
    args = parser.parse_args(argv)
    if args.last < 0 or not args.root.exists():
        parser.error('provide an existing path and a nonnegative --last')
    root = args.root
    paths = [root] if root.is_file() else sorted(root.rglob('checkpoint.npz'))
    writer = None
    invalid = False
    for path in paths:
        try:
            for row in timings(path, args.last):
                label = path.name if root.is_file() else str(path.relative_to(root))
                record = dict(checkpoint=label, **row)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(record), lineterminator='\n')
                    writer.writeheader()
                writer.writerow({k:format(v, '.9g') if isinstance(v, float) else v
                                 for k, v in record.items()})
        except (BadZipFile, EOFError, OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
            print(f'{path}: {exc}', file=sys.stderr)
            invalid = True
    if writer is None:
        parser.error('no timed full-Pfaffian SR steps found')
    return int(invalid)


if __name__ == '__main__':
    sys.exit(main())
