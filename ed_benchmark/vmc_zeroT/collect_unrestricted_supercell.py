#!/usr/bin/env python3
"""Collect completed unrestricted seed-array runs, retaining every branch."""
import argparse
import json
from pathlib import Path
from run_unrestricted_vmc import write_csv
from unrestricted_observables import plot_scan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    a = p.parse_args()
    rows = []
    for path in sorted(a.root.glob('seed_*/V_*/pfaffian/*/bfgs/summary.json')):
        row = json.loads(path.read_text())
        row['run_dir'] = str(path.parent.resolve())
        rows.append({k:v for k,v in row.items() if k not in ('notes','source_sha256')})
    if not rows:
        p.error('No completed seed-array branches under this directory')
    write_csv(a.root/'branch_scan.csv',rows)
    plot_scan(a.root,rows)
    print(f'Collected {len(rows)} completed branches: {a.root}/branch_scan.csv')


if __name__ == '__main__':
    main()
