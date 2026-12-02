#!/usr/bin/env python3
"""Replot saved unrestricted/periodic72 observables without sampling or training."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run_unrestricted_vmc import geometry
from unrestricted_observables import plot_maps


def replot(run, output=None):
    run = Path(run)
    a = json.loads((run/'config.json').read_text())
    g, _ = geometry(a)
    with np.load(run/'correlations.npz', allow_pickle=False) as z:
        density = z['density'].copy()
        rho = z['rho_edge'].copy()
        jm = z['triangle_current_mean'].copy()
        pm = z['pseudospin_mean'].copy()
        np.testing.assert_allclose(z['positions'],g.positions,atol=1e-12)
    if density.shape != (g.Ns,) or rho.shape != (len(g.edges),):
        raise ValueError('Saved observables do not match the configured geometry')
    pairs = []
    # A rerun with pair_samples=0 can leave an old CSV behind. Respect the
    # measurement metadata instead of silently displaying that stale file.
    meta_path = run/'observables.json'
    measured = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if (run/'pair_correlations.csv').exists() and measured.get('pair_samples',a.get('pair_samples',0)):
        with (run/'pair_correlations.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                pairs.append(dict(row,origin=int(row['origin']),real=float(row['real']),
                                  real_error=float(row['real_error'])))
    output = run if output is None else Path(output)
    output.mkdir(parents=True,exist_ok=True)
    plot_maps(output,g,density,rho,jm,pm,pairs)
    return output/'spatial_observables.png'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path,help='Worker directory containing config.json and correlations.npz')
    p.add_argument('--output',type=Path,help='Plot directory; default: the same worker directory')
    a = p.parse_args()
    print(replot(a.run,a.output))


if __name__ == '__main__':
    main()
