#!/usr/bin/env python3
"""Plot gauge-invariant triangle bond phases from a finished 72-cell 2x1 VMC run.

Reads only site_density.csv, bond_observables.csv and triangle_observables.csv;
no wavefunction sampling or repository imports are required.

Usage:
  python plot_triangle_flux_2x1.py results/.../V_3p5/pfaffian/lc_opposite/sr
  python plot_triangle_flux_2x1.py results/.../V_3p5/slater/lc_opposite/sr --output triangle_flux.png
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize
import numpy as np


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def physical_torus_2x1():
    # 72-site 2x1 = old ring3 4x2; primitive-cell basis of this repo.
    sq3 = math.sqrt(3.0)
    basis = np.array([[-(1 + sq3) / 2, -(1 + sq3) / 2],
                      [-(3 + sq3) / 2,  (3 + sq3) / 2]])
    M = np.array([[4, 2], [-4, 4]])
    return basis @ M


def triangle_table(directory):
    sites = read_csv(directory / 'site_density.csv')
    bonds = read_csv(directory / 'bond_observables.csv')
    triangles = read_csv(directory / 'triangle_observables.csv')
    if len(sites) != 144 or len(triangles) != 48:
        raise ValueError(f'Expected 72-cell 2x1: 144 sites, 48 triangles; found {len(sites)}, {len(triangles)}')
    positions = np.empty((144, 2), float)
    ids = set()
    for row in sites:
        i = int(row['site'])
        if i < 0 or i >= 144 or i in ids:
            raise ValueError('Invalid or repeated site index')
        ids.add(i)
        positions[i] = [float(row['x']), float(row['y'])]
    edges = {}
    for row in bonds:
        i, j = int(row['i']), int(row['j'])
        rho = complex(float(row['rho_real']), float(row['rho_imag']))
        w = np.array([int(row['winding1']), int(row['winding2'])])
        for key, val in (((i, j), (rho, w)), ((j, i), (rho.conjugate(), -w))):
            if key in edges:
                raise ValueError(f'Multiple physical edges for {key}; endpoints alone are ambiguous')
            edges[key] = val
    periods = physical_torus_2x1()
    output = []
    for row in triangles:
        nodes = tuple(int(row[f'site{k}']) for k in range(3))
        if any(i not in ids for i in nodes):
            raise ValueError(f'Triangle references missing site: {nodes}')
        vertices = [positions[nodes[0]]]
        factors = []
        for i, j in zip(nodes, nodes[1:] + nodes[:1]):
            rho, winding = edges[(i, j)]
            factors.append(rho)
            vertices.append(vertices[-1] + positions[j] + periods @ winding - positions[i])
        if np.linalg.norm(vertices[-1] - vertices[0]) > 1e-6:
            raise ValueError(f'Triangle {nodes} winds around the torus or has inconsistent edge windings')
        product = np.prod(factors)
        output.append(dict(triangle=int(row['triangle']), nodes=nodes,
                           polygon=np.asarray(vertices[:3]), current=float(row['current']),
                           product_abs=float(abs(product)),
                           phase_rad=float(np.angle(product)) if product != 0 else float('nan')))
    return positions, output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path, help='Directory containing the three final-observable CSVs')
    parser.add_argument('--output', type=Path, help='PNG path (default: RUN_DIR/triangle_bond_flux.png)')
    parser.add_argument('--min-relative-product', type=float, default=1e-3,
                        help='Mask triangles with |rho01*rho12*rho20| below this fraction of the maximum')
    args = parser.parse_args(argv)
    if not 0 <= args.min_relative_product < 1:
        parser.error('--min-relative-product must be in [0,1)')
    directory = args.run_dir.expanduser().resolve()
    positions, rows = triangle_table(directory)
    threshold = args.min_relative_product * max(r['product_abs'] for r in rows)
    png = (args.output or (directory / 'triangle_bond_flux.png')).expanduser().resolve()
    png.parent.mkdir(parents=True, exist_ok=True)
    csv_path = png.with_name(png.stem + '.csv')
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['triangle','site0','site1','site2',
            'phase_rad','phase_over_pi','product_abs','current','phase_reliable'])
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(triangle=r['triangle'],site0=r['nodes'][0],site1=r['nodes'][1],
                site2=r['nodes'][2],phase_rad=r['phase_rad'],phase_over_pi=r['phase_rad']/np.pi,
                product_abs=r['product_abs'],current=r['current'],
                phase_reliable=np.isfinite(r['phase_rad']) and r['product_abs'] >= threshold))
    polygons = [r['polygon'] for r in rows]
    phase = np.array([r['phase_rad'] / np.pi for r in rows])
    current = np.array([r['current'] for r in rows])
    reliable = np.array([np.isfinite(r['phase_rad']) and r['product_abs'] >= threshold for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharex=True, sharey=True, constrained_layout=True)
    for ax in axes:
        ax.add_collection(LineCollection([np.r_[poly, poly[:1]] for poly in polygons],
                                     colors='0.80', linewidths=.6, zorder=1))
        ax.scatter(positions[:, 0], positions[:, 1], c='0.84', s=5, zorder=0)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
    norm = Normalize(-1, 1)
    p = PolyCollection([polygons[i] for i in np.flatnonzero(reliable)],
                       array=phase[reliable], cmap='twilight', norm=norm,
                       edgecolors='0.2', linewidths=.3, zorder=2)
    axes[0].add_collection(p)
    if np.any(~reliable):
        axes[0].add_collection(PolyCollection([polygons[i] for i in np.flatnonzero(~reliable)],
            facecolors='0.85', edgecolors='0.3', linewidths=.3, zorder=2))
    fig.colorbar(p, ax=axes[0], label=r'$\Phi_\triangle/\pi = \arg(\rho_{01}\rho_{12}\rho_{20})/\pi$')
    axes[0].set_title('Triangle bond phase (gray: small bond product)')
    scale = max(np.max(np.abs(current)), 1e-12)
    q = PolyCollection(polygons, array=current, cmap='RdBu_r', norm=Normalize(-scale, scale),
                       edgecolors='0.2', linewidths=.3, zorder=2)
    axes[1].add_collection(q)
    fig.colorbar(q, ax=axes[1], label='Triangle current')
    axes[1].set_title('Triangle current (same orientation)')
    fig.suptitle(f'{directory.name}: 72-site 2x1 torus, {len(rows)} triangles')
    fig.savefig(png, dpi=240)
    plt.close(fig)
    print(f'[saved] {png}')
    print(f'[saved] {csv_path} ({np.count_nonzero(reliable)}/{len(rows)} phases above threshold)')


if __name__ == '__main__':
    main()
