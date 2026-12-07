#!/usr/bin/env python3
"""Exact, fixed-N projected E-orbital pair correlations on the 24-site Ruby torus.

The s/d operators and their normalization match the far-pair observable in
quarter_competing_vscan.py. A finite-size equal-time correlation is not an
order parameter extrapolated to infinite distance.

Example:
  OPENBLAS_NUM_THREADS=1 python research/ed_pair_quarter_2x2.py \
    --V 1.5 2.5 3.5 --out results/ed_pair_quarter_2x2
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ed_benchmark' / 'native_ed'))
from core import make_states  # noqa: E402
from geometry import RubyPBC  # noqa: E402
from observables import apply_ops  # noqa: E402
from scan_susceptibility import VScanSolver  # noqa: E402
from quarter_competing_vscan import pair_bonds_for_cell, form_factors  # noqa: E402


def projected_pair_vectors(g, states, lower, psi):
    """v[R,u] = P_(R,u)|psi>, P=sum_(ij) M_ij c_i c_j."""
    vectors = np.zeros((g.num_cells, 3, len(lower)), complex)
    for cell in range(g.num_cells):
        for u, bonds in enumerate(pair_bonds_for_cell(g, cell)):
            for i, j, weight in bonds:
                vectors[cell, u] += weight * apply_ops(
                    psi, states, lower, g.Ns, [('-', i), ('-', j)])
    return vectors


def pair_channels(g, states, psis):
    lower = make_states(g.Ns, int(states[0]).bit_count() - 2)
    # Match unrestricted_observables.measure_orders: use its minimum-image
    # search and NumPy argmax tie convention for each primitive-cell origin.
    centers = g.positions.reshape(-1, 6, 2)[:, :3].mean(axis=1)
    shifts = np.array([g.B @ np.array([i, j])
                       for i in range(-2, 3) for j in range(-2, 3)])
    partners = []
    distances = []
    for origin in range(g.num_cells):
        dist = np.linalg.norm(centers[None, :, :] - centers[origin]
                              + shifts[:, None, :], axis=2).min(axis=0)
        far = int(np.argmax(dist))
        partners.append(far)
        distances.append(float(dist[far]))
    # The selected 2x2 displacement is its own inverse. Every origin is used.
    channel_data = {key: [] for key in ('s', 'd+', 'd-')}
    channel_vectors = {key: [] for key in channel_data}
    gram = []
    for psi in psis.T:
        vectors = projected_pair_vectors(g, states, lower, psi)
        gram.append(np.einsum('rua,rva->uv', vectors.conj(),
                              vectors[partners]) / g.num_cells)
        for key in channel_data:
            weights = form_factors(key)
            projected = np.einsum('u,rua->ra', weights, vectors) / np.sqrt(3)
            channel_vectors[key].append(projected)
            local = np.mean(np.sum(abs(projected)**2, axis=1))
            distant = np.mean(np.einsum('ra,ra->r',
                                        projected.conj(), projected[partners]))
            channel_data[key].append((local, distant))
    data = {}
    for key, values in channel_data.items():
        averages = np.mean(values, axis=0)
        label = {'s': 's', 'd+': 'dplus', 'd-': 'dminus'}[key]
        data[f'{label}_local'] = float(averages[0].real)
        data[f'{label}_far_real'] = float(averages[1].real)
        data[f'{label}_far_imag'] = float(averages[1].imag)
        data[f'{label}_far_abs'] = float(abs(averages[1]))
        # Eigenvalue range over the exactly degenerate ground subspace.
        # The arithmetic average above is invariant under a change of basis.
        projected = channel_vectors[key]
        manifold = np.array([[np.mean(np.einsum('ra,ra->r',
                                   x.conj(), y[partners]))
                              for y in projected] for x in projected])
        hermitian = (manifold + manifold.conj().T) / 2
        if np.max(abs(manifold - hermitian)) > 1e-8:
            raise AssertionError('Non-Hermitian far-pair operator on 2x2 torus')
        data[f'{label}_far_ground_range'] = np.linalg.eigvalsh(hermitian).tolist()
    mean_gram = np.mean(gram, axis=0)
    data.update(pair_far_cells=[0, int(partners[0])],
                pair_far_partners=partners,
                pair_far_distance=float(np.mean(distances)),
                pair_far_gram_real=mean_gram.real.tolist(),
                pair_far_gram_imag=mean_gram.imag.tolist(),
                pair_far_eigenvalues=np.linalg.eigvalsh(
                    (mean_gram+mean_gram.conj().T)/2).tolist())
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--V', nargs='+', type=float, default=[1.5, 2.5, 3.5])
    parser.add_argument('--t', type=float, default=1.)
    parser.add_argument('--t1', type=float, default=-.5)
    parser.add_argument('--t2', type=float, default=.5)
    parser.add_argument('--nf', type=int, default=6)
    parser.add_argument('--low', type=int, default=3)
    parser.add_argument('--degeneracy-tol', type=float, default=1e-7)
    parser.add_argument('--out', type=Path, default=Path('results/ed_pair_quarter_2x2'))
    a = parser.parse_args(argv)
    g = RubyPBC('2x2', t=a.t, t1=a.t1, t2=a.t2)
    if a.nf < 2 or a.nf > g.Ns:
        parser.error('Pair correlations require 2 <= Nf <= Ns')
    a.out.mkdir(parents=True, exist_ok=True)
    # In the translation-only Gamma block the iterative solver can return
    # one vector from an exact conjugate pair while missing its partner.
    # Signed C6 point-group sectors expose both partners separately.
    solver = VScanSolver(g, a.nf, symmetry='point', low=a.low,
                         max_basis=200000)
    rows = []
    for V in a.V:
        _, energy, psis, sectors, incomplete, residual = solver.solve(
            V, a.degeneracy_tol)
        if incomplete:
            raise RuntimeError(f'V={V}: incomplete ground manifold; increase --low')
        pair = pair_channels(g, solver.states, psis)
        if abs(pair['dplus_far_real'] - pair['dminus_far_real']) > 1e-8:
            raise AssertionError('Conjugate d-wave channels differ in a TR-complete manifold')
        result = dict(V=V, E0=energy, Ns=g.Ns, Nf=a.nf,
                      t=a.t, t1=a.t1, t2=a.t2,
                      ground_degeneracy=psis.shape[1], residual=residual,
                      ground_sectors=[r for r in sectors if
                                      r['energies'] and r['energies'][0]-energy <= a.degeneracy_tol],
                      **pair)
        tag = str(V).replace('-', 'm').replace('.', 'p')
        (a.out / f'V_{tag}.json').write_text(json.dumps(result, indent=2))
        rows.append({k: v for k, v in result.items() if
                     not isinstance(v, list)})
        print(f'V={V:g} E0={energy:.10f} deg={psis.shape[1]} '
              f'Cfar(s,d+,d-)=({pair["s_far_real"]:.8g},'
              f'{pair["dplus_far_real"]:.8g},'
              f'{pair["dminus_far_real"]:.8g})', flush=True)
    with (a.out / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved: {a.out}', flush=True)


if __name__ == '__main__':
    main()
