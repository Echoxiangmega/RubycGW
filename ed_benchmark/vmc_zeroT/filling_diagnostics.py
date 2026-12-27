"""Read-only shell diagnostics for the actual spinless finite PBC torus."""
from fractions import Fraction
import numpy as np
from geometry import BONDS


def primitive_bloch_matrix(g):
    """Bloch matrices on the rational momentum grid of an integer torus."""
    # permitted_momenta rounds to 10 decimals for deduplication. Recover
    # q = adj(M.T) @ n / det(M) before using it in any hopping phases.
    nc = g.num_cells
    q = np.rint(np.asarray(g.permitted_momenta())*nc)/nc
    winding = q @ g.M
    if len(q)!=nc or not np.allclose(winding,np.rint(winding),atol=1.e-10,rtol=0.):
        raise ValueError('Incompatible PBC momentum grid')

    h = np.zeros((len(q),6,6),complex)
    for a,b,dx,dy,kind in BONDS:
        value = g.t[kind]*np.exp(2j*np.pi*(q@np.array([dx,dy])))
        h[:,a,b] += value; h[:,b,a] += value.conj()
    return q,h


def noninteracting_filling_diagnostics(g,nf,tolerance=1e-8):
    _,h = primitive_bloch_matrix(g)
    energies = np.sort(np.linalg.eigh(h)[0].ravel())
    if not 0<nf<len(energies):
        raise ValueError('Filling diagnostics require 0<Nf<Ns')
    occupied,empty = float(energies[nf-1]),float(energies[nf])
    threshold = tolerance*max(1.,float(np.max(abs(energies))))
    is_open = empty-occupied<=threshold
    cutoff = .5*(occupied+empty)
    # Use the last occupied level as the anchor, as in seed construction.
    below = int(np.sum(energies<occupied-threshold))
    on_shell = int(np.sum(abs(energies-occupied)<=threshold))
    return dict(Ns=g.Ns,Nf=int(nf),filling_exact=str(Fraction(nf,g.Ns)),
        filling=float(nf/g.Ns),boundary_conditions='physical torus PBC; no twist averaging',
        torus_matrix=g.M.tolist(),t=g.t,occupied_edge_energy=occupied,
        unoccupied_edge_energy=empty,noninteracting_shell_gap=empty-occupied,
        open_shell=bool(is_open),shell_energy=cutoff if is_open else None,
        levels_below_shell=below if is_open else nf,
        shell_degeneracy=on_shell if is_open else 0,
        occupied_in_shell=nf-below if is_open else 0,energy_tolerance=threshold,
        note='Bare zero-interaction finite-size spectrum only; not an interacting chemical potential or proof of a thermodynamic van Hove filling.')
