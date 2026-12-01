"""Read-only shell diagnostics for the actual spinless finite PBC torus."""
from fractions import Fraction
import numpy as np
from geometry import BONDS


def noninteracting_filling_diagnostics(g,nf,tolerance=1e-8):
    q = np.asarray(g.permitted_momenta())
    h = np.zeros((len(q),6,6),complex)
    for a,b,dx,dy,kind in BONDS:
        value = g.t[kind]*np.exp(2j*np.pi*(q@np.array([dx,dy])))
        h[:,a,b] += value; h[:,b,a] += value.conj()
    energies = np.sort(np.linalg.eigvalsh(h).ravel())
    if not 0<nf<len(energies):
        raise ValueError('Filling diagnostics require 0<Nf<Ns')
    occupied,empty = float(energies[nf-1]),float(energies[nf])
    threshold = tolerance*max(1.,float(np.max(abs(energies))))
    is_open = empty-occupied<=threshold
    cutoff = .5*(occupied+empty)
    below = int(np.sum(energies<cutoff-threshold))
    on_shell = int(np.sum(abs(energies-cutoff)<=threshold))
    return dict(Ns=g.Ns,Nf=int(nf),filling_exact=str(Fraction(nf,g.Ns)),
        filling=float(nf/g.Ns),boundary_conditions='physical torus PBC; no twist averaging',
        torus_matrix=g.M.tolist(),t=g.t,occupied_edge_energy=occupied,
        unoccupied_edge_energy=empty,noninteracting_shell_gap=empty-occupied,
        open_shell=bool(is_open),shell_energy=cutoff if is_open else None,
        levels_below_shell=below if is_open else nf,
        shell_degeneracy=on_shell if is_open else 0,
        occupied_in_shell=nf-below if is_open else 0,energy_tolerance=threshold,
        note='Bare zero-interaction finite-size spectrum only; not an interacting chemical potential or proof of a thermodynamic van Hove filling.')
