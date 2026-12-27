"""Independent projected local energies by explicit signed Fock-space hops.

Run from vmc_zeroT with PYTHONPATH=. and one BLAS thread. This is a
correctness test on a few states, not an energy estimate.
"""
from pathlib import Path
import numpy as np

from fullpf_projected_sampler import ProjectedSampler
from fullpf_symmetry import projectors
from run_fullpf_vap import read_start, validation_values


def direct(t,theta,sec,x,v):
    # Sort each physical ket explicitly. Count all occupied sites strictly
    # between its hopping endpoints for the fermionic sign.
    counts = np.bincount(x//3,minlength=t.g.Ns//3)
    diagonal = v*np.sum(counts*(counts-1))*.5
    states = [x]
    weights = [diagonal]
    for edge in t.g.edges:
        i,j = edge.i,edge.j
        if (i in x)==(j in x):
            continue
        src,dst = (i,j) if i in x else (j,i)
        crossed = np.count_nonzero((x>min(i,j)) & (x<max(i,j)))
        weights.append((-1)**crossed*t.g.t[edge.kind])
        states.append(np.sort(np.append(x[x!=src],dst)))
    # Full signed log Pfaffians for every ket in every image. No low-rank
    # update, cached projected log, shared product or local-energy kernel.
    prep = t.prepare(theta)
    logs = np.empty((len(states),len(sec.coeff)),complex)
    for k,y in enumerate(states):
        logs[k] = prep.logpsi(sec.inverse[:,y])
    psi = np.exp(logs-logs[0].real.max())@sec.coeff
    return weights@psi/psi[0],len(states)-1


def main():
    for source in ('hole_refined','electron_gamma'):
        t,theta,cfg,_ = read_start(Path(__file__).resolve().parent/source,1)
        sec = projectors(t.g,'gamma')
        chain = ProjectedSampler(t,sec,7399,2,balanced_probability=.4)
        x,logs,_ = chain.draw(theta,2,8,2)
        el,_ = validation_values(t,theta,sec,cfg['V'],x,logs,16,0,0)
        for i,y in enumerate(x):
            ref,hops = direct(t,theta,sec,y,cfg['V'])
            print(source,i,hops,len(sec.coeff),el[i],ref,abs(ref-el[i]),flush=True)
            np.testing.assert_allclose(el[i],ref,rtol=1.e-10,atol=1.e-10)


if __name__=='__main__':
    main()
