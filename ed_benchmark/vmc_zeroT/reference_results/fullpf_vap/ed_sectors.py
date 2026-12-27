"""Resolve the ED ground space on the 18-site torus by total momentum and C3v."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse.linalg import eigsh

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from validate_fullpf_vap_ed import (make_ring3_supercell, ExactProblem, projectors,
                                   fock_projector, write_csv)


def main():
    g = make_ring3_supercell(1,1,1.,-.5,.5)
    results = []
    for nf in (4,6):
        problem = ExactProblem(g,nf,4.)
        start = np.random.default_rng(4438).normal(size=len(problem.occ))
        e, u = eigsh(problem.H.operator,k=10,which='SA',tol=1.e-11,v0=start)
        ground = u[:,e<e.min()+1.e-8]
        if ground.shape[1] == len(e):
            raise RuntimeError('Increase the number of ED eigenvectors')
        total = 0.
        for momentum in ('gamma','K','Kp'):
            weights = []
            for name in ('none','A1','A2','E'):
                sector = projectors(g,momentum,name)
                apply = fock_projector(g,problem,sector)
                weight = np.linalg.norm(apply(ground))**2/ground.shape[1]
                weights.append(weight)
                results.append(dict(Nf=nf,Ns=g.Ns,degeneracy=ground.shape[1],
                                    energy_per_site=e.min()/g.Ns,momentum=momentum,
                                    point=name,weight=weight))
            if abs(weights[0]-sum(weights[1:])) > 1.e-10:
                raise RuntimeError('Point group decomposition failed')
            total += weights[0]
        if abs(total-1.) > 1.e-10:
            raise RuntimeError('Momentum sum failed')
    write_csv(HERE/'ed_sectors.csv',results)


if __name__ == '__main__':
    main()
