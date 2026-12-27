#!/usr/bin/env python3
"""Stress test the Pfaffian sampler at two orbitals per site.

This exercises only fixed-total-N algebra, including inter-orbital pairing.
It does not implement a spinful Hamiltonian or a fixed-Sz Markov chain.
"""
import argparse
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=3)
    parser.add_argument('--chains',type=int,default=12)
    parser.add_argument('--samples',type=int,default=96)
    a = parser.parse_args()
    if min(a.chains,a.threads,a.samples)<=0:
        parser.error('Use positive threads, chains and samples')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key] = '1'
    import numpy as np
    from unrestricted_ansatz import FullSpaceTrial, primitive_geometry, logpf_batch
    from geometry import make_ring3_supercell
    from fullpf_kernels import (_chain, _map, _matrix, _row_data, _inverse, _products,
                                _minor, parameters, proposals)
    rng = np.random.default_rng(252)
    report = []
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    for geom,n in [(primitive_geometry(6,6),66),(make_ring3_supercell(4,4,t1=-.5,t2=.5),88)]:
        t = FullSpaceTrial(geom,n,kernel_backend='numba')
        theta = t.initialize('random_pair',.25)+rng.normal(size=t.nparam)*.012
        f,ids,b,nu,j,rows = parameters(t.prepare(theta))
        ns,nf = 2*geom.Ns,2*n
        mix = (rng.normal(size=f.shape)+1j*rng.normal(size=f.shape))*.1/np.sqrt(ns)
        ff = np.block([[f,mix],[-mix.T,f.conj()]])
        sites = np.vstack((ids,ids+geom.Ns))
        s = (ff,sites,np.vstack((b,b.conj())),nu,np.kron(np.eye(2),j),np.tile(rows,2))
        occ = np.array([np.sort(rng.choice(ns,nf,replace=False)) for _ in range(a.chains)])
        worst = 0.
        # Independent dense R F R.T and pivoted logpf_batch, including double moves.
        for x in occ[:4]:
            r = _row_data(s,x)
            matrix = _matrix(s,x,r)
            inv,safe = _inverse(matrix)
            if not safe:
                raise ValueError('Unstable stress-test root')
            gt,h = _products(s,x,r,inv,True)
            for count in (1,2):
                y = x.copy()
                y[rng.choice(nf,count,replace=False)] = rng.choice(np.setdiff1d(np.arange(ns),x),count,replace=False)
                actual = _minor(s,x,r,inv,gt,h,y,_row_data(s,y))
                dense = []
                for z in (x,y):
                    rr = np.zeros((nf,ns),complex)
                    rr[np.arange(nf)[:,None],sites[z]] = _row_data(s,z)
                    dense.append(rr@ff@rr.T)
                v,w = logpf_batch(np.array(dense))
                ref = np.exp(w-v)
                worst = max(worst,float(abs(actual-ref)/max(1.,abs(ref))))
                np.testing.assert_allclose(actual,ref,rtol=1.e-8,atol=1.e-9)
        frames = (a.samples+a.chains-1)//a.chains
        def batch(frames,burn):
            steps = nf*(burn+2*frames)
            slots,empty,gi,replace,logu = proposals(rng,a.chains,steps,ns,nf)
            def run(i):
                return _chain(s,occ[i],slots[i],empty[i],gi[i],replace,logu[i],nf,burn,2,frames,False)
            return _map(run,list(range(a.chains)),a.threads)
        batch(1,0)
        start = time.perf_counter()
        result = batch(frames,4)
        seconds = time.perf_counter()-start
        for x,*_ in result:
            assert np.all(np.diff(x,axis=1)>0)
        attempts = a.chains*nf*(4+2*frames)
        report.append(dict(physical_sites=geom.Ns,orbitals=ns,total_particles=nf,
                           tested='fixed-N two-orbital sampler only',chains=a.chains,threads=a.threads,
                           sampling_seconds=seconds,frames=frames,proposals=attempts,
                           proposals_per_second=attempts/seconds,acceptance=sum(r[2] for r in result)/attempts,
                           max_scaled_ratio_error=worst,
                           compact_F_only_GiB_8192=8192*ns*(ns-1)*8/2**30))
        print(json.dumps(report[-1]),flush=True)
        a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
