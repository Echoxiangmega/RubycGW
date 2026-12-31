"""Paired fixed-Sz spatial projection on a deterministic synthetic spinful state.

Run from ed_benchmark/vmc_zeroT. This is a timing and regression fixture.
No optimization or inference about the ground state is performed.
"""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path.cwd()))
from fullpf_gauge_symmetry import gauge_projectors
from fullpf_kernels import parameters
from fullpf_sectors import random_sector
from fullpf_spin_projection import projected_spin_draw_energy, projected_spin_energy
from unrestricted_ansatz import FullSpaceTrial, primitive_geometry


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def fixture(size):
    l, per_spin = {96:(4,20), 216:(6,33)}[size]
    rng = np.random.default_rng(7443)
    g = primitive_geometry(l,l,t=1.,t1=-.5,t2=.5)
    assert size==g.Ns
    trial = FullSpaceTrial(g,2*per_spin,backflow=True,kernel_backend="numba")
    f,sites,b,nu,j,rows = parameters(trial.prepare(rng.normal(0,.025,trial.nparam)))
    cross = .035*(rng.normal(size=f.shape)+1j*rng.normal(size=f.shape))
    pair = np.block([[f,cross],[-cross.T,f.conj()]])
    jastrow = np.kron(np.eye(2),j)
    s = (pair,np.vstack((sites,sites+size)),np.vstack((b,b.conj())),
         per_spin/size,jastrow,jastrow.sum(axis=1))
    sec = gauge_projectors(g,'gamma','sg_E1',2*per_spin)
    assert np.any(sec.gauge_mask)
    i,j = [np.array([getattr(e,k) for e in g.edges]) for k in ('i','j')]
    t = np.array([g.t[e.kind] for e in g.edges])
    hop = np.r_[i,i+size],np.r_[j,j+size],np.tile(t,2)
    den = np.arange(size),size+np.arange(size),np.full(size,3.)
    x = random_sector(rng,24,size,per_spin,per_spin)
    return s,x,per_spin,sec,hop,den


def replay(case, size, samples, threads, fixture):
    s,x,u,sec,hop,den = fixture
    rng = np.random.default_rng(9855)
    if case=='repeat':
        occ = x[np.arange(samples) % (samples//2)]
    elif case=='pool':
        occ = x[:samples]
    elif case=='chain':
        occ = x[:4]
    else:
        raise ValueError(case)
    extra = {}
    start,cpu = time.perf_counter(),time.process_time()
    if case=='chain':
        occ,end,stats,energy = projected_spin_draw_energy(
            s,occ,u,sec,rng,samples//len(occ),hop,den,burn=1,thin=1,micro=64,
            threads=threads,chunk=32)
        extra = dict(endpoint=digest(end),stats=stats)
    else:
        energy = projected_spin_energy(s,occ,u,sec,hop,den,threads=threads,chunk=32)
    wall,cost = time.perf_counter()-start,time.process_time()-cpu
    assert np.isfinite(energy).all()
    assert len(energy)==len(occ)==samples and np.all((occ<size).sum(1)==u)
    if case=='repeat':
        np.testing.assert_array_equal(energy[:samples//2],energy[samples//2:])
    return dict(case=case, ns=size, orbitals=2*size, nup=u, ndown=u,
                images=len(sec.coeff), samples=samples, threads=threads,
                distinct=len(np.unique(occ,axis=0)), input=digest(s[0]),
                snapshots=digest(occ), energy=digest(energy),
                wall=wall, cpu=cost, **extra)


if __name__=='__main__':
    fixtures = {}
    for line in sys.stdin:
        case,size,samples,threads = line.split()
        size = int(size)
        if size not in fixtures:
            fixtures[size] = fixture(size)
        print(json.dumps(replay(case,size,int(samples),int(threads),fixtures[size])),flush=True)
