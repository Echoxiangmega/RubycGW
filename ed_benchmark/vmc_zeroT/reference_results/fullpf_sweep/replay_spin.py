"""Cross-check fixed-Sz projected sampling on two synthetic complex states.

This tests spatial projection of both spins with spin-preserving Ruby
hopping and onsite U=8. It does not train parameters or project total spin.
Use one BLAS thread and point PYTHONPATH to the vmc_zeroT checkout.
"""
import argparse
from pathlib import Path
import json
from time import thread_time

import numpy as np

from unrestricted_ansatz import FullSpaceTrial, primitive_geometry
from geometry import make_ring3_supercell
from fullpf_kernels import parameters
from fullpf_sectors import random_sector
from fullpf_spin_projection import projected_spin_draw_energy
from fullpf_symmetry import projectors


def run(g,n,seed,frames):
    t = FullSpaceTrial(g,n,backflow=True,kernel_backend='numba')
    rng = np.random.default_rng(252+g.Ns)
    theta = t.initialize('random_pair',.25)+rng.normal(size=t.nparam)*.012
    f,sites,b,nu,j,rows = parameters(t.prepare(theta))
    mix = .1*(rng.normal(size=f.shape)+1j*rng.normal(size=f.shape))/np.sqrt(g.Ns)
    s = (np.block([[f,mix],[-mix.T,f.conj()]]),np.vstack((sites,sites+g.Ns)),
         np.vstack((b,b.conj())),nu,np.kron(np.eye(2),j),np.tile(rows,2))
    start = random_sector(rng,4,g.Ns,n,n)
    sector = projectors(g,'gamma')
    hops = (np.r_[t.edge_i,t.edge_i+g.Ns],np.r_[t.edge_j,t.edge_j+g.Ns],np.tile(t.edge_t,2))
    u = np.arange(g.Ns)
    onsite = u,u+g.Ns,np.full(g.Ns,8.)

    def sample(key,count):
        return projected_spin_draw_energy(
            s,start,n,sector,np.random.default_rng(key),count,hops,onsite,threads=1,
            burn=4,thin=2,correction_span=2,global_filter=True,local_filter=True,chunk=4)

    sample(24,1)
    begin = thread_time()
    x,last,stats,local = sample(seed,frames)
    cpu = thread_time()-begin
    assert np.all((x<g.Ns).sum(axis=1)==n) and np.isfinite(local).all()
    report = dict(Ns=g.Ns,N_up=n,N_down=n,orbitals=2*g.Ns,images=len(sector.coeff),
                  chains=len(start),samples=len(x),seed=seed,cpu_s=cpu,**stats)
    return dict(x=x,last=last,local=local),report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--compare',type=Path)
    parser.add_argument('--seed',type=int,default=435533)
    parser.add_argument('--frames',type=int,default=4)
    args = parser.parse_args()
    out = args.output
    if args.frames<1 or out.suffix!='.npz' or out.exists() or out.with_suffix('.json').exists():
        parser.error('Choose positive frames and a fresh NPZ output')
    arrays,reports = {},[]
    for g,n in [(primitive_geometry(6,6),66),(make_ring3_supercell(4,4,t1=-.5,t2=.5),88)]:
        data,report = run(g,n,args.seed,args.frames)
        entries = {f'{key}_{g.Ns}':v for key,v in data.items()}
        if args.compare:
            with np.load(args.compare,allow_pickle=False) as ref:
                for key,a in entries.items():
                    if key.startswith('local'):
                        np.testing.assert_allclose(a,ref[key],atol=1.e-9,rtol=1.e-10)
                        report['max_abs_energy_error'] = float(np.max(abs(a-ref[key])))
                    else:
                        np.testing.assert_array_equal(a,ref[key])
        arrays.update(entries)
        reports.append(report)
        print(g.Ns,report['cpu_s'],report.get('max_abs_energy_error'),flush=True)
    np.savez(out,**arrays)
    out.with_suffix('.json').write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
