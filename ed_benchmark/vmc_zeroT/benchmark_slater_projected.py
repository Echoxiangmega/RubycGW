#!/usr/bin/env python3
"""Warm-cache matched-state determinant vs Pf evaluation benchmark."""
import argparse,json
from time import perf_counter
import numpy as np
from run_unrestricted_vmc import geometry,make_trial
from fullpf_symmetry import projectors
from slater_projected import SlaterSampler,image_logs,evaluate
from slater_correlations import embedded
from fullpf_projected_sampler import image_logs as plogs,ProjectedSampler
from fullpf_projected import evaluate as peval
from unrestricted_ansatz import Metropolis

def timeit(fn,repeats=2):
    times=[];r=fn()
    for _ in range(repeats):
        st=perf_counter();r=fn();times.append(perf_counter()-st)
    return float(np.median(times)),r

def bench(l1,l2,samples,threads,micro):
    cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,filling='11/36',nf=None,
             ansatz='slater',backflow='bond',jastrow_shells=4,kernel_backend='numba')
    g,nf=geometry(cfg);t=make_trial(g,nf,cfg);t.pf_threads=threads;t.slater_shells=4
    rng=np.random.default_rng(12);theta=t.initialize('lc_opposite',.09,.05,2026)
    theta[2*t.norb:]+=rng.normal(size=t.nparam-2*t.norb)*.02
    p,phi=embedded(t,theta)
    output=[]
    for mom in ('off','gamma'):
        sec=projectors(g,mom,'none')
        # Identical initial state and same physical image roster. Compare
        # energy-only and orbital tangent work on the exact same roots.
        c=SlaterSampler(t,sec,135,4,micro)
        sample_time,(x,logs,_)=timeit(lambda:c.draw(theta,samples,1,1))
        pp=ProjectedSampler(p,sec,135,4,micro,global_probability=.01)
        pf_sampling,_=timeit(lambda:pp.draw(phi,samples,1,1))
        a,el=timeit(lambda:evaluate(t,theta,sec,x,logs,4.))
        b,pel=timeit(lambda:peval(p,phi,sec,x,plogs(p.prepare(phi),sec,x),4.))
        np.testing.assert_allclose(el[0],pel[0],rtol=2e-6,atol=2e-6)
        sl_grad,_=timeit(lambda:evaluate(t,theta,sec,x,logs,4.,True))
        pf_grad,_=timeit(lambda:peval(p,phi,sec,x,plogs(p.prepare(phi),sec,x),4.,True))
        result=dict(Ns=g.Ns,Nf=nf,samples=samples,threads=threads,micro=micro,sector=mom,images=len(sec.coeff),
                    slater_sampling=sample_time,pf_sampling=pf_sampling,slater_energy=a,pf_energy_and_logs=b,
                    slater_gradient=sl_grad,pf_gradient_and_logs=pf_grad,energy_max_abs_difference=float(np.max(abs(el[0]-pel[0]))))
        if mom=='off':
            t.global_probability=.01
            old=Metropolis(t,theta,135,4,micro)
            result['old_slater_sampling']=timeit(lambda:old.draw(theta,samples,1,1))[0]
            result['old_slater_energy']=timeit(lambda:t.local_energies(x,theta,4.))[0]
        output.append(result);print(json.dumps(result),flush=True)
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--samples',type=int,default=64)
    p.add_argument('--threads',type=int,default=1);p.add_argument('--micro',type=int,default=55)
    p.add_argument('--geometries',nargs='+',default=['1x1','2x1','2x2']);a=p.parse_args()
    for v in a.geometries:bench(*map(int,v.split('x')),a.samples,a.threads,a.micro)
