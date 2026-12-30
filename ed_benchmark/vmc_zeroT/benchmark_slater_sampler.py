#!/usr/bin/env python3
"""Compare stationary sampling efficiency, not accepted hops alone."""
import argparse,json
from time import perf_counter
import numpy as np
from test_slater_periodic_chart import chart_setup
from fullpf_symmetry import projectors
from slater_projected import SlaterSampler,evaluate
from fullpf_stats import energy_diagnostics
from fullpf_projected import ProjectedPool
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',type=int,default=4096);p.add_argument('--chains',type=int,default=16)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--micro',type=int,default=124)
    p.add_argument('--geometries',nargs='+',default=['2x1']);a=p.parse_args()
    for geom in a.geometries:
        l1,l2=map(int,geom.split('x'));t,c,tp,r,_=chart_setup(l1,l2,22*l1*l2,'random_0005')
        t.pf_threads=a.threads;q=c.lift(tp);q[2*t.norb]=-1.
        for mom in ('off',r['target_momentum']):
            sec=c.quotient(projectors(t.g,mom,'none'))
            for b,lf,gf in [(0.,False,False),(.4,False,False),(.4,True,True)]:
                chain=SlaterSampler(t,sec,42,a.chains,a.micro,balanced_probability=b,local_filter=lf,global_filter=gf)
                chain.draw(q,a.chains*2,1,1)
                st=perf_counter();x,logs,stats=chain.draw(q,a.samples,64,1);dt=perf_counter()-st
                pool=ProjectedPool(sec,x,logs);e=evaluate(t,q,sec,pool.occ,pool.logs,4.)[0][pool.index]
                d=energy_diagnostics(e,a.chains);ess=d.get('energy_ess_estimate')
                print(json.dumps(dict(Ns=t.g.Ns,Nf=t.nf,nimage=len(sec.coeff),momentum=mom,samples=a.samples,
                    balanced=b,local_filter=lf,global_filter=gf,sampling_seconds=dt,unique=len(pool.occ),
                    E_per_site=float(e.mean().real/t.g.Ns),chain_error_per_site=d['energy_chain_error']/t.g.Ns,
                    energy_ess=ess,ess_per_sampling_second=None if ess is None else ess/dt,**stats)),flush=True)
