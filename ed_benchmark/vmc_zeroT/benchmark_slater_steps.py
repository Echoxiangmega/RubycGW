#!/usr/bin/env python3
"""Actual warm VMC iteration times (sampling, tangent, SR, line search)."""
import argparse,json
from types import SimpleNamespace
from time import perf_counter
import numpy as np
from run_slater_symmetry_vscan import parser,step,chain
from test_slater_periodic_chart import chart_setup
from fullpf_symmetry import projectors

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',type=int,default=8192);p.add_argument('--chains',type=int,default=32)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--micro',type=int,default=124)
    p.add_argument('--burn',type=int,default=6);p.add_argument('--geometries',nargs='+',default=['2x1'])
    p.add_argument('--modes',nargs='+',choices=('raw_full','raw_bloch','vap_full','vap_bloch'),
                   default=['raw_full','raw_bloch','vap_full','vap_bloch'])
    p.add_argument('--cg-maxiter',type=int,default=100);p.add_argument('--cg-tol',type=float,default=1e-5)
    p.add_argument('--precondition-rank',type=int,default=64)
    a=p.parse_args()
    for geom in a.geometries:
        l1,l2=map(int,geom.split('x'));nf=22*l1*l2
        t,c,tp,r,_=chart_setup(l1,l2,nf,'random_0005');t.pf_threads=a.threads
        q=c.lift(tp)
        o=parser().parse_args(['--chains',str(a.chains),'--threads',str(a.threads),
            '--sr-blas-threads',str(a.threads),'--micro',str(a.micro),'--burn',str(a.burn),'--raw-burn','0',
            '--cg-tol',str(a.cg_tol),'--cg-maxiter',str(a.cg_maxiter),'--sr-precondition-rank',str(a.precondition_rank)])
        for mode in a.modes:
            chart=c if mode.endswith('bloch') else None
            theta=tp if chart is not None else q
            sec=projectors(t.g,'off' if mode.startswith('raw') else r['target_momentum'],'none')
            if chart is not None:sec=chart.quotient(sec)
            # Warm compilation outside timing; exactly same starting state
            # for production measurement. The two charts intentionally have
            # different SR tangent spaces, not identical optimization steps.
            warm=chain(t,sec,o,123,0)
            step(t,theta.copy(),warm,4.,o,a.chains*2,o.lr,o.shift,1,chart)
            c1=chain(t,sec,o,2026,0);st=perf_counter()
            _,row=step(t,theta.copy(),c1,4.,o,a.samples,o.lr,o.shift,a.burn,chart)
            print(json.dumps(dict(Ns=t.g.Ns,Nf=t.nf,mode=mode,images=len(sec.coeff),parameters=len(theta),
                  chains=a.chains,threads=a.threads,micro=a.micro,burn=a.burn,
                 wall=perf_counter()-st,**row),default=lambda x:x.item()),flush=True)
