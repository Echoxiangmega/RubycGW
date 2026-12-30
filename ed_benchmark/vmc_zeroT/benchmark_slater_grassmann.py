#!/usr/bin/env python3
"""Matched physical state SR chart benchmark: compare full and horizontal
tangent at positive-QR-normalized orbitals, no optimizer-trajectory claim."""
import argparse, gc, json, time
import numpy as np
from threadpoolctl import threadpool_limits
from fullpf_symmetry import projectors
from fullpf_projected import ProjectedPool,sr_system
from unrestricted_ansatz import sr_direction
from slater_projected import SlaterSampler,evaluate
from slater_grassmann import positive_qr,GrassmannTangent
from test_slater_periodic_chart import chart_setup

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--geom',default='2x1');p.add_argument('--samples',type=int,default=8192)
    p.add_argument('--micro',type=int,default=124);p.add_argument('--threads',type=int,default=3)
    p.add_argument('--modes',nargs='+',default=['raw_bloch','raw_full'])
    a=p.parse_args();l1,l2=map(int,a.geom.split('x'))
    t,c,tp,r,_=chart_setup(l1,l2,22*l1*l2,'random_0005');t.pf_threads=a.threads
    for mode in a.modes:
        chart=c if mode.endswith('bloch') else None
        raw=mode.startswith('raw');base=t if chart is None else c
        physical=projectors(t.g,'off' if raw else r['target_momentum'],'none',not raw,0.)
        if not raw and not physical.real:
            print('skip non-TR invariant momentum',flush=True);continue
        sec=physical if chart is None else chart.quotient(physical)
        theta,_=positive_qr(t,chart,c.lift(tp) if chart is None else tp);full=theta if chart is None else chart.lift(theta)
        sampler=SlaterSampler(t,sec,2026,32,a.micro)
        x,logs,_=sampler.draw(full,a.samples,6,1);pool=ProjectedPool(sec,x,logs)
        e,z,j=evaluate(t,full,sec,pool.occ,pool.logs,4.,True,8192,chart)
        results={}
        with threadpool_limits(limits=a.threads,user_api='blas'):
            for reduced in (False,True):
                gc.collect()
                start=time.perf_counter()
                tangent=GrassmannTangent(t,chart,theta,sec.real) if reduced else None
                zz=tangent.compress(z,8192) if reduced else z.copy()
                formed=time.perf_counter()
                d,g,f=sr_system(tangent if reduced else base,sec,pool.weights,e,zz,j.copy(),8192);del zz
                solved=time.perf_counter()
                v,info=sr_direction(d,g,.05,tol=1e-6,maxiter=100,solver='auto',dual_max_rows=2048,sample_force=f,precondition_rank=64)
                elapsed=time.perf_counter()
                results[reduced]=(tangent.lift(v) if reduced else v,info)
                print(json.dumps(dict(Ns=t.g.Ns,Nf=t.nf,mode=mode,reduced=reduced,samples=a.samples,unique=len(pool.occ),parameters=len(v),form_seconds=formed-start,design_seconds=solved-formed,sr_seconds=elapsed-solved,total_seconds=elapsed-start,**info),default=lambda v:v.item()),flush=True)
                del d,g,f
        u,old=results[False];v,new=results[True]
        print(json.dumps(dict(mode=mode,max_difference=float(np.max(abs(u-v))),relative_difference=float(np.linalg.norm(u-v)/max(np.linalg.norm(u),1e-300)),old_shift=old.get('sr_shift_effective'),new_shift=new.get('sr_shift_effective'))),flush=True)
if __name__=='__main__':main()
