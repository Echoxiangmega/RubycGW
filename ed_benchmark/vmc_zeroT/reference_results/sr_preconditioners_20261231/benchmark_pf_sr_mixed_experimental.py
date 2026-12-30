#!/usr/bin/env python3
"""Actual fixed-sample SR preconditioner-rank benchmark, no optimization.
Only the preconditioner rank varies; exact requested ridge residual checked."""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
import run_unrestricted_vmc as r
from fullpf_periodic_projection import periodic_trial,lift,quotient
from fullpf_symmetry import projectors
from fullpf_projected import evaluate,sr_system,ProjectedPool
from unrestricted_sr import sample_cg_direction,SampleSRConvergenceError
from sr_mixed_experimental import mixed_direction
from run_fullpf_vap import sampler

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--sites',type=int,choices=[72,144,288],default=288)
    p.add_argument('--samples',type=int,default=8192);p.add_argument('--chains',type=int,default=32)
    p.add_argument('--micro',type=int,default=124);p.add_argument('--threads',type=int,default=3)
    p.add_argument('--ranks',nargs='+',type=int,default=[64]);p.add_argument('--strategies',nargs='+',default=['exact','mixed']);p.add_argument('--seed',default='lc_opposite')
    p.add_argument('--momentum',default='off');p.add_argument('--point',default='none');p.add_argument('--tr',action='store_true')
    p.add_argument('--full',action='store_true');p.add_argument('--tol',type=float,default=1e-6);p.add_argument('--shift',type=float,default=.05)
    a=p.parse_args()
    if not 0<a.samples or a.samples%a.chains or min(a.ranks)<1:p.error('Invalid sample or rank settings')
    l1,l2={72:(1,1),144:(2,1),288:(2,2)}[a.sites]
    cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',
        ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',
        kernel_backend='numba',pf_threads=a.threads,random_kind='mixed')
    g,nf=r.geometry(cfg);full=r.make_trial(g,nf,cfg);chart=periodic_trial(full,cfg)
    rng=np.random.default_rng(41);tp=chart.initialize(a.seed,.09,.01,2026)
    tp[-2*chart.nb:]=rng.normal(0,.03,2*chart.nb);tp[2*chart.norb:2*chart.norb+chart.nj]=rng.normal(0,.04,chart.nj)
    theta=lift(full,chart,tp);chart=None if a.full else chart
    physical=projectors(g,a.momentum,a.point,a.tr);sec=physical if chart is None else quotient(chart,physical)
    opts=SimpleNamespace(seed=341,chains=a.chains,micro=a.micro,global_probability=.01,
        balanced_probability=0.,raw_burn=0,correction_span=1)
    c=sampler(full,sec,opts,2);x,logs,_=c.draw(theta,a.samples,6,1);pool=ProjectedPool(sec,x,logs)
    e,z,j=evaluate(full,theta,sec,pool.occ,pool.logs,4.,True,64,8192,restriction=chart)
    records=[];ref=None
    with threadpool_limits(limits=a.threads,user_api='blas'):
        design,grad,force=sr_system(full if chart is None else chart,sec,pool.weights,e,z,j,8192);del z,j
        for rank,method in [(k,m) for k in a.ranks for m in a.strategies]:
            start,cpu=time.perf_counter(),time.process_time()
            try:
                if method=='exact':direction,info=sample_cg_direction(design,grad,force,a.shift,tol=a.tol,maxiter=100,rank=rank)
                else:direction,info=mixed_direction(design,grad,force,a.shift,tol=a.tol,rank=rank)
            except SampleSRConvergenceError as err:
                result=dict(rank=rank,method=method,seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,failed=True,
                            relative_residual=err.residual,iterations=err.iterations)
                records.append(result);print(json.dumps(result),flush=True);a.output.write_text(json.dumps(records,indent=2)+'\n');continue
            dt=time.perf_counter()-start;ct=time.process_time()-cpu
            physical_residual=float(np.linalg.norm(design.T@(design@direction)+a.shift*direction-grad)/np.linalg.norm(grad))
            if ref is None and info['sr_shift_effective']==a.shift:ref=direction.copy()
            rel=None if ref is None else float(np.linalg.norm(direction-ref)/max(np.linalg.norm(ref),1e-300))
            result=dict(rank=rank,method=method,seconds=dt,cpu_seconds=ct,relative_to_first_fixed_shift=rel,
                        original_shift_residual=physical_residual,Ns=g.Ns,Nf=nf,samples=a.samples,chains=a.chains,threads=a.threads,
                        images=len(sec.coeff),unique=len(pool.occ),design=list(design.shape),E_per_site=float((pool.weights@e).real/g.Ns),**info)
            records.append(result);print(json.dumps(result,default=lambda v:v.item()),flush=True)
            a.output.write_text(json.dumps(records,indent=2,default=lambda v:v.item())+'\n')
if __name__=='__main__':main()
