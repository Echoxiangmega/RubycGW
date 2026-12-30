#!/usr/bin/env python3
"""Actual fixed-sample PF SR BLAS-thread benchmark, no optimization.
Only the BLAS thread limit varies; exact requested ridge residual checked."""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
import run_unrestricted_vmc as r
from fullpf_periodic_projection import periodic_trial,lift,quotient,release_perturbation
from fullpf_symmetry import projectors
from fullpf_projected import evaluate,sr_system,ProjectedPool
from unrestricted_ansatz import sr_direction
from run_fullpf_vap import sampler

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--sites',type=int,choices=[72,144,288],default=288)
    p.add_argument('--samples',type=int,default=8192);p.add_argument('--chains',type=int,default=32)
    p.add_argument('--micro',type=int,default=124);p.add_argument('--threads',type=int,default=3)
    p.add_argument('--blas-threads',nargs='+',type=int,default=[1,2,3,6,3,2,1,6]);p.add_argument('--rank',type=int,default=64);p.add_argument('--seed',default='lc_opposite')
    p.add_argument('--momentum',default='off');p.add_argument('--point',default='none');p.add_argument('--tr',action='store_true')
    p.add_argument('--full',action='store_true');p.add_argument('--release-jitter',type=float,default=0.);p.add_argument('--tol',type=float,default=1e-6);p.add_argument('--shift',type=float,default=.05)
    a=p.parse_args()
    if not 0<a.samples or a.samples%a.chains or min(a.blas_threads)<1 or a.rank<1:p.error('Invalid sample or rank settings')
    l1,l2={72:(1,1),144:(2,1),288:(2,2)}[a.sites]
    cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',
        ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',
        kernel_backend='numba',pf_threads=a.threads,random_kind='mixed')
    g,nf=r.geometry(cfg);full=r.make_trial(g,nf,cfg);chart=periodic_trial(full,cfg)
    rng=np.random.default_rng(41);tp=chart.initialize(a.seed,.09,.01,2026)
    tp[-2*chart.nb:]=rng.normal(0,.03,2*chart.nb);tp[2*chart.norb:2*chart.norb+chart.nj]=rng.normal(0,.04,chart.nj)
    theta=lift(full,chart,tp)
    if a.full and a.release_jitter:theta,_=release_perturbation(full,chart,theta,a.release_jitter,123)
    chart=None if a.full else chart
    physical=projectors(g,a.momentum,a.point,a.tr);sec=physical if chart is None else quotient(chart,physical)
    opts=SimpleNamespace(seed=341,chains=a.chains,micro=a.micro,global_probability=.01,
        balanced_probability=0.,raw_burn=0,correction_span=1)
    c=sampler(full,sec,opts,2);x,logs,_=c.draw(theta,a.samples,6,1);pool=ProjectedPool(sec,x,logs)
    e,z,j=evaluate(full,theta,sec,pool.occ,pool.logs,4.,True,64,8192,restriction=chart)
    records=[];ref=None
    from threadpoolctl import threadpool_info
    from hashlib import sha256
    import os,platform
    with threadpool_limits(limits=a.threads,user_api='blas'):
        design,grad,force=sr_system(full if chart is None else chart,sec,pool.weights,e,z,j,8192);del z,j
    for nthreads in a.blas_threads:
        with threadpool_limits(limits=nthreads,user_api='blas'):
            start,cpu=time.perf_counter(),time.process_time()
            direction,info=sr_direction(design,grad,a.shift,tol=a.tol,maxiter=100,solver='auto',dual_max_rows=2048,
                 sample_force=force,precondition_rank=a.rank)
            dt=time.perf_counter()-start;ct=time.process_time()-cpu
            physical_residual=float(np.linalg.norm(design.T@(design@direction)+a.shift*direction-grad)/np.linalg.norm(grad))
            if ref is None and info['sr_shift_effective']==a.shift:ref=direction.copy()
            rel=None if ref is None else float(np.linalg.norm(direction-ref)/max(np.linalg.norm(ref),1e-300))
            result=dict(rank=a.rank,blas_threads=nthreads,seconds=dt,cpu_seconds=ct,relative_to_first_fixed_shift=rel,
                        original_shift_residual=physical_residual,Ns=g.Ns,Nf=nf,samples=a.samples,chains=a.chains,threads=a.threads,
                        blas_libraries=threadpool_info(), affinity_cpus=len(os.sched_getaffinity(0)),
                        trajectory_sha256=sha256(x.tobytes()).hexdigest(),grad_sha256=sha256(grad.tobytes()).hexdigest(),
                        cpu_model=next((row.split(':',1)[1].strip() for row in Path('/proc/cpuinfo').read_text().splitlines() if row.startswith('model name')),'unknown'),
                        images=len(sec.coeff),unique=len(pool.occ),design=list(design.shape),E_per_site=float((pool.weights@e).real/g.Ns),**info)
            records.append(result);print(json.dumps(result,default=lambda v:v.item()),flush=True)
            a.output.write_text(json.dumps(records,indent=2,default=lambda v:v.item())+'\n')
if __name__=='__main__':main()
