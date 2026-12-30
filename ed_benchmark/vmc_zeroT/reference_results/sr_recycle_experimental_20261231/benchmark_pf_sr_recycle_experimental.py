#!/usr/bin/env python3
"""Exact fixed-shift cold vs previous-direction recycled sample-CG.

The sample matrices are independently drawn from successive nearby mature
raw PF states. Only the solver's starting dual vector changes, never the
metric, tolerance, or damping. Prototype; no production optimizer change.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from remeasure_vmc_competitors import source,prepare,read
from slater_correlations import embedded
from fullpf_periodic_projection import periodic_trial,restrict,lift
from fullpf_symmetry import projectors
from fullpf_projected_sampler import ProjectedSampler
from fullpf_projected import evaluate,sr_system,ProjectedPool
from unrestricted_sr import sample_cg_direction
from sr_recycle_experimental import sample_cg_recycled

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=4096);p.add_argument('--chains',type=int,default=32)
    p.add_argument('--threads',type=int,default=1);p.add_argument('--micro',type=int,default=124)
    p.add_argument('--steps',type=int,default=3);p.add_argument('--seed',type=int,default=2026)
    a=p.parse_args()
    if a.samples%a.chains or a.steps<2:p.error('Complete frames and >=2 states required')
    report=read(a.source/'summary.json');cfg=read(a.source/'config.json')
    c=source(dict(run_dir=str(a.source),V=report['V'],E_per_site=report['E_per_site']))
    t,u,_,_=prepare(c,a.threads)
    pf,phi=embedded(t,u);pf.pf_threads=a.threads
    chart=periodic_trial(pf,dict(cfg,ansatz='pfaffian',trial_kind='fullpf_only'))
    z=restrict(pf,chart,phi);sec=projectors(pf.g,'off','none');previous=None;records=[]
    for k in range(a.steps):
        theta=lift(pf,chart,z)
        chain=ProjectedSampler(pf,sec,a.seed+k,a.chains,a.micro,False,.01,0.,0,1)
        x,ll,_=chain.draw(theta,a.samples,6,1);pool=ProjectedPool(sec,x,ll)
        E,D,J=evaluate(pf,theta,sec,pool.occ,pool.logs,4.,True,64,8192,restriction=chart)
        with threadpool_limits(limits=a.threads,user_api='blas'):
            design,grad,force=sr_system(chart,sec,pool.weights,E,D,J,8192);del D,J
            start=time.perf_counter()
            cold,info=sample_cg_direction(design,grad,force,.05,tol=1e-6,maxiter=100,rank=64)
            cold_dt=time.perf_counter()-start
            row=dict(step=k+1,Ns=pf.g.Ns,Nf=pf.nf,samples=a.samples,threads=a.threads,
                E_per_site=float((pool.weights@E).real/pf.g.Ns),cold=info,cold_seconds=cold_dt)
            if previous is not None:
                start=time.perf_counter();warm,win=sample_cg_recycled(design,grad,force,.05,tol=1e-6,maxiter=100,rank=64,warm_parameter=previous)
                row.update(warm=win,warm_seconds=time.perf_counter()-start,
                           relative_direction_error=float(np.linalg.norm(warm-cold)/np.linalg.norm(cold)))
            delta=-.01*cold;delta*=min(1.,.25/max(np.linalg.norm(delta),1e-300),.1/max(np.linalg.norm(design@delta),1e-300))
            previous=cold.copy();z=z+delta
            del design
        records.append(row);print(json.dumps(row,default=lambda v:v.item()),flush=True)
        a.output.write_text(json.dumps(records,indent=2,default=lambda v:v.item())+'\n')
if __name__=='__main__':main()
