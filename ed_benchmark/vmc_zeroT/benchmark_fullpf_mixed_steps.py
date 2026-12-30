#!/usr/bin/env python3
"""Production step paired replay comparing optional early mixed SR vs exact.
Sampling state, RNG, projector, shift, training budget, all options except
mixed iteration count are identical. No claim of identical optimization
trajectory after the first accepted update.
"""
import argparse,json,hashlib
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter,process_time
import numpy as np
import run_unrestricted_vmc as r
from fullpf_periodic_projection import periodic_trial,lift,quotient
from fullpf_symmetry import projectors
from run_fullpf_vap import step,sampler

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--sites',type=int,choices=(72,144,288),default=288)
    p.add_argument('--phase',choices=('raw','projected','release'),default='raw')
    p.add_argument('--samples',type=int,default=8192);p.add_argument('--chains',type=int,default=32)
    p.add_argument('--micro',type=int,default=124);p.add_argument('--threads',type=int,default=3)
    p.add_argument('--repeats',type=int,default=1);p.add_argument('--mixed-iterations',type=int,default=300)
    p.add_argument('--seed',default='lc_opposite');p.add_argument('--momentum',default='gamma')
    p.add_argument('--point',default='none');p.add_argument('--no-tr',action='store_true')
    p.add_argument('--release-jitter',type=float,default=0.)
    a=p.parse_args()
    if a.samples%a.chains or a.samples<a.chains or not 0<=a.mixed_iterations<=300:p.error('Invalid settings')
    if a.output.exists():raise FileExistsError(a.output)
    l1,l2={72:(1,1),144:(2,1),288:(2,2)}[a.sites]
    cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',
        ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',
        pf_engine='fused',kernel_backend='numba',pf_threads=a.threads,random_kind='mixed')
    g,nf=r.geometry(cfg);full=r.make_trial(g,nf,cfg);chart=periodic_trial(full,cfg)
    rng=np.random.default_rng(41);tp=chart.initialize(a.seed,.09,.01,2026)
    tp[-2*chart.nb:]=rng.normal(0,.03,2*chart.nb)
    tp[2*chart.norb:2*chart.norb+chart.nj]=rng.normal(0,.04,chart.nj)
    theta=lift(full,chart,tp)
    if a.phase=='release':
        theta+=np.random.default_rng(123).normal(0,a.release_jitter,len(theta))
        chart=None
    else:theta=tp
    sec=projectors(g,'off','none') if a.phase=='raw' else projectors(g,a.momentum,a.point,not a.no_tr)
    if chart is not None:sec=quotient(chart,sec)
    opts=SimpleNamespace(seed=341,chains=a.chains,micro=a.micro,samples=a.samples,batch=64,
        max_mib=8192,probes=0,full_from=0,thin=1,burn=6,global_probability=.01,
        balanced_probability=0.,raw_burn=0,correction_span=1,sr_blas_threads=a.threads,
        sr_scratch_dir=None,shift=.05,lr=.01,max_norm=.25,radius=.1,max_backtracks=5,
        min_ess=.6,control='energy',cg_tol=1.e-6,cg_maxiter=100,dual_rows=2048,sr_precondition_rank=64)
    # Exclude first-call compilation in both methods.
    warm=SimpleNamespace(**dict(vars(opts),samples=a.chains*2,sr_mixed_iterations=0))
    step(full,theta.copy(),sampler(full,sec,warm,2),4.,warm,0,1,restriction=chart)
    result=[]
    for rep in range(a.repeats):
        outputs={}
        for mixed in ((0,a.mixed_iterations) if rep%2==0 else (a.mixed_iterations,0)):
            o=SimpleNamespace(**dict(vars(opts),sr_mixed_iterations=mixed))
            c=sampler(full,sec,o,2);start,cpu=perf_counter(),process_time()
            u,row=step(full,theta.copy(),c,4.,o,6,1,restriction=chart)
            row.update(Ns=g.Ns,Nf=nf,phase=a.phase,images=len(sec.coeff),repeat=rep,mixed_requested=mixed,
                wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                endpoint_sha256=hashlib.sha256(c.occ.tobytes()).hexdigest(),theta_change_norm=float(np.linalg.norm(u-theta)))
            outputs[mixed]=(u,row);result.append(row);print(json.dumps(row,default=lambda v:v.item()),flush=True)
        u,x=outputs[0];v,y=outputs[a.mixed_iterations]
        assert x['endpoint_sha256']==y['endpoint_sha256']
        assert x['E_per_site']==y['E_per_site']
        summary=dict(repeat=rep,endpoint_exact=True,initial_energy_exact=True,
            delta_relative=float(np.linalg.norm(u-v)/max(np.linalg.norm(u-theta),1e-300)),
            theta_max_difference=float(np.max(abs(u-v))),
            step_speedup=x['wall_seconds']/y['wall_seconds'],sr_speedup=x['sr_seconds']/y['sr_seconds'])
        result.append(summary);print(json.dumps(summary),flush=True)
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,default=lambda v:v.item())+'\n')
if __name__=='__main__':main()
