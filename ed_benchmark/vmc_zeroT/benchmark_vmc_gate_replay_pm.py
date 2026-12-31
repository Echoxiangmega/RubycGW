#!/usr/bin/env python3
"""Compare old and progressive guard on same full candidate-energy pool.
One actual full candidate evaluation per optimizer step; no duplicate heavy
wavefunction evaluations. Replay gate decisions against exact finite-pool
Armijo, not exact ground-state energy. Count roots, not measured wall speed.
"""
import argparse,json,time,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from remeasure_vmc_competitors import source,prepare,read
import run_slater_symmetry_vscan as d
import run_fullpf_vap as vap
import vmc_control_subset as gate
from vmc_control_progressive import progressive_gate
from slater_periodic_chart import Chart
from fullpf_periodic_projection import periodic_trial,restrict

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=3);p.add_argument('--samples',type=int,default=2048);p.add_argument('--chains',type=int,default=32)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--micro',type=int,default=124)
    p.add_argument('--burn',type=int,default=6);p.add_argument('--seed',type=int,default=2026);p.add_argument('--budgets',nargs='+',type=int,default=[512,1024])
    a=p.parse_args();rep=read(a.source/'summary.json');cfg=read(a.source/'config.json')
    st=source(dict(run_dir=str(a.source),V=rep['V'],E_per_site=rep['E_per_site']))
    t,u,sec,physical=prepare(st,a.threads);V=st['model']['V']
    if st['ansatz']=='slater':
        chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']) if st['restricted_chart'] else None
        theta=u if chart is None else chart.restrict(u)
        o=d.parser().parse_args(['--chains',str(a.chains),'--threads',str(a.threads),'--sr-blas-threads',str(a.threads),'--micro',str(a.micro),'--raw-burn','0','--balanced-probability','0'])
        def chain(seed,opt):return d.chain(t,sec,opt,seed,0)
        def step(z,c0,opt,i):return d.step(t,z,c0,V,opt,opt.samples,opt.lr,opt.shift,a.burn,chart)
    else:
        chart=periodic_trial(t,cfg) if st['restricted_periodic72'] else None;theta=u if chart is None else restrict(t,chart,u)
        o=SimpleNamespace(seed=a.seed,chains=a.chains,micro=a.micro,samples=a.samples,batch=64,max_mib=8192,
            probes=0,full_from=0,thin=1,burn=a.burn,global_probability=.01,balanced_probability=.4,raw_burn=0,correction_span=1,sr_blas_threads=a.threads,sr_scratch_dir=None,
            shift=.05,lr=.01,max_norm=.25,radius=.1,max_backtracks=5,min_ess=.6,control='energy',
            cg_tol=1e-6,cg_maxiter=100,dual_rows=2048,sr_precondition_rank=64,global_filter=False,local_filter=False)
        def chain(seed,opt):return vap.sampler(t,sec,SimpleNamespace(**dict(vars(opt),seed=seed)),0)
        def step(z,c0,opt,i):return vap.step(t,z,c0,V,opt,a.burn,i+1,restriction=chart)
    o.samples=a.samples;o.control_subset_samples=min(a.budgets);o.control_subset_sigma=4.
    warm=SimpleNamespace(**dict(vars(o),samples=2*a.chains,control_subset_samples=0))
    step(theta.copy(),chain(a.seed+3,warm),warm,0)
    oldgate=gate.evaluate_gate;records=[];captures=[]
    def capture(pool,w,el,chains,budget,threshold,evaluator,sigma=4.,min_ess=.6):
        ix=np.flatnonzero(w>0);v=np.full(len(w),np.nan+1j*np.nan)
        t0=time.perf_counter();v[ix]=evaluator(ix);eval_seconds=time.perf_counter()-t0
        true=float((w[ix]@v[ix]).real-(pool.weights@el).real)
        item=dict(full_delta=true,threshold=threshold,full_accept=bool(true<=threshold),
                  full_unique=len(ix),full_eval_seconds=eval_seconds,results=[])
        for b in a.budgets:
            for kind,func in [('paired',oldgate),('fullold_progressive',progressive_gate)]:
                calls=[]
                def ev(ids):calls.extend(ids.tolist());return v[ids]
                r,_,_=func(pool,w,el,chains,b,threshold,ev,sigma,min_ess)
                assert len(calls)==len(set(calls))
                item['results'].append(dict(budget=b,method=kind,roots=len(calls),
                    accepted_early=r['accept'],false_early_accept=bool(r['accept'] and not item['full_accept']),report=r))
        captures.append(item)
        return dict(accept=False,delta=None,reason='replay_force_exact'),ix,v
    gate.evaluate_gate=capture
    ch=chain(a.seed,o)
    z=theta.copy()
    for i in range(a.steps):
        captures.clear();start=time.perf_counter();z,row=step(z,ch,o,i)
        records.append(dict(step=i+1,row=row,attempts=captures.copy(),wall=time.perf_counter()-start))
        print(json.dumps(records[-1],default=lambda v:v.item()),flush=True)
        a.output.write_text(json.dumps(dict(source=str(a.source),Ns=t.g.Ns,Nf=t.nf,ansatz=st['ansatz'],samples=a.samples,images=len(sec.coeff),
            records=records),indent=2,default=lambda v:v.item())+'\n')
if __name__=='__main__':main()
