#!/usr/bin/env python3
"""Compare energy-gated versus overlap-gated VAP from an identical source.

Only the optimizer acceptance rule changes. Samples, seed, sector, chart,
SR shift and learning rate are fixed. Independent final energies test the
finite-budget trajectory, not thermodynamic phase or general equivalence.
"""
import argparse,json,time,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from remeasure_vmc_competitors import source,prepare,read
import run_slater_symmetry_vscan as d
import run_fullpf_vap as vap
from slater_periodic_chart import Chart
from fullpf_periodic_projection import periodic_trial,restrict,lift

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=8);p.add_argument('--samples',type=int,default=2048)
    p.add_argument('--eval-samples',type=int,default=4096);p.add_argument('--chains',type=int,default=32)
    p.add_argument('--micro',type=int,default=124);p.add_argument('--threads',type=int,default=3)
    p.add_argument('--burn',type=int,default=6);p.add_argument('--eval-burn',type=int,default=64)
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--overlap-first',type=int);p.add_argument('--subset-samples',type=int,default=0)
    a=p.parse_args()
    if min(a.steps,a.chains,a.threads)<1 or any(n%a.chains for n in (a.samples,a.eval_samples)):p.error('Invalid sample budget')
    if a.overlap_first is not None and not 0<=a.overlap_first<=a.steps:p.error('Invalid early overlap steps')
    if a.subset_samples and not(4*a.chains<=a.subset_samples<a.samples and a.subset_samples%a.chains==0):p.error('Invalid subset budget')
    rep=read(a.source/'summary.json');cfg=read(a.source/'config.json')
    c=source(dict(run_dir=str(a.source),V=rep['V'],E_per_site=rep['E_per_site']))
    t,u,sec,physical=prepare(c,a.threads);V=c['model']['V']
    assert physical['q'] is not None,'Needs a projected source'
    if c['ansatz']=='slater':
        chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']) if c['restricted_chart'] else None
        theta=u if chart is None else chart.restrict(u);expand=lambda z:z if chart is None else chart.lift(z)
        o=d.parser().parse_args(['--chains',str(a.chains),'--threads',str(a.threads),
              '--sr-blas-threads',str(a.threads),'--micro',str(a.micro),'--raw-burn','0',
              '--eval-samples',str(a.eval_samples),'--eval-burn',str(a.eval_burn),'--eval-thin','2'])
        def chain(seed,opt):return d.chain(t,sec,opt,seed,0)
        def step(z,c0,opt,burn,i):return d.step(t,z,c0,V,opt,opt.samples,opt.lr,opt.shift,burn,chart)
        def energy(z,opt):return d.sampled_energy(t,expand(z),sec,V,opt,a.seed+900)
    elif c['ansatz']=='pfaffian':
        chart=periodic_trial(t,cfg) if c['restricted_periodic72'] else None
        theta=u if chart is None else restrict(t,chart,u);expand=lambda z:z if chart is None else lift(t,chart,z)
        o=SimpleNamespace(seed=a.seed,chains=a.chains,micro=a.micro,samples=a.samples,batch=64,
         max_mib=8192,probes=0,full_from=0,thin=1,burn=a.burn,global_probability=.01,
         balanced_probability=.4,raw_burn=0,correction_span=1,sr_blas_threads=a.threads,sr_scratch_dir=None,
         shift=.05,lr=.01,max_norm=.25,radius=.1,max_backtracks=5,min_ess=.6,control='energy',
         cg_tol=1e-6,cg_maxiter=100,dual_rows=2048,sr_precondition_rank=64,eval_samples=a.eval_samples,
         eval_burn=a.eval_burn,eval_thin=2,eval_probes=0,global_filter=False,local_filter=False)
        def chain(seed,opt):return vap.sampler(t,sec,SimpleNamespace(**dict(vars(opt),seed=seed)),0)
        def step(z,c0,opt,burn,i):return vap.step(t,z,c0,V,opt,burn,i+1,restriction=chart)
        def energy(z,opt):return vap.energy_report(t,expand(z),sec,V,opt,900)
    else:raise ValueError('Unsupported ansatz')
    o.samples=a.samples
    # Exclude JIT startup from both routes. All timing is real production kernels.
    for ctl in ('energy','overlap'):
        w=SimpleNamespace(**dict(vars(o),samples=2*a.chains,control=ctl))
        step(theta.copy(),chain(a.seed+777,w),w,1,0)
    result=[];out={}
    routes=[(0,0),(0,a.subset_samples)] if a.subset_samples else [(0,0),(a.steps if a.overlap_first is None else a.overlap_first,0)]
    for early,subset in routes:
        z=theta.copy();ch=chain(a.seed,o);rec=[]
        for i in range(a.steps):
            control='overlap' if i<early else 'energy'
            opt=SimpleNamespace(**dict(vars(o),control=control,control_subset_samples=subset))
            z,row=step(z,ch,opt,a.burn,i);row.update(step=i+1,control=control)
            rec.append(row);print(json.dumps(row,default=lambda v:v.item()),flush=True)
        final=energy(z,o);out[(early,subset)]=z.copy()
        summary=dict(early_overlap_steps=early,control_subset_samples=subset,steps=a.steps,Ns=t.g.Ns,Nf=t.nf,seed=c['seed'],ansatz=c['ansatz'],
            physical_projection=physical,images=len(sec.coeff),source=str(a.source),samples=a.samples,
            eval_samples=a.eval_samples,threads=a.threads,micro=a.micro,
            E_per_site=final['E_per_site'],E_error=final.get('chain_error_per_site'),
            accepted_steps=int(sum(x['accepted'] for x in rec)),train_seconds=sum(x['total_seconds'] for x in rec),
            control_seconds=sum(x['control_seconds'] for x in rec),rows=rec)
        result.append(summary)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,indent=2,default=lambda v:v.item())+'\n')
        print(json.dumps({k:v for k,v in summary.items() if k!='rows'},default=lambda v:v.item()),flush=True)
    if len(out)==2:
        x,y=out.values()
        result.append(dict(theta_exact=bool(np.array_equal(x,y)),max_theta_diff=float(np.max(abs(x-y))),
                           relative_theta_diff=float(np.linalg.norm(x-y)/max(np.linalg.norm(x-theta),1e-300)),
                           speedup=result[0]['train_seconds']/result[1]['train_seconds']))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,default=lambda v:v.item())+'\n')
if __name__=='__main__':main()
