#!/usr/bin/env python3
"""Finite-step convergence/cost test of optional overlap-only early raw SR
versus exact energy-controlled raw throughout. Same initial wavefunction,
sample budget, learning rates and independent final validation. Not an
exact trajectory or thermodynamic phase comparison.
"""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import run_slater_symmetry_vscan as d
import run_fullpf_vap as vap
from slater_sector_seeds import roster,pf_plan
from momentum_stratified_seeds import initialize
from fullpf_symmetry import projectors
from fullpf_projected_sampler import ProjectedSampler
from slater_projected import SlaterSampler,evaluate as sl_eval
from fullpf_projected import evaluate as pf_eval,ProjectedPool
from fullpf_stats import energy_diagnostics
from slater_correlations import embedded
from run_unrestricted_vmc import write_csv,write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=40);p.add_argument('--overlap-steps',type=int,default=30)
    p.add_argument('--samples',type=int,default=1024);p.add_argument('--eval-samples',type=int,default=4096)
    p.add_argument('--chains',type=int,default=32);p.add_argument('--micro',type=int,default=55)
    p.add_argument('--threads',type=int,default=1);p.add_argument('--seeds',nargs='+',default=['lc_opposite','ps_co_even'])
    p.add_argument('--models',nargs='+',default=['slater','pfaffian'])
    a=p.parse_args()
    if not 0<=a.overlap_steps<=a.steps or a.samples%a.chains or a.eval_samples%a.chains:p.error('Invalid complete frames or stages')
    o=d.parser().parse_args(['--L1','1','--L2','1','--nf','22','--threads',str(a.threads),
        '--sr-blas-threads',str(a.threads),'--chains',str(a.chains),'--micro',str(a.micro),
        '--eval-burn','32','--eval-samples',str(a.eval_samples),'--raw-burn','0','--lr','.02'])
    opts=SimpleNamespace(seed=2026,chains=a.chains,micro=a.micro,samples=a.samples,batch=64,max_mib=8192,
        probes=0,full_from=0,thin=1,burn=6,global_probability=o.global_probability,balanced_probability=0.,
        raw_burn=0,correction_span=1,sr_blas_threads=a.threads,sr_scratch_dir=None,shift=.05,lr=.02,
        max_norm=o.max_norm,radius=o.radius,max_backtracks=o.max_backtracks,min_ess=o.min_ess,
        control='energy',cg_tol=o.cg_tol,cg_maxiter=o.cg_maxiter,dual_rows=o.dual_rows,sr_precondition_rank=o.sr_precondition_rank)
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=True);rows=[]
    def engine(t,sec,seed):
        return d.chain(t,sec,o,seed,raw_burn=0) if t.ansatz=='slater' else ProjectedSampler(t,sec,seed,a.chains,a.micro,False,o.global_probability,0.,0,1)
    def energy(t,u,sec,seed):
        x,logs,_=engine(t,sec,seed).draw(u,a.eval_samples,32,1);pool=ProjectedPool(sec,x,logs)
        fun=sl_eval if t.ansatz=='slater' else pf_eval
        e=fun(t,u,sec,pool.occ,pool.logs,4.)[0][pool.index];z=energy_diagnostics(e,a.chains)
        return dict(E_per_site=float(e.mean().real/t.g.Ns),E_per_site_error=z['energy_chain_error']/t.g.Ns,
                    ESS=z.get('energy_ess_estimate'),Rhat=z.get('energy_split_rhat'))
    for fam in a.seeds:
        t,_=d.make(o,fam,4.);mom,irrep=('1/3,1/3','lg_A2') if fam=='lc_opposite' else ('0,0','lg_A1')
        i=next(i for i,r in enumerate(roster(t.g)) if r['momentum']==mom and r['point']==irrep)
        plan=pf_plan(t.g,f'random_{i:04d}');plan['background']=fam
        q,_=initialize(t,plan,.09,.5,2026);pf,phi=embedded(t,q);pf.pf_threads=a.threads
        for model,initial in ((t,q),(pf,phi)):
            if model.ansatz not in a.models:continue
            identity=projectors(t.g,'off','none')
            for early in (0,a.overlap_steps):
                u=initial.copy();trace=[]
                warm=engine(model,identity,999)
                if model.ansatz=='slater':
                    d.step(model,u.copy(),warm,4.,SimpleNamespace(**dict(vars(o),control='energy')),a.chains*2,.02,.05,1)
                else:vap.step(model,u.copy(),warm,4.,SimpleNamespace(**dict(vars(opts),samples=a.chains*2)),1,1)
                chain=engine(model,identity,2026);dest=root/fam/model.ansatz/f'early_{early}';dest.mkdir(parents=True,exist_ok=True)
                for index in range(a.steps):
                    control='overlap' if index<early else 'energy'
                    if model.ansatz=='slater':
                        u,rec=d.step(model,u,chain,4.,SimpleNamespace(**dict(vars(o),control=control)),a.samples,.02,.05,6)
                    else:u,rec=vap.step(model,u,chain,4.,SimpleNamespace(**dict(vars(opts),control=control)),6,index+1)
                    trace.append(dict(step=index+1,control=control,**rec));write_csv(dest/'trace.csv',trace)
                    print(f'{fam} {model.ansatz} overlap-first={early} step={index+1} E/N={rec["E_per_site"]:.8f} t={rec["total_seconds"]:.2f}',flush=True)
                raw=energy(model,u,identity,4096)
                phases=[projectors(t.g,mom,irrep)] if fam=='lc_opposite' else [projectors(t.g,mom,irrep,True,phase) for phase in (0.,np.pi/2)]
                pav=[]
                for sec in phases:
                    try:pav.append((energy(model,u,sec,321),sec.description()))
                    except ValueError as e:
                        if 'No nonzero projected' not in str(e):raise
                best=min(pav,key=lambda x:x[0]['E_per_site']) if pav else (None,None)
                res=dict(family=fam,ansatz=model.ansatz,steps=a.steps,overlap_steps=early,
                         train_samples=a.samples,eval_samples=a.eval_samples,threads=a.threads,raw_final=raw,PAV=best[0],
                         physical_projection=best[1],total_training_seconds=sum(r['total_seconds'] for r in trace),
                         accepted_steps=sum(r['accepted'] for r in trace))
                np.savez(dest/'raw_params.npz',theta=u);write_json(dest/'summary.json',res);rows.append(res);write_json(root/'summary.json',rows)
if __name__=='__main__':main()
