#!/usr/bin/env python3
"""Small matched-determinant multi-step Slater vs PF workflow check.
Both begin at the identical rank-N number-conserving state. Their parameter
charts and later optimization trajectories differ. Not a converged phase
comparison; use a proper V-scan/multiple seeds for physics."""
import argparse,json,hashlib
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import numpy as np
import run_slater_symmetry_vscan as d
import run_unrestricted_vmc as runner
import run_fullpf_vap as vap
from fullpf_sector_search import enumerate_sectors
from fullpf_symmetry import projectors
from momentum_stratified_seeds import initialize
from slater_sector_seeds import pf_plan,roster
from slater_correlations import embedded,measure
from slater_projected import image_logs as sl_logs,evaluate as sl_eval
from fullpf_projected_sampler import ProjectedSampler,image_logs as pf_logs
from fullpf_projected import evaluate as pf_eval,ProjectedPool
from fullpf_projected_correlations import measure_correlations
from fullpf_stats import energy_diagnostics

def save(path,p):runner.write_json(path,p)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',nargs='+',choices=['lc_opposite','ps_co_even'],default=['lc_opposite','ps_co_even'])
    p.add_argument('--raw-steps',type=int,default=20);p.add_argument('--vap-steps',type=int,default=8)
    p.add_argument('--samples',type=int,default=512);p.add_argument('--eval-samples',type=int,default=2048)
    p.add_argument('--order-samples',type=int,default=256);p.add_argument('--chains',type=int,default=16)
    p.add_argument('--micro',type=int,default=55);p.add_argument('--threads',type=int,default=3)
    p.add_argument('--eval-burn',type=int,default=32);a=p.parse_args()
    if any(n%a.chains or n<a.chains for n in (a.samples,a.eval_samples,a.order_samples)):
        raise ValueError('Use complete chain frames')
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=True)
    o=d.parser().parse_args(['--L1','1','--L2','1','--nf','22','--threads',str(a.threads),
        '--sr-blas-threads',str(a.threads),'--chains',str(a.chains),'--micro',str(a.micro),
        '--eval-burn',str(a.eval_burn),'--eval-samples',str(a.eval_samples),'--raw-burn','0'])
    opts=SimpleNamespace(seed=2026,chains=a.chains,micro=a.micro,samples=a.samples,batch=64,max_mib=8192,
        probes=0,full_from=0,thin=1,burn=6,global_probability=o.global_probability,balanced_probability=0.,
        raw_burn=0,correction_span=1,sr_blas_threads=a.threads,sr_scratch_dir=None,shift=.05,lr=.01,
        max_norm=o.max_norm,radius=o.radius,max_backtracks=o.max_backtracks,min_ess=o.min_ess,control='energy',
        cg_tol=o.cg_tol,cg_maxiter=o.cg_maxiter,dual_rows=o.dual_rows,sr_precondition_rank=o.sr_precondition_rank)
    results=[]
    def engine(t,sec,seed):
        if t.ansatz=='slater':return d.chain(t,sec,o,seed,raw_burn=0)
        return ProjectedSampler(t,sec,seed,a.chains,a.micro,False,o.global_probability,0.,0,1)
    def energy(t,u,sec,seed,count=None):
        c=engine(t,sec,seed);count=count or a.eval_samples
        x,logs,_=c.draw(u,count,a.eval_burn,1);pool=ProjectedPool(sec,x,logs)
        if t.ansatz=='slater':el=sl_eval(t,u,sec,pool.occ,pool.logs,4.)[0][pool.index]
        else:el=pf_eval(t,u,sec,pool.occ,pool.logs,4.)[0][pool.index]
        diag=energy_diagnostics(el,a.chains)
        return dict(E_per_site=float(el.mean().real/t.g.Ns),E_per_site_error=diag['energy_chain_error']/t.g.Ns,
                    ESS=diag.get('energy_ess_estimate'),Rhat=diag.get('energy_split_rhat'),samples=count)
    for family in a.seeds:
        t,_=d.make(o,family,4.);target_mom,target_point=('1/3,1/3','lg_A2') if family=='lc_opposite' else ('0,0','lg_A1')
        rr=roster(t.g)
        idx=next(i for i,r in enumerate(rr) if r['momentum']==target_mom and r['point']==target_point)
        plan=pf_plan(t.g,f'random_{idx:04d}');plan['background']=family
        theta,seed_info=initialize(t,plan,.09,.5,2026)
        pf,phi=embedded(t,theta);pf.pf_threads=a.threads
        # Exact scalar E on the same random initial roots, independent of
        # optimization. Each ansatz then evolves its own variational state.
        identity=projectors(t.g,'off','none')
        x,logs,_=engine(t,identity,41).draw(theta,a.samples,a.eval_burn,1)
        lp=pf_logs(pf.prepare(phi),identity,x)
        e=sl_eval(t,theta,identity,x,logs,4.)[0];ep=pf_eval(pf,phi,identity,x,lp,4.)[0]
        np.testing.assert_allclose(e,ep,rtol=1e-7,atol=1e-7)
        for model,u in ((t,theta),(pf,phi)):
            out=root/family/model.ansatz;out.mkdir(parents=True,exist_ok=True)
            ans=model.ansatz;result=dict(family=family,ansatz=ans,Ns=t.g.Ns,Nf=t.nf,V=4.,target_q=target_mom,target_irrep=target_point,
                                        initial_matched_E=float(e.mean().real/t.g.Ns),
                                        initial_matched_max_error=float(np.max(abs(e-ep))),seed_info=seed_info,trace=[])
            for stage,sec,nsteps,lr in [('raw',identity,a.raw_steps,.02),('vap',None,a.vap_steps,.01)]:
                if stage=='vap':
                    candidates=[projectors(t.g,target_mom,target_point)]
                    if target_mom=='0,0':
                        candidates=[projectors(t.g,target_mom,target_point,True,angle) for angle in (0.,np.pi/2)]
                    ee=[]
                    for s in candidates:
                        try:ee.append((energy(model,u,s,321,a.eval_samples),s))
                        except ValueError as exc:
                            if 'No nonzero projected' not in str(exc):raise
                    if not ee:raise RuntimeError('Both projected starts unavailable')
                    initial,sec=min(ee,key=lambda x:x[0]['E_per_site'])
                    result['PAV']=initial;result['projection']=sec.description()
                # Small independent warmup to avoid JIT in step timings,
                # resetting state and chains before the actual updates.
                warm=engine(model,sec,999);small=a.chains*2
                if ans=='slater':d.step(model,u.copy(),warm,4.,o,small,lr,.05,1)
                else:vap.step(model,u.copy(),warm,4.,SimpleNamespace(**dict(vars(opts),samples=small,lr=lr)),1,1)
                chain=engine(model,sec,2026 if stage=='raw' else 2027)
                for i in range(nsteps):
                    if ans=='slater':u,row=d.step(model,u,chain,4.,o,a.samples,lr,.05,6)
                    else:u,row=vap.step(model,u,chain,4.,SimpleNamespace(**dict(vars(opts),lr=lr)),6,i+1)
                    result['trace'].append(dict(stage=stage,step=i+1,**row))
                    print(f'{family} {ans} {stage} {i+1}/{nsteps} E/N={row["E_per_site"]:.7f} wall={row["total_seconds"]:.3f}',flush=True)
                    save(out/'progress.json',result)
                result[stage+'_final']=energy(model,u,sec,4096 if stage=='raw' else 4097)
                np.savez(out/(stage+'_params.npz'),theta=u)
                result[stage+'_training_seconds']=sum(z['total_seconds'] for z in result['trace'] if z['stage']==stage)
            if a.order_samples:
                chain=engine(model,sec,5304);x,logs,_=chain.draw(u,a.order_samples,a.eval_burn,1)
                if ans=='slater':obs=measure(model,u,x,logs,sec,out,a.chains,'native')
                else:obs=measure_correlations(model,u,x,logs,sec,out,a.chains,probes=0)
                result['final_orders']={k:v for k,v in obs.items() if k.startswith('competition_') or k=='observable_samples'}
            save(out/'summary.json',result);results.append(result);save(root/'summary.json',results)
if __name__=='__main__':main()
