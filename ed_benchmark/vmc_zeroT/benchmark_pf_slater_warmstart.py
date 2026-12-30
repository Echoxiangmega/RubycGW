#!/usr/bin/env python3
"""Compare a PF VAP warm start from a cheap optimized Slater raw determinant
to the direct PF raw+VAP path of benchmark_slater_pf_convergence.py.
This is a convergence engineering test, not a phase diagram."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import run_slater_symmetry_vscan as d
import run_unrestricted_vmc as runner
import run_fullpf_vap as vap
from fullpf_sector_search import momentum_label
from fullpf_symmetry import projectors
from fullpf_projected_sampler import ProjectedSampler,image_logs
from fullpf_projected import evaluate,ProjectedPool
from fullpf_stats import energy_diagnostics
from slater_correlations import embedded
from slater_projected import SlaterSampler,image_logs as s_logs,evaluate as s_eval

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-stage',choices=('raw','vap'),default='raw')
    p.add_argument('--steps',type=int,default=16);p.add_argument('--samples',type=int,default=1024)
    p.add_argument('--eval-samples',type=int,default=8192);p.add_argument('--chains',type=int,default=32)
    p.add_argument('--micro',type=int,default=55);p.add_argument('--threads',type=int,default=3)
    p.add_argument('--eval-burn',type=int,default=32);a=p.parse_args()
    if min(a.samples,a.eval_samples)<a.chains or any(x%a.chains for x in (a.samples,a.eval_samples)):p.error('Use complete chain frames')
    old=json.loads((a.baseline/'summary.json').read_text());opts=SimpleNamespace(seed=2026,
        chains=a.chains,micro=a.micro,samples=a.samples,batch=64,max_mib=8192,probes=0,full_from=0,
        thin=1,burn=6,global_probability=.01,balanced_probability=0.,raw_burn=0,correction_span=1,
        sr_blas_threads=a.threads,sr_scratch_dir=None,shift=.05,lr=.01,max_norm=.25,radius=.1,
        max_backtracks=5,min_ess=.6,control='energy',cg_tol=1e-5,cg_maxiter=100,dual_rows=1024,sr_precondition_rank=64)
    o=d.parser().parse_args(['--L1','1','--L2','1','--nf','22','--threads',str(a.threads)])
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=True);results=[]
    def engine(t,sec,seed):return ProjectedSampler(t,sec,seed,a.chains,a.micro,False,.01,0.,0,1)
    def energy(t,u,sec,seed):
        x,logs,_=engine(t,sec,seed).draw(u,a.eval_samples,a.eval_burn,1)
        pool=ProjectedPool(sec,x,logs);e=evaluate(t,u,sec,pool.occ,pool.logs,4.)[0][pool.index];z=energy_diagnostics(e,a.chains)
        return dict(E_per_site=float(e.mean().real/t.g.Ns),E_per_site_error=z['energy_chain_error']/t.g.Ns,
                    ess=z.get('energy_ess_estimate'),rhat=z.get('energy_split_rhat'))
    for family in ('lc_opposite','ps_co_even'):
        source=next(x for x in old if x['family']==family and x['ansatz']=='slater')
        direct=next(x for x in old if x['family']==family and x['ansatz']=='pfaffian')
        theta=np.load(a.baseline/family/'slater'/f'{a.source_stage}_params.npz',allow_pickle=False)['theta']
        t,cfg=d.make(o,family,4.);pf,u=embedded(t,theta);pf.pf_threads=a.threads
        # Actual source sector when using VAP; raw source uses the same
        # target physical irrep as direct PF and tries both real TR phases.
        proj=source['projection'] if a.source_stage=='vap' else direct['projection']
        q=momentum_label(t.g,proj['q']);phases=[proj['phase']]
        if a.source_stage=='raw' and proj['time_reversal']:phases=[0.,np.pi/2]
        candidates=[]
        for phase in phases:
            sec=projectors(t.g,q,proj['point'],proj['time_reversal'],phase)
            try:candidates.append((energy(pf,u,sec,321),sec))
            except ValueError as ex:
                if 'No nonzero projected' not in str(ex):raise
        initial,sec=min(candidates,key=lambda x:x[0]['E_per_site'])
        # Verify full physical amplitude and scalar energy on common roots.
        x,logs,_=SlaterSampler(t,sec,2026,8,55).draw(theta,64,4,1)
        lp=image_logs(pf.prepare(u),sec,x)
        from fullpf_projected_sampler import coherent_logs
        np.testing.assert_allclose(np.exp(coherent_logs(lp,sec)-coherent_logs(logs,sec)),1,rtol=2e-8,atol=2e-8)
        e=s_eval(t,theta,sec,x,logs,4.)[0];ep=evaluate(pf,u,sec,x,lp,4.)[0]
        np.testing.assert_allclose(e,ep,rtol=2e-8,atol=2e-7)
        warm=engine(pf,sec,999);vap.step(pf,u.copy(),warm,4.,SimpleNamespace(**dict(vars(opts),samples=a.chains*2)),1,1)
        chain=engine(pf,sec,2027);trace=[]
        out=root/family;out.mkdir(exist_ok=True)
        for i in range(a.steps):
            u,row=vap.step(pf,u,chain,4.,opts,6,i+1);trace.append(dict(step=i+1,**row))
            runner.write_csv(out/'trace.csv',trace);np.savez(out/'params.npz',theta=u)
            print(f'{family} Slater-{a.source_stage}=>PF {i+1}/{a.steps} E/N={row["E_per_site"]:.8f} wall={row["total_seconds"]:.2f}',flush=True)
        final=energy(pf,u,sec,4097)
        cost_slater=source['raw_training_seconds']+(source['vap_training_seconds'] if a.source_stage=='vap' else 0.)
        cost_pf=sum(x['total_seconds'] for x in trace)
        result=dict(family=family,Ns=t.g.Ns,Nf=t.nf,V=4.,source_stage=a.source_stage,projection=sec.description(),
            initial=initial,final=final,direct=direct['vap_final'],slater_source=source[a.source_stage+'_final'],
            slater_training_seconds=cost_slater,pf_training_seconds=cost_pf,total_training_seconds=cost_slater+cost_pf,
            direct_training_seconds=direct['raw_training_seconds']+direct['vap_training_seconds'],
            initial_matched_energy_error=float(np.max(abs(e-ep))),steps=a.steps,samples=a.samples,eval_samples=a.eval_samples)
        results.append(result);runner.write_json(out/'summary.json',result);runner.write_json(root/'summary.json',results)
if __name__=='__main__':main()
