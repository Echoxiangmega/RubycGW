#!/usr/bin/env python3
"""Equal approximate training-wall-budget comparison from the same saved Slater state.

Slater and PF are initially exactly the same physical number-conserving
wavefunction. Their tangent spaces differ. This is finite-budget optimization
engineering, not a converged energy ordering. The original exact embedding
remains an available variational state. No explicit pairing source is added.
"""
import argparse,json,time,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import run_slater_symmetry_vscan as d
import run_fullpf_vap as vap
import run_unrestricted_vmc as runner
from remeasure_vmc_competitors import source,prepare,read
from slater_correlations import embedded
from slater_projected import SlaterSampler,image_logs as slog,evaluate as seval
from fullpf_projected_sampler import ProjectedSampler,image_logs as plog,coherent_logs
from fullpf_projected import evaluate as peval,ProjectedPool
from fullpf_stats import energy_diagnostics
from fullpf_periodic_projection import periodic_trial,restrict,quotient

def write_frozen_checkpoint(root,cfg,record,theta):
    """Immutable, ordinary remeasurement source from a completed benchmark."""
    root=Path(root);ans=record['ansatz'];dest=root/(ans+'_state')
    digest=hashlib.sha256(theta.tobytes()).hexdigest()
    if digest!=record['final_parameter_sha256']:raise ValueError('Benchmark parameter hash mismatch')
    keep=('geometry','L1','L2','t','t1','t2','V','filling','nf','Ns','Nf','seed','backflow','jastrow_shells','rng_seed')
    model={k:cfg[k] for k in keep if k in cfg}
    model.update(ansatz=ans,trial_kind='slater_fullspace' if ans=='slater' else 'fullpf_only',
        kernel_backend='numba',nparam=len(theta),projection=record['projection'],
        restricted_chart=False,restricted_periodic72=False,steps=record['steps'],
        source_run=record['source'],source_theta_sha256=record['source_sha256'],
        benchmark_frozen_state=True)
    if ans=='pfaffian':model['pf_engine']='fused'
    stats=record['final_independent_energy']
    report=dict(model,steps_completed=record['steps'],final_parameter_sha256=digest,
                E_per_site=stats['E_per_site'],chain_error_per_site=stats['SE'],samples=record['eval_samples'],
                energy_measurement='independent_benchmark_final')
    if dest.exists():
        if read(dest/'config.json')!=model or read(dest/'summary.json')!=report or hashlib.sha256(np.load(dest/'final_params.npz',allow_pickle=False)['theta'].tobytes()).hexdigest()!=digest:
            raise ValueError('Existing frozen benchmark state mismatch')
    else:
        dest.mkdir(parents=True)
        vap.save_npz(dest/'final_params.npz',theta=theta);runner.write_json(dest/'config.json',model);runner.write_json(dest/'summary.json',report)
    return dest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=120.);p.add_argument('--max-steps',type=int,default=20)
    for k,v in dict(samples=2048,eval_samples=8192,chains=32,threads=3,micro=124,burn=6,eval_burn=64,seed=20261231).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--lr',type=float,default=.006);p.add_argument('--shift',type=float,default=.08)
    a=p.parse_args()
    if any(n%a.chains or n<4*a.chains for n in (a.samples,a.eval_samples)) or a.seconds<=0 or a.max_steps<1:p.error('Invalid budgets')
    rep=read(a.source/'summary.json');cfg=read(a.source/'config.json');c=source(dict(run_dir=str(a.source),V=rep['V'],E_per_site=rep['E_per_site']))
    if c['ansatz']!='slater' or c['projection'] is None or c['restricted_chart']:
        p.error('Use a completed full-space projected Slater checkpoint (not restricted chart)')
    t,u,sec,phys=prepare(c,a.threads);pf,phi=embedded(t,u);pf.pf_threads=a.threads;V=c['model']['V']
    root=a.output.resolve()
    if root.exists():p.error('Use independent benchmark output')
    root.mkdir(parents=True)
    o=d.parser().parse_args(['--threads',str(a.threads),'--sr-blas-threads',str(a.threads),'--chains',str(a.chains),'--micro',str(a.micro),
        '--lr',str(a.lr),'--shift',str(a.shift),'--raw-burn','0','--balanced-probability','0','--max-norm','.25','--radius','.1','--min-ess','.6','--cg-tol','1e-5'])
    po=SimpleNamespace(seed=a.seed,chains=a.chains,micro=a.micro,samples=a.samples,batch=64,max_mib=8192,
        probes=0,full_from=0,thin=1,burn=a.burn,global_probability=.01,balanced_probability=0.,raw_burn=0,
        correction_span=1,sr_blas_threads=a.threads,sr_scratch_dir=None,shift=a.shift,lr=a.lr,max_norm=.25,radius=.1,
        max_backtracks=5,min_ess=.6,control='energy',cg_tol=1e-5,cg_maxiter=100,dual_rows=1024,sr_precondition_rank=64)
    def chain(m,seed):
        if m.ansatz=='slater':return d.chain(m,sec,o,seed,0)
        return ProjectedSampler(m,sec,seed,a.chains,a.micro,False,.01,0.,0,1)
    def energy(m,v,seed):
        x,L,_=chain(m,seed).draw(v,a.eval_samples,a.eval_burn,1);pp=ProjectedPool(sec,x,L)
        ev=(seval(m,v,sec,pp.occ,pp.logs,V)[0] if m.ansatz=='slater' else peval(m,v,sec,pp.occ,pp.logs,V,64,8192)[0])
        vals=ev[pp.index];stat=energy_diagnostics(vals,a.chains)
        return dict(E_per_site=float(vals.mean().real/t.g.Ns),SE=stat['energy_chain_error']/t.g.Ns,ESS=stat.get('energy_ess_estimate'),Rhat=stat.get('energy_split_rhat'))
    # Independently verify every common initial amplitude and local energy.
    init,sl,_=chain(t,a.seed+1).draw(u,a.chains*2,8,1);pl=plog(pf.prepare(phi),sec,init)
    np.testing.assert_allclose(np.exp(coherent_logs(pl,sec)-coherent_logs(sl,sec)),1,atol=1e-8,rtol=1e-8)
    es=seval(t,u,sec,init,sl,V)[0];ep=peval(pf,phi,sec,init,pl,V,64,8192)[0]
    np.testing.assert_allclose(es,ep,atol=1e-8,rtol=1e-8)
    start_energy=energy(t,u,a.seed+2)
    records=[]
    for m,v in ((t,u.copy()),(pf,phi.copy())):
        if m.ansatz=='slater':d.step(m,v.copy(),chain(m,a.seed+3),V,o,a.chains*2,a.lr,a.shift,1)
        else:
            warmopts=SimpleNamespace(**dict(vars(po),samples=a.chains*2))
            vap.step(m,v.copy(),chain(m,a.seed+3),V,warmopts,1,1)
        ch=chain(m,a.seed);ch.occ=init[-a.chains:].copy()
        trace=[];dt=0.
        for i in range(a.max_steps):
            if m.ansatz=='slater':v,row=d.step(m,v,ch,V,o,a.samples,a.lr,a.shift,a.burn)
            else:v,row=vap.step(m,v,ch,V,po,a.burn,i+1)
            trace.append(dict(iteration=i+1,**row));dt+=row['total_seconds']
            runner.write_csv(root/(m.ansatz+'_trace.csv'),trace)
            np.savez(root/(m.ansatz+'_params.npz'),theta=v)
            print(m.ansatz,i+1,'train',dt,'E/site',row['E_per_site'],flush=True)
            if dt>=a.seconds:break
        end=energy(m,v,a.seed+4)
        r=dict(ansatz=m.ansatz,Ns=t.g.Ns,Nf=t.nf,projection=phys,source=c['run_dir'],source_sha256=c['parameter_sha256'],
               initial_local_E_max_difference=float(np.max(abs(es-ep))),initial_independent_energy=start_energy,
               final_independent_energy=end,requested_training_seconds=a.seconds,actual_training_seconds=dt,steps=len(trace),
               samples=a.samples,eval_samples=a.eval_samples,threads=a.threads,micro=a.micro,shift=a.shift,lr=a.lr,
               final_parameter_sha256=hashlib.sha256(v.tobytes()).hexdigest())
        write_frozen_checkpoint(root,cfg,r,v)
        records.append(r);runner.write_json(root/'summary.json',records);print(json.dumps(r),flush=True)
if __name__=='__main__':main()
