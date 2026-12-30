#!/usr/bin/env python3
"""Experiment: common random proposals for two nearby frozen VMC states.

Both marginal transition kernels are unchanged. Start both at common
nonnull configurations, thermalize, and generate identical random proposal
arrays (verified RNG states). Correlation may reduce energy-difference
variance without cross-state local-energy evaluations; not guaranteed.
"""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from remeasure_vmc_pair_bridge import state
from fullpf_projected import ProjectedPool
from fullpf_projected_sampler import coherent_logs,ProjectedSampler
from fullpf_stats import energy_diagnostics
from slater_projected import SlaterSampler

def make_chain(st,a,seed,raw_burn):
    c,t,u,sec,p=st
    if c['ansatz']=='slater':return SlaterSampler(t,sec,seed,a.chains,a.micro,.01,a.correction_span,raw_burn,0.)
    return ProjectedSampler(t,sec,seed,a.chains,a.micro,False,.01,.4,raw_burn,a.correction_span)

def log_amp(st,x):
    c,t,u,sec,p=st
    if c['ansatz']=='slater':from_module=__import__('slater_projected')
    else:from_module=__import__('fullpf_projected_sampler')
    return coherent_logs(from_module.image_logs(t.prepare(u),sec,x),sec)

def sample_eval(st,a,ch,start=None):
    c,t,u,sec,p=st
    if c['ansatz']=='slater':from_module=__import__('slater_projected')
    else:from_module=__import__('fullpf_projected')
    if start is not None:ch.occ=start.copy()
    start_time=time.perf_counter();x,logs,stats=ch.draw(u,a.samples,a.burn,a.thin)
    sampled=time.perf_counter();pool=ProjectedPool(sec,x,logs)
    e=from_module.evaluate(t,u,sec,pool.occ,pool.logs,c['model']['V'])[0][pool.index].real/t.g.Ns
    return x,e,dict(stats,sample_seconds=sampled-start_time,eval_seconds=time.perf_counter()-sampled)

def common_starts(s0,s1,a):
    # Warm states from the old state, then projected burn BOTH marginals.
    ch=make_chain(s0,a,a.seed+100,a.raw_burn)
    x=ch.draw(s0[2],a.chains,a.burn,1)[0]
    rng=np.random.default_rng(a.seed+101)
    for _ in range(128):
        valid=np.isfinite(log_amp(s0,x).real)&np.isfinite(log_amp(s1,x).real)
        bad=np.flatnonzero(~valid)
        if not len(bad):return x
        for i in bad:x[i]=np.sort(rng.choice(s0[1].g.Ns,s0[1].nf,replace=False))
    raise ValueError('No common projected support found; use independent or bridge')

def summarize(a,x0,x1,e0,e1,st0,st1,mode,common):
    delta=e1-e0;da=energy_diagnostics(e0,a.chains);db=energy_diagnostics(e1,a.chains);dd=energy_diagnostics(delta,a.chains)
    corr=float(np.corrcoef(e0,e1)[0,1]) if np.std(e0)>0 and np.std(e1)>0 else None
    hypothetical=float(np.hypot(da['energy_chain_error'],db['energy_chain_error']))
    paired=dd['energy_chain_error']
    return dict(mode=mode,common_rng_verified=bool(common),same_configuration_fraction=float(np.mean(np.all(x0==x1,axis=1))),
      E0=float(e0.mean()),E1=float(e1.mean()),delta=float(delta.mean()),SE_delta_paired=paired,
      hypothetical_independent_SE=hypothetical,local_energy_corr=corr,
      relative_SE_reduction=None if paired==0 else hypothetical/paired,
      diagnostic0=da,diagnostic1=db,diagnostic_delta=dd,sampler0=st0,sampler1=st1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--index-a',type=int,default=0)
    p.add_argument('--index-b',type=int,default=1);p.add_argument('--output',type=Path,required=True)
    for k,v in dict(samples=2048,chains=32,threads=3,micro=124,burn=64,raw_burn=32,thin=2,correction_span=1,seed=28321).items():p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--independent-control',action='store_true');a=p.parse_args()
    if a.samples%a.chains or a.samples<4*a.chains:p.error('Need complete chain frames')
    c=json.loads(a.plan.read_text())['candidates']
    s0=state(c[a.index_a],a.threads);s1=state(c[a.index_b],a.threads)
    if s0[0]['model']!=s1[0]['model'] or s0[0]['ansatz']!=s1[0]['ansatz']:
        raise ValueError('Benchmark requires same model and ansatz to match random proposals')
    start=time.perf_counter();common=common_starts(s0,s1,a);warm=time.perf_counter()-start
    ca=make_chain(s0,a,a.seed,0);cb=make_chain(s1,a,a.seed,0)
    x0,e0,st0=sample_eval(s0,a,ca,common);x1,e1,st1=sample_eval(s1,a,cb,common)
    verified=ca.rng.bit_generator.state==cb.rng.bit_generator.state
    result=dict(source0=s0[0],source1=s1[0],settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
          common_warm_seconds=warm,coupled=summarize(a,x0,x1,e0,e1,st0,st1,'coupled',verified))
    if a.independent_control:
        ca=make_chain(s0,a,a.seed+10,a.raw_burn);cb=make_chain(s1,a,a.seed+11,a.raw_burn)
        x0,e0,st0=sample_eval(s0,a,ca);x1,e1,st1=sample_eval(s1,a,cb)
        result['independent']=summarize(a,x0,x1,e0,e1,st0,st1,'independent',False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,default=lambda x:x.item())+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source0','source1','settings')},indent=2,default=lambda x:x.item()))
if __name__=='__main__':main()
