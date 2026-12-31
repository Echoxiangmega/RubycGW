#!/usr/bin/env python3
"""Exact even-N gauge-compensated PAV/VAP from a completed Slater/PF source.

Use the actual signed point group (sg_* irreps), preserve the legitimate
translation quotient when compatible, and measure only LC/CO/CDW. The
ordinary sector scan is retained; this is a separate explicit signed
sector refinement, with no pairing measurement or stochastic probes.
"""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from remeasure_vmc_competitors import source,prepare,read
from continue_vmc_sector import opts,model_cfg
from fullpf_gauge_symmetry import gauge_projectors
from fullpf_periodic_projection import periodic_trial,restrict,lift,quotient
from slater_periodic_chart import Chart
from fullpf_symmetry import projectors
import run_slater_symmetry_vscan as d
import run_periodic72_hybrid_vscan as hybrid
import run_fullpf_symmetry_stages as staged
import run_fullpf_vap as vap
import run_unrestricted_vmc as r

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--momentum',required=True);p.add_argument('--point',required=True)
    p.add_argument('--tr',action='store_true');p.add_argument('--phase',type=float,default=0.)
    p.add_argument('--release-chart',action='store_true')
    p.add_argument('--jitter',type=float,default=0.,help='Explicit full-space restart perturbation (relative norm, separate new state)')
    for k,v in dict(steps=40,samples=8192,eval_samples=16384,order_samples=8192,chains=32,threads=3,
        micro=124,thin=1,eval_thin=2,burn=6,eval_burn=96,raw_burn=64,seed=2026,sr_mixed_iterations=0,
        sr_precondition_rank=64,sr_parameter_row_rank=0,max_mib=8192,correction_span=1,quantum_samples=128).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--lr',type=float,default=.01);p.add_argument('--shift',type=float,default=.05)
    a=p.parse_args();a.output=a.output.resolve()
    if (min(a.chains,a.samples,a.threads,a.micro,a.thin,a.eval_thin,a.correction_span)<1
        or a.steps<0 or a.chains<4 or a.eval_samples<4*a.chains or a.order_samples<a.chains
        or any(n%a.chains for n in (a.samples,a.eval_samples,a.order_samples,a.quantum_samples))
        or not 0<=a.jitter<.5 or (a.jitter and not a.release_chart) or not 0<=a.sr_mixed_iterations<=300 or not 0<=a.sr_parameter_row_rank<=512):
        p.error('Invalid sampling settings or jitter; jitter requires --release-chart')
    if not a.point.startswith('sg_'):p.error('Specify an actual gauge-compensated sg_* irrep; plain sectors use original scan')
    if a.output==a.source.resolve() or a.source.resolve() in a.output.parents:p.error('Use independent destination')
    from vmc_run_lock import writer_lock
    with writer_lock(a.output,'gauge_vap'):run(a)

def run(a):
    old=read(a.source/'summary.json');src=read(a.source/'config.json')
    c=source(dict(run_dir=str(a.source),V=old['V'],E_per_site=old['E_per_site']))
    t,theta,oldsec,oldphysical=prepare(c,a.threads);V=c['model']['V']
    physical=gauge_projectors(t.g,a.momentum,a.point,t.nf,a.tr,a.phase)
    chart=None;u=theta.copy();source_path=a.source
    if c['restricted_chart'] and not a.release_chart:
        chart=Chart(t,src['L1'],src['L2'],src['bloch_counts']);u=chart.restrict(theta);computed=chart.quotient(physical)
    elif c['restricted_periodic72'] and not a.release_chart:
        chart=periodic_trial(t,src);u=restrict(t,chart,theta);computed=quotient(chart,physical)
    else:computed=physical
    if a.jitter:
        rng=np.random.default_rng(a.seed+171)
        Q,j,eta=t.unpack(u)
        if c['ansatz']=='slater':
            noise=rng.normal(size=Q.shape)+1j*rng.normal(size=Q.shape)
            Q+=noise*(a.jitter*np.linalg.norm(Q)/max(np.linalg.norm(noise),1e-300))
        else:
            n=len(t.upper[0]);noise=rng.normal(size=n)+1j*rng.normal(size=n)
            Q[t.upper]+=noise*(a.jitter*np.linalg.norm(Q[t.upper])/max(np.linalg.norm(noise),1e-300))
            Q[t.upper[1],t.upper[0]]=-Q[t.upper]
        u=t.pack(Q,j,eta);source_path=None
    a.output.mkdir(parents=True,exist_ok=True)
    identity=dict(source=c,physical_projection=physical.description(),computed_images=len(computed.coeff),
        options={k:v for k,v in vars(a).items() if k not in ('source','output')})
    if not identity['options'].get('sr_parameter_row_rank',0):identity['options'].pop('sr_parameter_row_rank',None)
    meta=a.output/'gauge_run.json'
    if meta.exists() and read(meta)!=identity:raise ValueError('Signed run source/options changed; choose a new output')
    r.write_json(meta,identity)
    cfg=model_cfg(c,src,t,V);cfg.pop('cross_V_continuation',None)
    cfg.update(gauge_vap=True,gauge_source=str(a.source.resolve()),gauge_initial_parameter_sha256=vap.digest(u))
    dest=a.output/'state'
    if c['ansatz']=='slater':
        a.target_v=V;a.control='energy';a.projected_overlap_fraction=0.;a.check_initial_samples=0
        o=opts(a);o.output=a.output
        cfg.update(Ns=t.g.Ns,Nf=t.nf,nparam=t.nparam)
        if chart is not None:cfg.update(bloch_counts=chart.counts,bloch_supercell_q=chart.total_q.tolist())
        z,rep=d.stage(o,t,cfg,u,physical,dest,a.steps,'gauge_vap',source_path,chart=chart)
        final=z if chart is None else chart.lift(z)
        qchain=lambda: d.chain(t,computed,o,a.seed+703,0)
    else:
        values={k:getattr(a,k) for k in ('threads','chains','samples','eval_samples','order_samples','micro','thin','eval_thin',
                 'burn','eval_burn','raw_burn','lr','shift','max_mib','sr_precondition_rank','correction_span')}
        if getattr(a,'sr_parameter_row_rank',0):values['sr_parameter_row_rank']=a.sr_parameter_row_rank
        values.update(sr_blas_threads=a.threads,balanced_probability=.4,probes=0,origins=2,batch=64,basis='off',intermediate_basis='off')
        o=SimpleNamespace(opts=dict(staged.resolved(values),sr_mixed_iterations=a.sr_mixed_iterations),
                          projected_control='energy',raw_order_samples=None,raw_competition_only=False)
        v=hybrid.namespace(o,'gauge_vap',a.steps,a.seed)
        z,conf,rep=hybrid.restricted_stage(o,t,chart,u,cfg,dest,source_path,physical,a.steps,'gauge_vap',a.seed)
        final=np.load(dest/'final_params.npz')['theta']
        qchain=lambda:vap.sampler(t,computed,v,703)
        obfile=dest/'observables.json'
        if obfile.exists():obs=read(obfile)
        else:
            from fullpf_projected_correlations import measure_correlations
            x,ll,_=vap.sampler(t,computed,v,704).draw(final,a.order_samples,a.eval_burn,a.eval_thin)
            obs=measure_correlations(t,final,x,ll,computed,dest,a.chains,competition_only=True)
            r.write_json(obfile,obs)
        rep.update(obs);r.write_json(dest/'summary.json',rep)
    if a.quantum_samples and not (dest/'quantum_numbers.json').exists():
        from fullpf_quantum_numbers import diagnose
        x,ll,_=qchain().draw(final,a.quantum_samples,a.eval_burn,a.eval_thin)
        result=diagnose(t,final,computed,x,ll,a.chains);result['sector']=physical.description()
        r.write_json(dest/'quantum_numbers.json',result)
    print(json.dumps(dict(E_per_site=rep['E_per_site'],E_error=rep.get('chain_error_per_site'),
         physical_projection=physical.description(),computed_images=len(computed.coeff),state=str(dest),
         LC=rep.get('competition_LC_opposite_intertriangle_qmax'),CO=rep.get('competition_CO_full_intertriangle_qmax')),indent=2),flush=True)
if __name__=='__main__':main()
