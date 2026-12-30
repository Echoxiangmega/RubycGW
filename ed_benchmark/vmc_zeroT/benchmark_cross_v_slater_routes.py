#!/usr/bin/env python3
"""Matched VAP budget: raw-to-raw vs old final-sector continuation in V.

Both new routes optimize the same physical projector and use the same
final chart and sample budget. This is a limited optimizer comparison,
not a global ground-state/phase determination.
"""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import run_slater_symmetry_vscan as d
import run_unrestricted_vmc as r
from remeasure_vmc_competitors import source,prepare,read
from continue_vmc_sector import model_cfg,physical_sector
from slater_periodic_chart import Chart
from fullpf_symmetry import projectors

def actual(path,threads):
    s=read(path/'summary.json');c=source(dict(run_dir=str(path),V=s['V'],E_per_site=s['E_per_site']))
    assert c['ansatz']=='slater'
    t,u,sec,physical=prepare(c,threads);cfg=read(path/'config.json')
    chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']) if c['restricted_chart'] else None
    return c,t,u,chart,cfg,physical,sec

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True);p.add_argument('--final',type=Path,required=True)
    p.add_argument('--target-v',type=float,required=True);p.add_argument('--output',type=Path,required=True)
    for k,v in dict(raw_steps=16,steps=20,samples=2048,eval_samples=8192,order_samples=2048,threads=3,chains=32,micro=124,eval_burn=64,raw_burn=32,burn=6,eval_thin=2,thin=1,seed=2026).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--lr',type=float,default=.01);p.add_argument('--raw-lr',type=float,default=.02)
    p.add_argument('--shift',type=float,default=.05);a=p.parse_args()
    if any(x%a.chains or x<a.chains for x in (a.samples,a.eval_samples,a.order_samples)):p.error('Invalid samples')
    a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
    c0,t0,u0,p0,cfg0,phys0,sec0=actual(a.raw,a.threads)
    c1,t1,u1,p1,cfg1,phys1,sec1=actual(a.final,a.threads)
    if c0['model']!=c1['model'] or c0['seed']!=c1['seed'] or c0['projection'] is not None or c1['projection'] is None:
        raise ValueError('Need matching completed raw and final checkpoint from same old V and seed')
    new=a.target_v
    o=d.parser().parse_args(['--output',str(a.output),'--competition-only','--intermediate-order-samples',str(a.order_samples),
       '--samples',str(a.samples),'--raw-samples',str(a.samples),'--eval-samples',str(a.eval_samples),
       '--order-samples',str(a.order_samples),'--chains',str(a.chains),'--threads',str(a.threads),
       '--sr-blas-threads',str(a.threads),'--micro',str(a.micro),'--lr',str(a.lr),'--shift',str(a.shift),
       '--eval-burn',str(a.eval_burn),'--raw-burn',str(a.raw_burn),'--burn',str(a.burn),
       '--eval-thin',str(a.eval_thin),'--thin',str(a.thin),'--rng-seed',str(a.seed)])
    def cfg(c,t,old,chart):
        x=model_cfg(c,old,t,new);x.update(Ns=t.g.Ns,Nf=t.nf,nparam=t.nparam)
        if chart is not None:x.update(bloch_counts=chart.counts,bloch_supercell_q=chart.total_q.tolist())
        return x
    def trace_seconds(path):
        import csv
        f=path/'trace.csv'
        return sum(float(x['total_seconds']) for x in csv.DictReader(open(f))) if f.exists() else 0.
    records=[]
    def final_route():
        st=time.perf_counter();dest=a.output/'from_final'
        q=physical_sector(t1,phys1)
        initial=u1 if p1 is None else p1.restrict(u1)
        before_file=a.output/'from_final_initial_energy.json'
        if not before_file.exists():r.write_json(before_file,d.sampled_energy(t1,u1,sec1,new,o,a.seed+511))
        _,rep=d.stage(o,t1,cfg(c1,t1,cfg1,p1),initial,q,dest,a.steps,'cross_V_continuation',a.final,chart=p1)
        init=read(before_file)
        rec=dict(route='from_final',seed=c1['seed'],V=new,source_V=c1['model']['V'],projection=phys1,
            raw_steps=0,VAP_steps=a.steps,E_before=init['E_per_site'],E_before_error=init['chain_error_per_site'],
            E_per_site=rep['E_per_site'],E_error=rep['chain_error_per_site'],
            LC=rep.get('competition_LC_opposite_intertriangle_qmax'),CO=rep.get('competition_CO_full_intertriangle_qmax'),
            training_seconds=trace_seconds(dest),wall_seconds=time.perf_counter()-st,run_dir=str(dest))
        print(json.dumps(rec),flush=True);records.append(rec);r.write_json(a.output/'comparison.json',records)
    def raw_route():
        st=time.perf_counter();raw=a.output/'raw_at_new_V';dest=a.output/'from_raw'
        o0=SimpleNamespace(**dict(vars(o),lr=a.raw_lr))
        initial=u0 if p0 is None else p0.restrict(u0)
        new_raw,rep=d.stage(o0,t0,cfg(c0,t0,cfg0,p0),initial,projectors(t0.g,'off','none'),raw,a.raw_steps,'raw',a.raw,chart=p0)
        full=new_raw if p0 is None else p0.lift(new_raw)
        q=physical_sector(t0,phys1)
        # Exactly match the final route variational chart, not merely Q.
        chart=None if p1 is None else Chart(t0,cfg1['L1'],cfg1['L2'],cfg1['bloch_counts'])
        new_u=full if chart is None else chart.restrict(full)
        q_comp=q if chart is None else chart.quotient(q)
        before_file=a.output/'from_raw_initial_energy.json'
        if not before_file.exists():r.write_json(before_file,d.sampled_energy(t0,full,q_comp,new,o,a.seed+511))
        _,rep=d.stage(o,t0,cfg(c0,t0,cfg0,chart),new_u,q,dest,a.steps,'cross_V_continuation',raw,chart=chart)
        init=read(before_file)
        rec=dict(route='from_raw',seed=c0['seed'],V=new,source_V=c0['model']['V'],projection=phys1,
            raw_steps=a.raw_steps,VAP_steps=a.steps,E_before=init['E_per_site'],E_before_error=init['chain_error_per_site'],
            E_per_site=rep['E_per_site'],E_error=rep['chain_error_per_site'],
            LC=rep.get('competition_LC_opposite_intertriangle_qmax'),CO=rep.get('competition_CO_full_intertriangle_qmax'),
            training_seconds=trace_seconds(raw)+trace_seconds(dest),wall_seconds=time.perf_counter()-st,run_dir=str(dest))
        print(json.dumps(rec),flush=True);records.append(rec);r.write_json(a.output/'comparison.json',records)
    final_route();raw_route()
if __name__=='__main__':main()
