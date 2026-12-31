#!/usr/bin/env python3
"""Independent checkpoint blocks to refine a few known competing sectors.

Keep the initial physical state and every finite-VAP block. Validation is
independent; a noisy finite-step fit is not allowed to erase an earlier
variational candidate. Optional restart after a statistically large rise
is an optimizer heuristic, not a ground-state proof. No raw-sector scan
is replaced and no source files are modified.
"""
import argparse,json,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from remeasure_vmc_competitors import source,prepare,read
from continue_vmc_sector import run as continue_run
import run_unrestricted_vmc as r

def candidate(path):
    s=read(path/'summary.json')
    return source(dict(run_dir=str(path),V=s['V'],E_per_site=s['E_per_site'],
        competition_LC_opposite_intertriangle_qmax=s.get('competition_LC_opposite_intertriangle_qmax'),
        competition_CO_full_intertriangle_qmax=s.get('competition_CO_full_intertriangle_qmax')))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--source',type=Path);g.add_argument('--plan',type=Path)
    p.add_argument('--index',type=int,default=0);p.add_argument('--output',type=Path,required=True)
    for k,v in dict(blocks=3,block_steps=20,samples=8192,eval_samples=16384,order_samples=2048,
                  chains=32,threads=3,micro=124,thin=1,eval_thin=2,burn=6,eval_burn=96,raw_burn=64,
                  seed=638271,sr_mixed_iterations=0,sr_precondition_rank=64,sr_parameter_row_rank=0,max_mib=8192,correction_span=1).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--lr',type=float,default=.003);p.add_argument('--shift',type=float,default=.1)
    p.add_argument('--lr-decay',type=float,default=.8)
    p.add_argument('--restart-rise-sigma',type=float,help='If validation rises by this many combined SE vs best observed, next block starts from that best with reduced learning rate')
    p.add_argument('--restart-lr-factor',type=float,default=.5)
    p.add_argument('--release-chart',action='store_true')
    a=p.parse_args()
    if (min(a.blocks,a.block_steps,a.chains,a.threads,a.micro,a.thin,a.eval_thin)<1
            or a.chains<4 or min(a.samples,a.order_samples)<a.chains or a.eval_samples<4*a.chains
            or any(n%a.chains for n in (a.samples,a.eval_samples,a.order_samples))
            or not np.isfinite(a.lr+a.shift) or min(a.lr,a.shift)<=0 or not 0<a.lr_decay<=1
            or not 0<a.restart_lr_factor<=1 or (a.restart_rise_sigma is not None and not a.restart_rise_sigma>0)
            or not 0<=a.sr_mixed_iterations<=300 or not 0<=a.sr_parameter_row_rank<=512):p.error('Invalid optimizer settings')
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=True)
    if a.source:c=candidate(a.source.resolve())
    else:
        plan=read(a.plan)['candidates']
        if not 0<=a.index<len(plan):p.error('Candidate index outside frozen plan')
        c=plan[a.index]
    if root==Path(c['run_dir']).resolve() or Path(c['run_dir']).resolve() in root.parents:raise ValueError('Choose independent output')
    from vmc_run_lock import writer_lock
    with writer_lock(root,'refine'):
        return run(a,root,c)

def run(a,root,c):
    # Validate the exact source hash and real physical projector before work.
    t,u,sec,p=prepare(c,a.threads)
    if not c['projection'] or c['projection']['q'] is None:raise ValueError('Refine a completed physical sector, not raw')
    settings={k:v for k,v in vars(a).items() if k not in ('source','plan','index','output')}
    if not settings.get('sr_parameter_row_rank',0):settings.pop('sr_parameter_row_rank',None)
    identity=dict(source=c,settings=settings);cf=root/'refine_config.json'
    if cf.exists() and read(cf)!=identity:raise ValueError('Changed refinement source or settings: choose new output')
    r.write_json(cf,identity)
    V=c['model']['V'];lr=a.lr;current=c;best=c;records=[];pool=[c]
    for i in range(a.blocks):
        dest=root/f'block_{i+1:03d}'
        # Independent new block, preserving the exact physical projection.
        o=SimpleNamespace(**{k:getattr(a,k) for k in ('samples','eval_samples','order_samples','chains','threads','micro','thin',
             'eval_thin','burn','eval_burn','raw_burn','sr_mixed_iterations','sr_precondition_rank','max_mib','correction_span','shift')},
             source=Path(current['run_dir']),plan=None,index=0,output=dest,
             target_v=V,steps=a.block_steps,lr=lr,control='energy',projected_overlap_fraction=0.,seed=a.seed+i*11003,
             release_chart=bool(a.release_chart and (current['restricted_chart'] or current['restricted_periodic72'])),check_initial_samples=0)
        if getattr(a,'sr_parameter_row_rank',0):o.sr_parameter_row_rank=a.sr_parameter_row_rank
        outcome=continue_run(o,current,dest)
        new=candidate(Path(outcome['run_dir']));pool.append(new)
        if new['projection']!=c['projection'] or new['model']!=c['model']:raise ValueError('Refinement changed physical sector/model')
        prior=best;err=None
        if prior['prior_error_per_site'] is not None and new['prior_error_per_site'] is not None:
            err=float(np.hypot(prior['prior_error_per_site'],new['prior_error_per_site']))
        gap=new['prior_E_per_site']-prior['prior_E_per_site']
        rise=bool(a.restart_rise_sigma is not None and err is not None and gap>a.restart_rise_sigma*err)
        if new['prior_E_per_site']<best['prior_E_per_site']:best=new
        records.append(dict(block=i+1,source_run=current['run_dir'],run_dir=new['run_dir'],parameter_sha256=new['parameter_sha256'],
                    V=V,E_per_site=new['prior_E_per_site'],E_per_site_error=new['prior_error_per_site'],
                    LC=new['LC'],CO=new['CO'],lr=lr,shift=a.shift,steps=a.block_steps,samples=a.samples,
                    combined_error_vs_prior_best=err,gap_vs_prior_best=gap,restart_next_from_best=rise,
                    best_observed_run=best['run_dir']))
        r.write_csv(root/'refine_scan.csv',records)
        # Freeze every distinct checkpoint, including baseline, and never
        # overwrite a previously constructed plan.
        chosen=[];seen=set()
        for j,can in enumerate(pool):
            key=(can['parameter_sha256'],json.dumps(can['projection'],sort_keys=True))
            if key in seen:continue
            seen.add(key);chosen.append(dict(can,index=len(chosen),reason=['refinement_baseline' if j==0 else f'refinement_block_{j}']))
        plan=dict(format='frozen_vmc_remeasurement_v1',candidates=chosen)
        path=root/('refine_plan_'+hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:12]+'.json')
        r.write_json(path,plan)
        r.write_json(root/'refine_summary.json',dict(complete=i+1==a.blocks,blocks_completed=i+1,
               baseline=c,best_observed=best,latest=new,remeasurement_plan=str(path),records=records))
        print(json.dumps(records[-1]),flush=True)
        current=best if rise else new
        lr*=a.lr_decay*(a.restart_lr_factor if rise else 1.)
    return read(root/'refine_summary.json')
if __name__=='__main__':main()
