#!/usr/bin/env python3
"""Read VMC trace CSVs and suggest what deserves additional optimization.

Training energy and same-pool reweighted energy are not independent final
measurements. No automatic early stop, no comparison across different
Hamiltonians or sectors, and no claim of a confidence interval on drift.
"""
import argparse,csv,json,math,statistics
from collections import Counter
from pathlib import Path
from report_vmc_runtime import locate_stage,trace_steps,stage_level,numeric,read_json

def med(v):return statistics.median(v) if v else None
def vals(rr,k):return [z for r in rr if (z:=numeric(r.get(k))) is not None]
def accepted(r):
    v=r.get('accepted')
    if v is None or str(v).strip()=='':return None
    return str(v).strip().lower() in ('1','true','yes')

def robust_slope(x):
    # Tail length is capped; compute Theil–Sen slope descriptively only.
    return med([(x[j]-x[i])/(j-i) for i in range(len(x)) for j in range(i+1,len(x))])

def summarize(stage,c,rows,window):
    if not rows:return None
    level=stage_level(stage,c);last=rows[-1]
    key=lambda r:(r.get('stage') or r.get('phase') or '',r.get('samples'),r.get('control') or '')
    k=key(last);tail=[]
    for r in reversed(rows):
        if key(r)!=k or len(tail)>=window:break
        tail.append(r)
    tail=tail[::-1];sample=int(last['samples']);done=len(rows)
    old=[numeric(r.get('E_per_site')) for r in tail];e=[z for z in old if z is not None]
    diffs=[];take=[]
    for r in tail:
        a=accepted(r);x=numeric(r.get('E_per_site'));y=numeric(r.get('reweighted_E_per_site'))
        if a is not None:take.append(a)
        if a and x is not None and y is not None:diffs.append(x-y)
    acceptance=sum(take)/len(take) if take else None
    noise=med([abs(z-med(e)) for z in e]) if e else None
    slope=robust_slope(e) if len(e)>1 else None
    delta=med(diffs);ess=med(vals(tail,'ess_fraction'));grad=med(vals(tail,'gradient_norm'))
    report=read_json(stage/'summary.json')
    # Only a completed summary for the same trace can be independent final
    # validation. Substage paths may legitimately have no summary yet.
    final=report if report.get('steps_completed')==done and done==c.get('steps') else {}
    err=numeric(final.get('chain_error_per_site'))
    if err is None:err=numeric(final.get('E_per_site_error'))
    if err is None:err=numeric(final.get('block_error_per_site'))
    rh=numeric(final.get('energy_split_rhat'));final_ess=numeric(final.get('energy_ess_estimate'))
    final_samples=numeric(final.get('eval_samples',final.get('samples')))
    threshold=max(1e-6,.25*err if err is not None else 0.)
    complete=done==c.get('steps')
    if len(tail)<4:review='too_few_same_phase_steps'
    elif k[2]=='overlap':review='overlap_warmup_not_energy_convergence'
    elif rh is not None and rh>1.05 or final_ess is not None and final_samples and final_ess<.25*final_samples:
        review='check_validation_mixing_or_samples'
    elif acceptance is not None and acceptance<.25:review='check_rejections_lr_shift_or_sampling'
    elif ess is not None and ess<.3:review='check_candidate_overlap_or_sampling'
    elif delta is not None and delta>threshold and slope is not None and slope<0:
        review='energy_still_improving_consider_more_steps'
    elif not complete:review='finish_planned_steps_then_reassess'
    else:review='no_clear_training_improvement_remeasure_competitors'
    return dict(run_dir=str(stage),ansatz=c.get('ansatz'),seed=c.get('seed'),V=c.get('V'),Ns=c.get('Ns'),Nf=c.get('nf',c.get('Nf')),
        level=level,projection=json.dumps(c.get('projection'),sort_keys=True),steps_done=done,steps_planned=c.get('steps'),
        tail_steps=len(tail),tail_phase=k[0],tail_samples=sample,control=k[2],
        tail_E_median_per_site=med(e),tail_E_MAD_per_site=noise,tail_E_robust_slope_per_step=slope,
        tail_median_accepted_drop_per_site=delta,tail_accepted_fraction=acceptance,tail_reweight_ESS_fraction=ess,tail_gradient_norm=grad,
        tail_median_backtracks=med(vals(tail,'backtracks')),tail_learning_rate_last=numeric(last.get('learning_rate')),
        tail_shift_last=numeric(last.get('sr_shift')),final_independent_E_per_site=numeric(final.get('E_per_site')),
        final_independent_SE_per_site=err,final_energy_ESS=final_ess,final_energy_Rhat=rh,
        descriptive_drop_threshold=threshold,recommendation=review)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--window',type=int,default=12)
    p.add_argument('--output',type=Path);a=p.parse_args()
    if not 4<=a.window<=100:p.error('Window must be 4..100')
    root=a.root.resolve();output=a.output or root/'scan'/'convergence_review.csv';output.parent.mkdir(parents=True,exist_ok=True)
    rr=[]
    for path in sorted(root.rglob('trace.csv')):
        stage,c=locate_stage(path,root)
        if stage is None:continue
        data=summarize(stage,c,trace_steps(path),a.window)
        if data is not None:rr.append(data)
    if rr:
        tmp=output.with_suffix(output.suffix+'.tmp')
        with tmp.open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
        tmp.replace(output)
    print(json.dumps(dict(stages=len(rr),counts=dict(Counter(r['recommendation'] for r in rr)),output=str(output) if rr else None),indent=2))
    print('Descriptive allocation aid only; compare final independent energies, same model/sector, ESS and correlation observables.')
if __name__=='__main__':main()
