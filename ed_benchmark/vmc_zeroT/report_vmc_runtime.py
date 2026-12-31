#!/usr/bin/env python3
"""Read native Slater/PF trace CSVs without sampling or loading wavefunctions.

Report recent observed step cost and a same-budget estimate only for
already initialized stages. Unknown future sample/control phases are left
unestimated, not extrapolated from raw to projected stages. No estimate of
queue time, future uninitialized sectors, validation or order measurement.
"""
import argparse,csv,json,math,statistics
from collections import defaultdict
from pathlib import Path

PARTS=('sampling','energy_gradient','sr','control')
MODEL_KEYS=('geometry','L1','L2','t','t1','t2','backflow','jastrow_shells')
FIELDS=['run_dir','ansatz','seed','V','Ns','Nf','level','projector','chart','planned_steps','done_steps',
        'remaining_steps','latest_samples','latest_phase','latest_control','median_latest_step_s','training_seconds',
        'estimated_known_remaining_s','unknown_remaining_steps','estimated_remaining_s','status',*MODEL_KEYS]

def read_json(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return {}

def numeric(x):
    try:
        a=float(x);return a if math.isfinite(a) else None
    except (TypeError,ValueError):return None

def locate_stage(path,root):
    for parent in path.parents:
        c=read_json(parent/'config.json')
        if c and 'steps' in c and 'ansatz' in c:return parent,c
        if parent==root:break
    return None,None

def trace_steps(path):
    try:
        with path.open() as f:rr=list(csv.DictReader(f))
    except OSError:return []
    by={}
    for r in rr:
        k=numeric(r.get('step',r.get('iteration')));t=numeric(r.get('total_seconds'));n=numeric(r.get('samples'))
        if k is None or t is None or n is None or k<1 or int(k)!=k or t<=0 or n<1 or int(n)!=n:continue
        by[int(k)]=dict(r,step=int(k),samples=int(n),total_seconds=t)
    # A live partial trace cannot give evidence for an uncommitted gap.
    if not by:return []
    return [by[i] for i in range(1,max(by)+1) if i in by] if sorted(by)==list(range(1,max(by)+1)) else []

def stage_level(stage,c):
    meta=read_json(stage/'symmetry_stage_meta.json')
    if c.get('cross_V_continuation'):return 'cross_V_continuation'
    if c.get('level'):return c['level']
    if meta.get('level') and meta['level']!='sector_search_final':return meta['level']
    parent=stage.parent.name if stage.name=='state' else stage.name
    if parent.startswith('release'):return 'release'
    if parent.startswith('real_'):return 'time_reversal'
    if parent.startswith('complex_'):return 'sector_vap'
    p=c.get('projection')
    if not p or p.get('q') is None:return 'raw'
    if p.get('time_reversal'):return 'time_reversal'
    return 'sector_vap'

def step_key(r):
    return (r.get('stage') or r.get('phase') or '',int(r['samples']),r.get('control') or '')

def overlap_count(c,level):
    k='raw_overlap_steps' if level=='raw' else 'projected_overlap_steps'
    if c.get(k) is not None:return int(c[k])
    vap=c.get('vap') or {}
    frac=numeric(vap.get('overlap_fraction'))
    steps=numeric(c.get('steps'))
    return int(frac*steps) if level!='raw' and frac is not None and frac>0 and steps is not None else None

def future_key(i,c,level,latest):
    # i is zero based; phase_switches are zero-based step boundaries.
    raw=c.get('raw_schedule') if level=='raw' else None
    if raw:
        names=raw.get('phase_names',[]);samples=raw.get('phase_samples',[])
        n=sum(i>=j for j in raw.get('phase_switches',[]))
        if n>=len(names) or n>=len(samples):return None
        phase=names[n];num=int(samples[n])
    else:phase,num=latest[:2]
    overlap=overlap_count(c,level)
    if overlap is not None:control='overlap' if i<int(overlap) else 'energy'
    else:control=latest[2]
    return (phase,num,control)

def summarize_stage(stage,c,rows,last):
    level=stage_level(stage,c);p=c.get('projection') or {};planned=c.get('steps')
    try:planned=int(planned)
    except (TypeError,ValueError):planned=None
    done=len(rows);remaining=max(0,planned-done) if planned is not None else None
    overrun=planned is not None and done>planned
    groups=defaultdict(list);rows=[dict(x) for x in rows]
    overlap=overlap_count(c,level);configured=(c.get('vap') or {}).get('control')
    for x in rows:
        if not x.get('control'):
            if overlap is not None:x['control']='overlap' if x['step']<=overlap else 'energy'
            elif configured:x['control']=configured
        groups[step_key(x)].append(x)
    # Allow the same sample count/readout control across an unseen LR phase,
    # but never borrow from a different sample count or a stronger/weaker gate.
    rates={k:statistics.median(x['total_seconds'] for x in rr[-last:]) for k,rr in groups.items()}
    fallback=defaultdict(list)
    for k,rr in groups.items():fallback[(k[1],k[2])].extend(rr)
    latest=step_key(rows[-1]);estimate=0.;unknown=0
    if remaining is not None:
        for i in range(done,planned):
            k=future_key(i,c,level,latest)
            if k in rates:estimate+=rates[k]
            elif k is not None and (k[1],k[2]) in fallback:
                rr=sorted(fallback[(k[1],k[2])],key=lambda x:x['step'])
                estimate+=statistics.median(x['total_seconds'] for x in rr[-last:])
            else:unknown+=1
    else:estimate=None;unknown=None
    rec=dict(run_dir=str(stage),ansatz=c.get('ansatz'),seed=c.get('seed'),V=c.get('V'),Ns=c.get('Ns'),Nf=c.get('Nf'),
             level=level,projector=p.get('point'),chart=bool(c.get('restricted_chart') or c.get('restricted_periodic72')),
             planned_steps=planned,done_steps=done,remaining_steps=remaining,latest_samples=latest[1],latest_phase=latest[0],
             latest_control=latest[2],median_latest_step_s=rates[latest],training_seconds=math.fsum(x['total_seconds'] for x in rows),
             estimated_known_remaining_s=estimate,unknown_remaining_steps=unknown,
             estimated_remaining_s=estimate if unknown==0 else None,
             status='trace_exceeds_plan' if overrun else 'complete_training' if remaining==0 else 'in_progress_or_interrupted',
             **{k:c.get(k) for k in MODEL_KEYS})
    phases=[]
    for k,rr in groups.items():
        total=math.fsum(x['total_seconds'] for x in rr)
        rec2=dict(run_dir=str(stage),ansatz=c.get('ansatz'),seed=c.get('seed'),V=c.get('V'),level=level,
            phase=k[0],samples=k[1],control=k[2],observed_steps=len(rr),training_seconds=total,median_step_s=rates[k])
        for part in PARTS:
            values=[numeric(x.get(part+'_seconds')) for x in rr]
            rec2[part+'_pct']=None if any(v is None for v in values) else 100*math.fsum(values)/total
        phases.append(rec2)
    return rec,phases

def write_csv(path,rows,fields=None):
    if fields is None:fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(path)

def aggregate_seed_v(rows):
    """Sum committed training work; concurrent branches are not wall time."""
    keys=('ansatz','seed','V','Ns','Nf',*MODEL_KEYS)
    grouped=defaultdict(list)
    for r in rows:grouped[tuple(r.get(k) for k in keys)].append(r)
    result=[]
    for identity,rr in grouped.items():
        known=[r['estimated_known_remaining_s'] for r in rr if r['estimated_known_remaining_s'] is not None]
        unknown=[r['unknown_remaining_steps'] for r in rr]
        complete=all(r['estimated_remaining_s'] is not None for r in rr)
        result.append(dict(zip(keys,identity),initialized_stages=len(rr),complete_training_stages=sum(r['status']=='complete_training' for r in rr),
          committed_steps=sum(r['done_steps'] for r in rr),sum_training_seconds=math.fsum(r['training_seconds'] for r in rr),
          sum_known_remaining_training_seconds=math.fsum(known),unknown_remaining_steps=sum(unknown) if all(x is not None for x in unknown) else None,
          sum_estimated_remaining_training_seconds=math.fsum(r['estimated_remaining_s'] for r in rr) if complete else None,
          scope='Sum of initialized stage timers only; not total job elapsed, queue, future sectors or validation.'))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--last',type=int,default=10,help='median of last N matching steps')
    a=p.parse_args();root=a.root.resolve()
    if not root.is_dir() or a.last<1:p.error('Need existing result root and positive --last')
    dest=(a.output or root/'scan').resolve();dest.mkdir(parents=True,exist_ok=True)
    groups={}
    for f in sorted(root.rglob('trace.csv')):
        stage,c=locate_stage(f,root)
        if stage is None:continue
        rows=trace_steps(f)
        if rows and (stage not in groups or len(rows)>len(groups[stage][1])):
            groups[stage]=(c,rows)
    output=[];phases=[]
    for stage,(c,rows) in groups.items():
        rec,pp=summarize_stage(stage,c,rows,a.last);output.append(rec);phases.extend(pp)
    write_csv(dest/'runtime_by_stage.csv',output,FIELDS)
    if phases:write_csv(dest/'runtime_by_phase.csv',phases)
    if output:write_csv(dest/'runtime_by_seed_V.csv',aggregate_seed_v(output))
    print(f'{len(output)} initialized timed stages; estimates cover training only, not future stages or queue.')
    return output
if __name__=='__main__':main()
