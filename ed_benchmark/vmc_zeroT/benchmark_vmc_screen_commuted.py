#!/usr/bin/env python3
"""Matched raw chain sector screen: direct projected H vs commuted H with nodes."""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from remeasure_vmc_competitors import source,prepare,read
from slater_periodic_chart import Chart
from slater_projected import SlaterSampler,screen
from vmc_screen_commuted import screen_commuted
from fullpf_sector_search import enumerate_sectors,select_shortlist,overlap_screen
from fullpf_symmetry import projectors
from fullpf_periodic_projection import periodic_trial
import run_fullpf_vap as vap
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--samples',type=int,default=2048);p.add_argument('--threads',type=int,default=1);p.add_argument('--seed',type=int,default=2026);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
rep=read(a.source/'summary.json');cfg=read(a.source/'config.json');c=source(dict(run_dir=str(a.source),V=rep['V'],E_per_site=rep['E_per_site']))
t,u,_,physical=prepare(c,a.threads);raw=projectors(t.g,'off','none');pf=c['ansatz']=='pfaffian'
chart=periodic_trial(t,cfg) if c['restricted_periodic72'] else Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']) if c['restricted_chart'] else None
rows=enumerate_sectors(t.g,True,t.nf);V=c['model']['V']
params=dict(seed=a.seed,chains=32,threads=a.threads,micro=124,global_probability=.01,balanced_probability=.4 if pf else 0.,raw_burn=0,correction_span=1,eval_burn=16,eval_thin=1,batch=64)
def chain(burn=16):return vap.sampler(t,raw,SimpleNamespace(**params),0) if pf else SlaterSampler(t,raw,a.seed,32,124)
def direct(n,burn=16):
    if pf:return overlap_screen(t,u,cfg,rows,dict(params,eval_burn=burn),n,a.seed)
    return screen(t,u,rows,V,n,chain(),burn,1,chart)
def commute(n,burn=16):return screen_commuted(t,u,rows,V,n,chain(),burn,1,chart)
direct(64,1);commute(64,1)
out=[]
for fn in [direct,commute]:
    st,cpu=time.perf_counter(),time.process_time()
    d=fn(a.samples)
    d.update(wall=time.perf_counter()-st,cpu=time.process_time()-cpu,shortlist=[(q['momentum'],q['point']) for q in select_shortlist(d['sectors'],2)])
    out.append(d);a.output.write_text(json.dumps(out,indent=2,default=lambda v:v.item())+'\n')
    print(fn.__name__,d['wall'],d['cpu'],d['shortlist'],flush=True)
