#!/usr/bin/env python3
"""Exact LC opposite Q=0 two-current intertriangle and fixed-mode CO/CDW
mixing per wall-second for a frozen projected raw Slater wavefunction.
The PF embedding is the same initial physical state. No optimization or SC.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare
from slater_correlations import embedded,measure
from slater_projected import SlaterSampler,screen
from fullpf_projected_sampler import ProjectedSampler
from fullpf_projected_correlations import measure_correlations
from fullpf_sector_search import enumerate_sectors,select_shortlist
from fullpf_symmetry import projectors
from slater_periodic_chart import Chart

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=2048);p.add_argument('--chains',type=int,default=32)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--screen-samples',type=int,default=1024)
    p.add_argument('--burn',type=int,default=32);p.add_argument('--burn-hops',type=int,help='Match approximate total raw warmup hops across sweep sizes');p.add_argument('--settings',nargs='+',default=['124:1:1','248:1:1'])
    p.add_argument('--ansatz',nargs='+',choices=('slater','pfaffian'),default=['slater','pfaffian'])
    p.add_argument('--competition-only',action='store_true')
    a=p.parse_args()
    if a.samples%a.chains or a.screen_samples%a.chains or min(a.samples,a.screen_samples)<4*a.chains or (a.burn_hops is not None and a.burn_hops<0):p.error('Invalid frame budget')
    settings=[tuple(map(int,x.split(':'))) for x in a.settings]
    if any(len(x)!=3 or min(x)<1 for x in settings):p.error('Use micro:thin:span')
    report=json.loads((a.source/'summary.json').read_text());cfg=json.loads((a.source/'config.json').read_text())
    c=source(dict(run_dir=str(a.source),V=report['V'],E_per_site=report['E_per_site']))
    if c['ansatz']!='slater':p.error('Need a completed raw or projected Slater checkpoint')
    t,u,raw,description=prepare(c,a.threads);V=c['model']['V']
    chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']) if c['restricted_chart'] else None
    if c['projection'] is None:
        results=screen(t,u,enumerate_sectors(t.g),V,a.screen_samples,SlaterSampler(t,raw,311,a.chains,55),8,1,chart)
        choice=select_shortlist(results['sectors'],1)[0]
        physical=projectors(t.g,choice['momentum'],choice['point'])
        sec=physical if chart is None else chart.quotient(physical)
        description=physical.description();weight=choice['weight']
    else:
        sec=raw;weight=None
    pf,phi=embedded(t,u);pf.pf_threads=a.threads
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=True);rows=[]
    for ansatz in a.ansatz:
        model,theta=(t,u) if ansatz=='slater' else (pf,phi)
        for micro,thin,span in settings:
            dest=root/f'{ansatz}_s{micro}_t{thin}_c{span}';dest.mkdir(exist_ok=False)
            sampler=SlaterSampler(model,sec,2026,a.chains,micro,.01,span,0) if ansatz=='slater' else ProjectedSampler(model,sec,2026,a.chains,micro,False,.01,.4,0,span)
            burn=a.burn if a.burn_hops is None else (a.burn_hops+micro-1)//micro
            start=time.perf_counter();x,logs,stats=sampler.draw(theta,a.samples,burn,thin);sampled=time.perf_counter()
            obs=measure(model,theta,x,logs,sec,dest,a.chains,'native',competition_only=a.competition_only) if ansatz=='slater' else measure_correlations(model,theta,x,logs,sec,dest,a.chains,probes=0,competition_only=a.competition_only)
            elapsed=time.perf_counter()-start
            row=dict(ansatz=ansatz,seed=c['seed'],Ns=model.g.Ns,Nf=model.nf,V=V,
                physical_projection=description,computed_images=len(sec.coeff),screen_weight=weight,
                micro=micro,thin=thin,span=span,burn=burn,burn_hops=burn*micro,samples=a.samples,chains=a.chains,threads=a.threads,
                sampling_seconds=sampled-start,total_seconds=elapsed,competition_only=a.competition_only,**stats)
            for k in ('LC_opposite_intertriangle_gamma','CO_full_intertriangle_qmax','CDW_full_intertriangle_qmax'):
                key='competition_'+k
                if key+'_ess' not in obs:raise RuntimeError('Missing exact order mixing diagnostics: '+key)
                row[k]=dict(value=obs[key],ess=obs[key+'_ess'],rhat=obs[key+'_rhat'],
                       ess_per_second=None if obs[key+'_ess'] is None else obs[key+'_ess']/elapsed)
            rows.append(row);print(json.dumps(row,default=lambda v:v.item()),flush=True)
            (root/'summary.json').write_text(json.dumps(rows,indent=2,default=lambda v:v.item())+'\n')
if __name__=='__main__':main()
