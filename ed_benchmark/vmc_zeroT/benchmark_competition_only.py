#!/usr/bin/env python3
"""Matched projected fixed sample comparison for competition-only LC/CO/CDW.
Complete physical projector, exact coherent operator products and frozen
normalization are unchanged. The fast path deliberately omits unrelated
orbital-pseudospin transitions, bond maps and plots."""
import argparse,json,time
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare
from slater_correlations import embedded,measure
from slater_projected import SlaterSampler,screen
from fullpf_projected_correlations import measure_correlations
from fullpf_projected_sampler import ProjectedSampler,image_logs
from fullpf_sector_search import enumerate_sectors,select_shortlist
from fullpf_symmetry import projectors
from slater_periodic_chart import Chart

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=512);p.add_argument('--chains',type=int,default=16)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--micro',type=int,default=124)
    p.add_argument('--ansatz',nargs='+',choices=('slater','pfaffian'),default=['slater','pfaffian'])
    p.add_argument('--repeats',type=int,default=2);p.add_argument('--project-raw',action='store_true')
    p.add_argument('--screen-samples',type=int,default=1024)
    a=p.parse_args()
    if a.samples%a.chains or a.samples<4*a.chains:p.error('Use complete frames >=4')
    rep=json.loads((a.source/'summary.json').read_text());cfg=json.loads((a.source/'config.json').read_text())
    c=source(dict(run_dir=str(a.source),V=rep['V'],E_per_site=rep['E_per_site']))
    t,u,sec,physical=prepare(c,a.threads);V=c['model']['V']
    if c['ansatz']=='pfaffian' and 'slater' in a.ansatz:p.error('Cannot turn arbitrary PF into determinant')
    chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']) if c['restricted_chart'] else None
    subgroup=None
    if a.project_raw:
        if c['ansatz']!='slater' or physical['q'] is not None:p.error('project-raw expects raw Slater')
        rows=screen(t,u,enumerate_sectors(t.g),V,a.screen_samples,
          SlaterSampler(t,sec,311,a.chains,55),8,1,chart)
        choice=select_shortlist(rows['sectors'],1)[0]
        psec=projectors(t.g,choice['momentum'],choice['point'])
        physical=psec.description();sec=psec if chart is None else chart.quotient(psec)
    elif physical['q'] is None:
        if chart is not None:subgroup=chart.maps
        elif c['restricted_periodic72']:
            from fullpf_periodic_projection import periodic_trial,supercell_maps
            subgroup=supercell_maps(periodic_trial(t,cfg))
    if c['ansatz']=='slater':
        sampler=SlaterSampler(t,sec,2026,a.chains,a.micro)
        x,ll,_=sampler.draw(u,a.samples,8,1)
        pf,phi=embedded(t,u);pf.pf_threads=a.threads
        lp=image_logs(pf.prepare(phi),sec,x)
    else:
        sampler=ProjectedSampler(t,sec,2026,a.chains,a.micro,False,.01,.4,0,1)
        x,lp,_=sampler.draw(u,a.samples,8,1);pf,phi=t,u
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=True);records=[]
    for kind in a.ansatz:
        model,theta,logs=(t,u,ll) if kind=='slater' else (pf,phi,lp)
        def measure_fn(dest,fast,xv,lv,chains):
            dest.mkdir(exist_ok=False)
            return (measure(model,theta,xv,lv,sec,dest,chains,'native',subgroup,competition_only=fast)
                    if kind=='slater' else measure_correlations(model,theta,xv,lv,sec,dest,chains,probes=0,subgroup=subgroup,competition_only=fast))
        # Warm both kernels on complete frames, outside timing.
        for fast in (False,True):
            measure_fn(root/f'warm_{kind}_{fast}',fast,x[:4*a.chains],logs[:4*a.chains],a.chains)
        for repeat in range(a.repeats):
            results={}
            for fast in ((False,True) if repeat%2==0 else (True,False)):
                dest=root/f'{kind}_{repeat}_{fast}'
                start,cpu=time.perf_counter(),time.process_time()
                obs=measure_fn(dest,fast,x,logs,a.chains)
                row=dict(Ns=model.g.Ns,Nf=model.nf,V=V,seed=c['seed'],ansatz=kind,
                         physical_projection=physical,images=len(sec.coeff),samples=a.samples,chains=a.chains,
                         threads=a.threads,repeat=repeat,fast=fast,wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu)
                results[fast]=(obs,row,dest);records.append(row);print(json.dumps(row),flush=True)
            aobs,ar,adir=results[False];bobs,br,bdir=results[True]
            worst=0.
            for k,v in aobs.items():
                if k.startswith(('competition_','S_LC_','J_same_','J_opposite_','CO_ps_')):
                    assert k in bobs,k
                    if v is None:assert bobs[k] is None
                    elif isinstance(v,(str,bool)):assert bobs[k]==v,k
                    else:
                        np.testing.assert_allclose(v,bobs[k],rtol=2e-8,atol=1e-9,err_msg=k)
                        worst=max(worst,float(np.max(abs(np.asarray(v)-np.asarray(bobs[k])))))
            with np.load(adir/'correlations.npz') as x0,np.load(bdir/'correlations.npz') as x1:
                for k in ('density','nn','triangle_current_mean','triangle_current_second'):
                    np.testing.assert_allclose(x0[k],x1[k],rtol=1e-8,atol=1e-10)
            summary=dict(ansatz=kind,repeat=repeat,max_common_field_abs_difference=worst,
                         wall_speedup=ar['wall_seconds']/br['wall_seconds'],cpu_speedup=ar['cpu_seconds']/br['cpu_seconds'])
            records.append(summary);print(json.dumps(summary),flush=True)
            (root/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
