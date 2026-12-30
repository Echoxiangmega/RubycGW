#!/usr/bin/env python3
"""Reproduce precise kernel comparison with independently supplied old
full PF/Slater modules, latest full path, and LC-only path on one exact pool.
No plotting, training, or altered physical projector."""
import argparse,time,json,importlib.util,sys
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare
from slater_correlations import embedded
from slater_projected import SlaterSampler,screen
from fullpf_projected_sampler import image_logs
from fullpf_projected_correlations import plans,_corr_kernel
from slater_correlations_native import _corr
from fullpf_kernels import parameters
from fullpf_sector_search import enumerate_sectors,select_shortlist
from fullpf_symmetry import projectors
from unrestricted_observables import OrderAccumulator
from slater_periodic_chart import Chart

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('--baseline-pf',type=Path,required=True)
    p.add_argument('--baseline-slater',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=256);p.add_argument('--chains',type=int,default=8)
    p.add_argument('--micro',type=int,default=124);p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--project-raw',action='store_true');p.add_argument('--screen-samples',type=int,default=1024);p.add_argument('--no-subgroup',action='store_true',help='Benchmark the full raw Gram without an available exact subgroup reduction')
    a=p.parse_args()
    if a.samples%a.chains or a.screen_samples%a.chains:p.error('Complete frames')
    report=json.loads((a.source/'summary.json').read_text());cfg=json.loads((a.source/'config.json').read_text())
    c=source(dict(run_dir=str(a.source),V=report['V'],E_per_site=report['E_per_site']))
    if c['ansatz']!='slater':p.error('Need Slater as shared physical state')
    t,u,sec,physical=prepare(c,1);V=c['model']['V']
    chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']) if c['restricted_chart'] else None
    subgroup=None
    if a.project_raw:
        if physical['q'] is not None:p.error('project-raw expects raw Slater')
        rs=screen(t,u,enumerate_sectors(t.g),V,a.screen_samples,SlaterSampler(t,sec,311,a.chains,55),8,1,chart)
        best=select_shortlist(rs['sectors'],1)[0]
        ps=projectors(t.g,best['momentum'],best['point'])
        physical=ps.description();sec=ps if chart is None else chart.quotient(ps)
    elif physical['q'] is None and chart is not None and not a.no_subgroup:subgroup=chart.maps
    x,ll,_=SlaterSampler(t,sec,2026,a.chains,a.micro).draw(u,a.samples,8,1)
    pf,phi=embedded(t,u);lp=image_logs(pf.prepare(phi),sec,x)
    baseline={'slater':load(a.baseline_slater,'old_slater_corr')._corr,
              'pfaffian':load(a.baseline_pf,'old_pf_corr')._corr_kernel}
    current={'slater':_corr,'pfaffian':_corr_kernel}
    rows=[]
    for kind,model,theta,logs in (('slater',t,u,ll),('pfaffian',pf,phi,lp)):
        prep=model.prepare(theta);s=parameters(prep)
        _,first,ids,count=np.unique(x,axis=0,return_index=True,return_inverse=True,return_counts=True)
        ids=ids.reshape(-1)
        if np.array_equal(logs,logs[first][ids]):xx=x[first];lv=logs[first];weights=count/len(x)
        else:xx=x;lv=logs;weights=np.ones(len(x))/len(x)
        sites,op,anchors,_=plans(model,OrderAccumulator(model,np.ones(len(x))/len(x)),sec.q is not None,subgroup)
        edges=np.asarray([(e.i,e.j) for e in model.g.edges],np.int64);empty=np.empty((0,2),np.int64)
        def run(method,xx,lv,w):
            fast=method=='fast';kernel=baseline[kind] if method=='old' else current[kind]
            args=(s,xx,lv,sec.inverse,sec.coeff,sec.real,prep.jconstant,sites,op,anchors,empty if fast else edges,w)
            if kind=='pfaffian':
                args+= (0,np.zeros(len(xx)),None,None)
            return kernel(*args,True) if fast else kernel(*args)
        # Exclude compile/warmup, including both specializations.
        for method in ('old','new','fast'):run(method,xx[:2],lv[:2],np.ones(min(2,len(xx)))/min(2,len(xx)))
        for r in range(a.repeats):
            out={};timing={}
            for method in (('old','new','fast') if r%2==0 else ('fast','new','old')):
                start,cpu=time.perf_counter(),time.thread_time()
                out[method]=run(method,xx,lv,weights);timing[method]=time.thread_time()-cpu
                rec=dict(ansatz=kind,Ns=t.g.Ns,Nf=t.nf,V=V,seed=c['seed'],images=len(sec.coeff),
                    physical_projection=physical,anchors=len(anchors),samples=a.samples,unique=len(xx),repeat=r,
                    method=method,wall_seconds=time.perf_counter()-start,cpu_seconds=timing[method])
                rows.append(rec);print(json.dumps(rec),flush=True)
            for x0,x1 in zip(out['old'],out['new']):np.testing.assert_allclose(x0,x1,rtol=1e-11,atol=1e-11)
            a0,_,a2,a3=out['new'];b0,_,b2,b3=out['fast']
            np.testing.assert_allclose(a0[:,:,0],b0[:,:,0],rtol=1e-9,atol=1e-10)
            np.testing.assert_allclose(a2[:,0,:,0],b2[:,0,:,0],rtol=1e-9,atol=1e-10)
            np.testing.assert_allclose(a3,b3,rtol=1e-9,atol=1e-10)
            rec=dict(ansatz=kind,repeat=r,full_regression_speedup=timing['old']/timing['new'],
                competition_speedup=timing['new']/timing['fast'],max_LC_gram_error=float(np.max(abs(a2[:,0,:,0]-b2[:,0,:,0]))))
            rows.append(rec);print(json.dumps(rec),flush=True)
            a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
