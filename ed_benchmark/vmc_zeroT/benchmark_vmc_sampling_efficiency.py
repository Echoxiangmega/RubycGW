#!/usr/bin/env python3
"""Measure fixed-state MCMC efficiency vs sweep/thin/correction span.
Same physical Slater amplitude can be sampled with native Slater or exact
PF embedding. Energy and diagonal CO/CDW mixing diagnostics only; they
do not certify mixing of the loop-current square or ground-state order.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from slater_correlations import embedded
from slater_projected import SlaterSampler,evaluate as sl_eval,screen
from fullpf_projected_sampler import ProjectedSampler
from fullpf_projected import evaluate as pf_eval,ProjectedPool
from fullpf_symmetry import projectors
from fullpf_sector_search import enumerate_sectors,select_shortlist
from fullpf_stats import energy_diagnostics
from remeasure_vmc_competitors import source,prepare
from slater_periodic_chart import Chart

def info(values,chains,elapsed):
    a=np.asarray(values).real
    z=energy_diagnostics(a,chains)
    return dict(mean=float(a.mean()),se=z.get('energy_chain_error'),ess=z.get('energy_ess_estimate'),
                rhat=z.get('energy_split_rhat'),ess_per_second=(None if z.get('energy_ess_estimate') is None else z['energy_ess_estimate']/elapsed))

def diagonal_proxies(occ,ns):
    n=np.zeros((len(occ),ns));n[np.arange(len(n))[:,None],occ]=1.
    tri=n.reshape(len(n),-1,3);nt=tri.shape[1]
    sign=(-1.)**np.arange(nt);u=2*tri[:,:,0]-tri[:,:,1]-tri[:,:,2]
    v=np.sqrt(3.)*(tri[:,:,1]-tri[:,:,2]);charge=tri.sum(2)
    return ((u.mean(1)**2+v.mean(1)**2),((u@sign/nt)**2+(v@sign/nt)**2),((charge@sign/nt)**2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=4096);p.add_argument('--screen-samples',type=int,default=1024)
    p.add_argument('--chains',type=int,default=32);p.add_argument('--threads',type=int,default=3)
    p.add_argument('--burn',type=int,default=16);p.add_argument('--settings',nargs='+',default=['55:1:1','124:1:1','31:1:1','55:2:1','55:2:2'])
    p.add_argument('--modes',nargs='+',choices=('raw','projected'),default=['raw','projected'])
    p.add_argument('--ansatz',nargs='+',choices=('slater','pfaffian'),default=['slater','pfaffian'])
    p.add_argument('--repeats',type=int,default=2)
    a=p.parse_args()
    settings=[tuple(map(int,s.split(':'))) for s in a.settings]
    if any(len(v)!=3 or min(v)<1 for v in settings) or min(a.samples,a.screen_samples)<4*a.chains or any(n%a.chains for n in (a.samples,a.screen_samples)):p.error('Invalid complete sample frames or micro:thin:span')
    rep=json.loads((a.source/'summary.json').read_text());cfg=json.loads((a.source/'config.json').read_text())
    cand=source(dict(run_dir=str(a.source),V=rep['V'],E_per_site=rep['E_per_site']))
    if cand['ansatz']!='slater' or cand['projection'] is not None:p.error('Provide a completed raw Slater checkpoint')
    t,theta,raw,_=prepare(cand,a.threads);V=cand['model']['V']
    chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']) if cand['restricted_chart'] else None
    physical=None;projected=None;diagnostic=None
    if 'projected' in a.modes:
        c=SlaterSampler(t,raw,311,a.chains,55,raw_burn=0)
        allrows=enumerate_sectors(t.g)
        result=screen(t,theta,allrows,V,a.screen_samples,c,8,1,chart)
        chosen=select_shortlist(result['sectors'],1)[0]
        physical=projectors(t.g,chosen['momentum'],chosen['point'])
        projected=physical if chart is None else chart.quotient(physical)
        diagnostic={k:chosen.get(k) for k in ('momentum','point','weight','weight_error','status','pav_E_per_site','pav_E_per_site_error')}
    pf,phi=embedded(t,theta);pf.pf_threads=a.threads
    records=[]
    def draw(model,u,sec,ansatz,seed,setting,count,burn):
        micro,thin,span=setting
        if ansatz=='slater':c=SlaterSampler(model,sec,seed,a.chains,micro,.01,span,0,0.)
        else:c=ProjectedSampler(model,sec,seed,a.chains,micro,False,.01,.4,0,span)
        return c.draw(u,count,burn,thin)
    for ansatz in a.ansatz:
        model,u,ev=(t,theta,sl_eval) if ansatz=='slater' else (pf,phi,pf_eval)
        for mode in a.modes:
            sec=raw if mode=='raw' else projected
            x,logs,_=draw(model,u,sec,ansatz,123,(55,1,1),a.chains*2,2)
            ev(model,u,sec,x[:4],logs[:4],V)
            for rep_index in range(a.repeats):
                for setting in (settings if rep_index%2==0 else settings[::-1]):
                    start=time.perf_counter()
                    x,logs,stats=draw(model,u,sec,ansatz,2026+rep_index,setting,a.samples,a.burn)
                    sampled=time.perf_counter();pool=ProjectedPool(sec,x,logs)
                    e=ev(model,u,sec,pool.occ,pool.logs,V)[0][pool.index]/model.g.Ns
                    end=time.perf_counter();proxies=diagonal_proxies(x,model.g.Ns);elapsed=end-start
                    record=dict(ansatz=ansatz,seed=cand['seed'],Ns=model.g.Ns,Nf=model.nf,V=V,mode=mode,
                        physical_projection=(raw.description() if mode=='raw' else physical.description()),
                        computed_images=len(sec.coeff),screen=diagnostic,repeat=rep_index,
                        micro=setting[0],thin=setting[1],span=setting[2],samples=a.samples,chains=a.chains,threads=a.threads,
                        sampling_seconds=sampled-start,energy_seconds=end-sampled,total_seconds=elapsed,unique=len(pool.occ),
                        energy=info(e,a.chains,elapsed),CO_even_density_proxy=info(proxies[0],a.chains,elapsed),
                        CO_odd_density_proxy=info(proxies[1],a.chains,elapsed),CDW_odd_density_proxy=info(proxies[2],a.chains,elapsed),**stats)
                    records.append(record);print(json.dumps(record,default=lambda v:v.item()),flush=True)
                    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(records,indent=2,default=lambda v:v.item())+'\n')
if __name__=='__main__':main()
