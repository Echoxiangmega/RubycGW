#!/usr/bin/env python3
"""All-sector PAV shortlist sensitivity to screen sample count on a frozen raw determinant.

A fixed finite PAV shortlist is not a variational lower bound on missing
sectors. The targeted random sector is never removed from production VAP.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare,read
from fullpf_sector_search import enumerate_sectors,select_shortlist
from slater_projected import SlaterSampler,screen
from slater_periodic_chart import Chart

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,nargs='+',default=[1024,2048,4096]);p.add_argument('--seeds',type=int,nargs='+',default=[2026,2027])
    p.add_argument('--chains',type=int,default=32);p.add_argument('--micro',type=int,default=124);p.add_argument('--threads',type=int,default=1)
    p.add_argument('--burn',type=int,default=32);p.add_argument('--thin',type=int,default=1);p.add_argument('--gauge-sectors',action='store_true')
    a=p.parse_args()
    if any(n%a.chains or n<4*a.chains for n in a.samples):p.error('Use complete chain frames')
    cfg=read(a.source/'config.json');rp=read(a.source/'summary.json');c=source(dict(run_dir=str(a.source),V=rp['V'],E_per_site=rp['E_per_site']))
    if c['ansatz']!='slater' or c['projection'] is not None:p.error('Need a native raw Slater checkpoint')
    t,u,raw,_=prepare(c,a.threads);chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']) if c['restricted_chart'] else None
    rows=enumerate_sectors(t.g,a.gauge_sectors,t.nf);out=[]
    for seed in a.seeds:
        for n in a.samples:
            start,tc=time.perf_counter(),time.process_time()
            data=screen(t,u,rows,c['model']['V'],n,SlaterSampler(t,raw,seed,a.chains,a.micro),a.burn,a.thin,chart)
            sec=data['sectors'];short=select_shortlist(sec,2)
            fields=('id','momentum','point','weight','weight_error','pav_E_per_site','pav_E_per_site_error','selection_reason','tr_partner')
            result=dict(source=str(a.source),seed=c['seed'],Ns=t.g.Ns,Nf=t.nf,V=c['model']['V'],rng_seed=seed,samples=n,
                        wall=time.perf_counter()-start,cpu=time.process_time()-tc,screened=len(sec),
                        resolved_weight=sum(z.get('status')=='resolved' for z in sec),
                        selected=[{k:z.get(k) for k in fields} for z in short],
                        total_weight_error=data.get('weight_completeness_max'),all_sectors=[{k:z.get(k) for k in fields} for z in sec])
            out.append(result);print(json.dumps({k:v for k,v in result.items() if k!='all_sectors'}),flush=True)
            a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
