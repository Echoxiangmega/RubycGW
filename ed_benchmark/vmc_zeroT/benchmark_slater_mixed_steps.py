#!/usr/bin/env python3
"""Paired production Slater SR replay from the exact same saved checkpoint.

The parameter chart, physical projection, chain states and sampled budget
are matched. The mixed path verifies the original FP64 residual before
acceptance. The next optimization step need not be bitwise identical.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import run_slater_symmetry_vscan as d
from remeasure_vmc_competitors import source,prepare,momentum_label
from slater_periodic_chart import Chart
from slater_projected import screen,SlaterSampler
from fullpf_sector_search import enumerate_sectors,select_shortlist
from fullpf_symmetry import projectors

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=8192);p.add_argument('--chains',type=int,default=32)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--micro',type=int,default=124)
    p.add_argument('--mixed-iterations',type=int,default=300);p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--phase',choices=('raw','projected','release'),default='raw')
    p.add_argument('--screen-samples',type=int,default=1024)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not 0<a.mixed_iterations<=300 or a.samples%a.chains:p.error('Invalid sample budget')
    rep=json.loads((a.source/'summary.json').read_text());cfg=json.loads((a.source/'config.json').read_text())
    c=source(dict(run_dir=str(a.source),V=rep['V'],E_per_site=rep['E_per_site']))
    assert c['ansatz']=='slater'
    t,u,sec,physical=prepare(c,a.threads);V=c['model']['V']
    chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']) if c['restricted_chart'] else None
    if a.phase!='raw' and physical['q'] is None:
        rows=screen(t,u,enumerate_sectors(t.g),V,a.screen_samples,
                    SlaterSampler(t,sec,311,a.chains,55),8,1,chart)
        choice=select_shortlist(rows['sectors'],1)[0]
        sec=projectors(t.g,choice['momentum'],choice['point'])
        physical=sec.description()
        if a.phase=='projected' and chart is not None:sec=chart.quotient(sec)
    if a.phase=='release':
        # Unrestricted test at exactly the restricted checkpoint; it is not
        # assumed to represent a fully optimized released state.
        if c['restricted_chart'] and physical['q'] is not None:
            sec=projectors(t.g,momentum_label(t.g,physical['q']),physical['point'],physical['time_reversal'],physical['phase'])
        chart=None
    theta=u if chart is None else chart.restrict(u)
    o=d.parser().parse_args(['--chains',str(a.chains),'--threads',str(a.threads),
         '--sr-blas-threads',str(a.threads),'--micro',str(a.micro),'--raw-burn','0'])
    warm=d.chain(t,sec,o,2026,0)
    d.step(t,theta.copy(),warm,V,o,2*a.chains,o.lr,o.shift,1,chart)
    records=[]
    for rep in range(a.repeats):
        out={}
        for n in ((0,a.mixed_iterations) if rep%2==0 else (a.mixed_iterations,0)):
            o.sr_mixed_iterations=n;ch=d.chain(t,sec,o,2026+rep,0)
            st,cpu=time.perf_counter(),time.process_time()
            v,row=d.step(t,theta.copy(),ch,V,o,a.samples,o.lr,o.shift,6,chart)
            row.update(Ns=t.g.Ns,Nf=t.nf,V=V,seed=c['seed'],physical_projection=physical,
                       phase=a.phase,images=len(sec.coeff),parameters=len(theta),repeat=rep,
                       mixed_requested=n,wall_seconds=time.perf_counter()-st,cpu_seconds=time.process_time()-cpu,
                       endpoint_sha256=hashlib.sha256(ch.occ.tobytes()).hexdigest())
            out[n]=(v,row);records.append(row);print(json.dumps(row,default=lambda v:v.item()),flush=True)
        x,r=out[0];y,s=out[a.mixed_iterations]
        assert r['endpoint_sha256']==s['endpoint_sha256']
        np.testing.assert_allclose(r['E_per_site'],s['E_per_site'],rtol=1e-12,atol=1e-12)
        summary=dict(repeat=rep,endpoint_exact=True,
            theta_change_relative_difference=float(np.linalg.norm(x-y)/max(np.linalg.norm(x-theta),1e-300)),
            step_speedup=r['wall_seconds']/s['wall_seconds'],sr_speedup=r['sr_seconds']/s['sr_seconds'])
        records.append(summary);print(json.dumps(summary),flush=True)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(records,indent=2,default=lambda v:v.item())+'\n')

if __name__=='__main__':main()
