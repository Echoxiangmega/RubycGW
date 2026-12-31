#!/usr/bin/env python3
"""Exact projected derivative loop: fused vs separate image blocks."""
import argparse,json,time
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare,read
from fullpf_periodic_projection import periodic_trial,restrict,quotient
from fullpf_symmetry import projectors
from fullpf_projected_sampler import ProjectedSampler
from fullpf_projected import evaluate

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=128);p.add_argument('--threads',type=int,default=1);p.add_argument('--repeats',type=int,default=3);p.add_argument('--momentum');p.add_argument('--point');a=p.parse_args()
    cfg=read(a.source/'config.json');r=read(a.source/'summary.json');c=source(dict(run_dir=str(a.source),V=r['V'],E_per_site=r['E_per_site']))
    t,u,sec,physical=prepare(c,a.threads);chart=None
    if c['ansatz']=='slater':
        from slater_correlations import embedded
        t,u=embedded(t,u);t.pf_threads=a.threads;sec=projectors(t.g,a.momentum,a.point)
        if c['restricted_chart']:
            chart=periodic_trial(t,dict(cfg,ansatz='pfaffian',trial_kind='fullpf_only'));restrict(t,chart,u);sec=quotient(chart,sec)
    elif c['restricted_periodic72']:chart=periodic_trial(t,cfg);restrict(t,chart,u)
    t.global_probability=.01;t.balanced_probability=.4
    x,ll,_=ProjectedSampler(t,sec,673,8,124,False,.01,.4,8,1).draw(u,a.samples,8,1)
    def run(fused):return evaluate(t,u,sec,x,ll,c['model']['V'],True,64,8192,restriction=chart,fused_exact=fused)
    aa,bb=run(False),run(True)
    for u0,u1 in zip(aa,bb):np.testing.assert_allclose(u0,u1,rtol=1e-9,atol=1e-9)
    err=[float(np.max(abs(u0-u1))) for u0,u1 in zip(aa,bb)]
    wall=[[],[]];cpu=[[],[]]
    for i in range(a.repeats):
        for k in np.roll(np.arange(2),i):
            st,tc=time.perf_counter(),time.process_time();run(bool(k));wall[k].append(time.perf_counter()-st);cpu[k].append(time.process_time()-tc)
    result=dict(Ns=t.g.Ns,images=len(sec.coeff),samples=a.samples,max_abs_error=err,wall=wall,cpu=cpu,wall_speedup=np.median(wall[0])/np.median(wall[1]),cpu_speedup=np.median(cpu[0])/np.median(cpu[1]))
    print(json.dumps(result),flush=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
