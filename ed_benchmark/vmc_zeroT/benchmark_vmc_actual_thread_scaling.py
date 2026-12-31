#!/usr/bin/env python3
"""Complete frozen-source VAP/SR step timing across CPU allocations.
Same physical sector, theta, random stream, sample budget. Reports measured
process CPU work and wall separately, not HPC queue or throughput estimates.
"""
import argparse,json,time,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from remeasure_vmc_competitors import source,prepare,read
from fullpf_symmetry import projectors

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--max-mib',type=int,default=8192);p.add_argument('--sr-scratch-dir',type=Path);p.add_argument('--parameter-row-rank',type=int,default=0);p.add_argument('--samples',type=int,default=8192);p.add_argument('--chains',type=int,default=32);p.add_argument('--micro',type=int,default=124);p.add_argument('--threads',nargs='+',type=int,default=[2,1,3]);p.add_argument('--burn',type=int,default=6);p.add_argument('--mode',choices=['raw','projected'],default='projected');p.add_argument('--momentum',help='Explicit benchmark-only projector on the same frozen theta');p.add_argument('--point',default='none');p.add_argument('--real-tr',action='store_true');p.add_argument('--tr-phase',type=float,default=0.)
 a=p.parse_args();rep=read(a.source/'summary.json');cfg=read(a.source/'config.json');c=source(dict(run_dir=str(a.source),V=rep['V'],E_per_site=rep['E_per_site']))
 results=[];reference=None;V=c['model']['V']
 for threads in a.threads:
    t,theta,sec,phys=prepare(c,threads);chart=None;u=theta
    if a.mode=='raw':sec=projectors(t.g,'off','none')
    override=None if a.momentum is None else projectors(t.g,a.momentum,a.point,a.real_tr,a.tr_phase)
    if override is not None:
        if a.mode!='projected':raise ValueError('Explicit benchmark sector requires projected mode')
        sec=override
    if t.ansatz=='slater':
        import run_slater_symmetry_vscan as d
        from slater_periodic_chart import Chart
        if c['restricted_chart']:
            chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']);u=chart.restrict(theta)
            if override is not None:sec=chart.quotient(override)
        opts=d.parser().parse_args(['--chains',str(a.chains),'--threads',str(threads),'--sr-blas-threads',str(threads),
            '--micro',str(a.micro),'--raw-burn','0','--balanced-probability','0','--samples',str(a.samples),
            '--sr-parameter-row-rank',str(a.parameter_row_rank),'--max-mib',str(a.max_mib)])
        warm=d.chain(t,sec,opts,17,0);d.step(t,u.copy(),warm,V,opts,a.chains*2,opts.lr,opts.shift,2,chart)
        chain=d.chain(t,sec,opts,2026,0)
        st,ct=time.perf_counter(),time.process_time()
        result,row=d.step(t,u.copy(),chain,V,opts,a.samples,opts.lr,opts.shift,a.burn,chart)
    else:
        from run_fullpf_vap import step,sampler
        from fullpf_periodic_projection import periodic_trial,restrict,quotient
        if c['restricted_periodic72']:
            chart=periodic_trial(t,cfg);u=restrict(t,chart,theta)
            if override is not None:sec=quotient(chart,override)
        opts=SimpleNamespace(seed=2026,chains=a.chains,micro=a.micro,samples=a.samples,batch=64,max_mib=a.max_mib,
             probes=0,full_from=0,thin=1,burn=a.burn,global_probability=.01,balanced_probability=.4,raw_burn=0,
             correction_span=1,sr_blas_threads=threads,sr_scratch_dir=a.sr_scratch_dir,shift=.05,lr=.01,max_norm=.25,radius=.1,
             max_backtracks=5,min_ess=.6,control='energy',cg_tol=1e-6,cg_maxiter=100,dual_rows=2048,sr_precondition_rank=64,
             global_filter=False,local_filter=False,sr_parameter_row_rank=a.parameter_row_rank)
        warm=SimpleNamespace(**dict(vars(opts),samples=2*a.chains));step(t,u.copy(),sampler(t,sec,warm,17),V,warm,2,1,restriction=chart)
        chain=sampler(t,sec,opts,2)
        st,ct=time.perf_counter(),time.process_time()
        result,row=step(t,u.copy(),chain,V,opts,a.burn,1,restriction=chart)
    cpu=time.process_time()-ct;wall=time.perf_counter()-st
    if reference is None:
        reference=(chain.occ.copy(),result.copy(),float(row['E_per_site']))
    else:
        np.testing.assert_array_equal(reference[0],chain.occ)
        np.testing.assert_allclose(row['E_per_site'],reference[2],rtol=1e-10,atol=1e-11)
    rel=float(np.linalg.norm(reference[1]-result)/max(np.linalg.norm(reference[1]),1e-300))
    d=dict(row,Ns=t.g.Ns,Nf=t.nf,ansatz=t.ansatz,mode=a.mode,samples=a.samples,chains=a.chains,micro=a.micro,
        threads=threads,images=len(sec.coeff),physical_projection=phys if override is None else override.description(),cpu_seconds=cpu,wall_seconds=wall,endpoint_sha256=hashlib.sha256(chain.occ.tobytes()).hexdigest(),
        relative_theta_difference=rel)
    results.append(d);print(json.dumps(d,default=lambda x:x.item()),flush=True)
    a.output.write_text(json.dumps(results,indent=2,default=lambda x:x.item())+'\n')
if __name__=='__main__':main()
