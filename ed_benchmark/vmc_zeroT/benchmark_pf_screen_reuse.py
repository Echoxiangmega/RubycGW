import os,sys,time,json,argparse
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from types import SimpleNamespace
import run_unrestricted_vmc as r
from run_fullpf_symmetry_stages import resolved
from fullpf_periodic_projection import periodic_trial,lift
from fullpf_symmetry import projectors
from fullpf_sector_search import enumerate_sectors,overlap_screen
from vmc_screen_commuted import screen_commuted,guard_reason
from run_fullpf_vap import sampler
a=argparse.ArgumentParser();a.add_argument('--output',required=True);a.add_argument('--sites',nargs='+',type=int,default=[144,288]);a.add_argument('--samples',type=int,default=256);a=a.parse_args()
from pathlib import Path
if Path(a.output).exists():raise FileExistsError(a.output)
if a.samples<32 or a.samples%32:raise ValueError('Use complete 32-chain frames')
out=[]
for ns in a.sites:
 l1,l2={72:(1,1),144:(2,1),288:(2,2)}[ns]
 cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',pf_threads=3,random_kind='mixed',restricted_periodic72=True,V=4.)
 g,nf=r.geometry(cfg);t=r.make_trial(g,nf,cfg);p=periodic_trial(t,cfg);rng=np.random.default_rng(41)
 tp=p.initialize('lc_opposite',.09,.01,2026);tp[-2*p.nb:]=rng.normal(0,.03,2*p.nb);tp[2*p.norb:2*p.norb+p.nj]=rng.normal(0,.04,p.nj)
 theta=lift(t,p,tp);rows=enumerate_sectors(g,True,nf);seed=341
 opts=resolved(dict(chains=32,samples=a.samples,eval_samples=a.samples,order_samples=a.samples,threads=3,micro=120,raw_burn=6,eval_burn=16,eval_thin=1,batch=64))
 v=SimpleNamespace(**dict(opts,seed=seed,eval_samples=a.samples,eval_probes=0))
 def chain():return sampler(t,projectors(g,'off','none'),v,0)
 # Warm one small full orbit pass, then reset the RNG as in production.
 warm=SimpleNamespace(**dict(vars(v),eval_samples=32))
 c=sampler(t,projectors(g,'off','none'),warm,0);d=c.draw(theta,32,1,1)
 screen_commuted(t,theta,rows,4.,32,c,1,1,p,drawn=d)
 overlap_screen(t,theta,cfg,rows,opts,32,seed,drawn=d)
 for rep in range(2):
  c=chain();start=time.perf_counter();draw=c.draw(theta,a.samples,v.eval_burn,v.eval_thin);drawtime=time.perf_counter()-start
  start=time.perf_counter();comm=screen_commuted(t,theta,rows,4.,a.samples,c,v.eval_burn,v.eval_thin,p,drawn=draw)
  commtime=time.perf_counter()-start
  times={};results={}
  for mode in ('fresh','reuse')[::1 if rep==0 else -1]:
   start=time.perf_counter();results[mode]=overlap_screen(t,theta,cfg,rows,opts,a.samples,seed,drawn=draw if mode=='reuse' else None);times[mode]=time.perf_counter()-start
  assert results['fresh']==results['reuse']
  row=dict(Ns=ns,Nf=nf,samples=a.samples,rep=rep,draw=drawtime,commuted=commtime,fresh=times['fresh'],reuse=times['reuse'],fallback_reason=guard_reason(comm,t),screened=len(rows),images=results['fresh']['unique_images'],equal=True)
  out.append(row);open(a.output,'w').write(json.dumps(out,indent=2));print(row,flush=True)
