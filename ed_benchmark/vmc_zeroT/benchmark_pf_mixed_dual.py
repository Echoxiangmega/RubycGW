"""Matched full VMC steps on the same initial state and random stream."""
import os,sys,time,json,argparse,hashlib
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from types import SimpleNamespace
import run_unrestricted_vmc as r
from fullpf_periodic_projection import periodic_trial,lift
from fullpf_symmetry import projectors
from run_fullpf_vap import sampler,step
from fullpf_sr import _norms_once
from fullpf_projected import _center_scale
a=argparse.ArgumentParser();a.add_argument('--output',required=True);a.add_argument('--sites',type=int,default=288);a.add_argument('--samples',type=int,default=8192);a.add_argument('--seed',default='lc_opposite');a.add_argument('--passes',type=int,default=2);a.add_argument('--modes',nargs='+',default=['64:0:0','64:0:1']);a=a.parse_args()
if a.samples<32 or a.samples%32 or a.passes<1:
    raise ValueError('Use positive complete 32-chain frames and passes')
ns=a.sites;l1,l2={72:(1,1),144:(2,1),288:(2,2)}[ns]
cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',pf_threads=3,random_kind='mixed')
g,nf=r.geometry(cfg);t=r.make_trial(g,nf,cfg);p=periodic_trial(t,cfg);rng=np.random.default_rng(41)
tp=p.initialize(a.seed,.09,.01,2026);tp[-2*p.nb:]=rng.normal(0,.03,2*p.nb);tp[2*p.norb:2*p.norb+p.nj]=rng.normal(0,.04,p.nj)
sec=projectors(g,'off','none')
opts=SimpleNamespace(seed=341,chains=32,micro=120,samples=a.samples,batch=64,max_mib=8192,probes=0,full_from=0,thin=1,burn=6,global_probability=.05,balanced_probability=0.,raw_burn=0,correction_span=1,sr_blas_threads=3,sr_scratch_dir=None,shift=.05,lr=.01,max_norm=.25,radius=.1,max_backtracks=5,min_ess=.6,control='energy',cg_tol=1e-6,cg_maxiter=100,dual_rows=2048,sr_precondition_rank=64)
# Warm JIT on the same model, not the timed pool.
_norms_once(np.ones((4,4),complex));_norms_once(np.ones((4,4)))
_center_scale(np.ones((4,4),complex),np.zeros(4,complex),np.ones(4))
warm=SimpleNamespace(**dict(vars(opts),samples=64));step(t,tp,sampler(t,sec,warm,2),4.,warm,0,1,restriction=p)
import pathlib
if pathlib.Path(a.output).exists():raise FileExistsError(a.output)
out=[];ref=None
for rep in range(a.passes):
 for mode in a.modes[::1 if rep%2==0 else -1]:
  rank,mixed,dual=map(int,mode.split(':'));v=SimpleNamespace(**dict(vars(opts),sr_parameter_row_rank=rank,sr_mixed_iterations=mixed,sr_mixed_dual=bool(dual)))
  chain=sampler(t,sec,v,2);start=time.perf_counter();cpu=time.process_time()
  final,row=step(t,tp,chain,4.,v,6,1,restriction=p)
  import resource
  row.update(Ns=ns,Nf=nf,seed=a.seed,mode=mode,rep=rep,wall=time.perf_counter()-start,cpu=time.process_time()-cpu,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      endpoint_sha=hashlib.sha256(chain.occ.tobytes()).hexdigest(),rng_sha=hashlib.sha256(repr(chain.rng.bit_generator.state).encode()).hexdigest(),theta_sha=hashlib.sha256(tp.tobytes()).hexdigest())
  if ref is None:ref=final.copy();energy=row['E_per_site'];endpoints=row['endpoint_sha'];rng_sha=row['rng_sha']
  row.update(update_delta_norm=float(np.linalg.norm(final-ref)),energy_delta=float(row['E_per_site']-energy),endpoints_match=row['endpoint_sha']==endpoints,rng_match=row['rng_sha']==rng_sha)
  out.append(row);open(a.output,'w').write(json.dumps(out,default=lambda x:x.item(),indent=2));print(row,flush=True)
