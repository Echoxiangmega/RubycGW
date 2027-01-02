"""Checked exact-SR vs new mixed solver: several real training steps.

Both branches start from identical parameters/seed and use the same
Markov sampling controls. The final validation is independent.
"""
import os,sys,time,json,argparse,hashlib,resource
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
sys.path.insert(0,sys.argv[1]+'/ed_benchmark/vmc_zeroT')
import numpy as np
from types import SimpleNamespace
import run_unrestricted_vmc as r
from fullpf_periodic_projection import periodic_trial,lift,supercell_maps
from fullpf_symmetry import projectors
from run_fullpf_vap import sampler,step,validation_values
from fullpf_sr import _norms_once
from fullpf_projected import _center_scale
a=argparse.ArgumentParser();a.add_argument('repo');a.add_argument('output');a.add_argument('--sites',type=int,default=288);a.add_argument('--samples',type=int,default=8192);a.add_argument('--eval-samples',type=int,default=16384);a.add_argument('--steps',type=int,default=5);a.add_argument('--seed',default='lc_opposite');a.add_argument('--modes',nargs='+',default=['64:0:0','256:200:1']);a=a.parse_args()
ns=a.sites;l1,l2={72:(1,1),144:(2,1),288:(2,2)}[ns]
cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',pf_threads=3,random_kind='mixed')
g,nf=r.geometry(cfg);t=r.make_trial(g,nf,cfg);p=periodic_trial(t,cfg);rng=np.random.default_rng(41)
tp=p.initialize(a.seed,.09,.01,2026);tp[-2*p.nb:]=rng.normal(0,.03,2*p.nb);tp[2*p.norb:2*p.norb+p.nj]=rng.normal(0,.04,p.nj)
sec=projectors(g,'off','none')
opts=SimpleNamespace(seed=341,chains=32,micro=120,samples=a.samples,batch=64,max_mib=8192,probes=0,full_from=0,thin=1,burn=6,global_probability=.05,balanced_probability=0.,raw_burn=0,correction_span=1,sr_blas_threads=3,sr_scratch_dir=None,shift=.05,lr=.01,max_norm=.25,radius=.1,max_backtracks=5,min_ess=.6,control='energy',cg_tol=1e-6,cg_maxiter=100,dual_rows=2048,sr_precondition_rank=64)
_norms_once(np.ones((4,4),complex));_norms_once(np.ones((4,4)));_center_scale(np.ones((4,4),complex),np.zeros(4,complex),np.ones(4))
warm=SimpleNamespace(**dict(vars(opts),samples=64));step(t,tp,sampler(t,sec,warm,2),4.,warm,0,1,restriction=p)
out=[];ref_theta=[]
for mi,mode in enumerate(a.modes):
 rank,mixed,dual=map(int,mode.split(':'));v=SimpleNamespace(**dict(vars(opts),sr_parameter_row_rank=rank,sr_mixed_iterations=mixed,sr_mixed_dual=bool(dual)))
 theta=tp.copy();chain=sampler(t,sec,v,2)
 for it in range(1,a.steps+1):
  start=time.perf_counter();cpu=time.process_time()
  theta,row=step(t,theta,chain,4.,v,6,it,restriction=p)
  row.update(Ns=ns,Nf=nf,seed=a.seed,mode=mode,iteration=it,wall=time.perf_counter()-start,cpu=time.process_time()-cpu,
      peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      endpoint_sha=hashlib.sha256(chain.occ.tobytes()).hexdigest(),
      rng_sha=hashlib.sha256(repr(chain.rng.bit_generator.state).encode()).hexdigest())
  if mi==0:ref_theta.append(theta.copy())
  row['theta_delta_norm']=float(np.linalg.norm(theta-ref_theta[it-1]))
  out.append(row);open(a.output,'w').write(json.dumps(out,default=lambda x:x.item(),indent=2));print(row,flush=True)
 # Independent same-seed validation, with explicit chain-block uncertainty.
 ec=sampler(t,sec,SimpleNamespace(**dict(vars(v),seed=73977)),5)
 occ,logs,stats=ec.draw(lift(t,p,theta),a.eval_samples,64,2)
 e,_=validation_values(t,lift(t,p,theta),sec,4.,occ,logs,64,0,73977)
 means=e.real.reshape(-1,32).mean(axis=0)/ns
 from fullpf_projected_correlations import measure_correlations
 from pathlib import Path
 measurement=Path(a.output).with_suffix('')/(mode.replace(':','_')+'_order')
 measurement.mkdir(parents=True,exist_ok=True)
 obs=measure_correlations(t,lift(t,p,theta),occ,logs,sec,measurement,32,probes=0,subgroup=supercell_maps(p),competition_only=True)
 orders={k:v for k,v in obs.items() if k.startswith('competition_') and isinstance(v,(int,float,bool,np.integer,np.floating))}
 row=dict(Ns=ns,Nf=nf,seed=a.seed,mode=mode,iteration='independent_validation',eval_samples=a.eval_samples,orders=orders,
          E_per_site=float(means.mean()),E_per_site_chain_error=float(means.std(ddof=1)/np.sqrt(32)),
          final_theta_diff_norm=float(np.linalg.norm(theta-ref_theta[-1])),chain_means=means.tolist(),stats=stats)
 out.append(row);open(a.output,'w').write(json.dumps(out,default=lambda x:x.item(),indent=2));print(row,flush=True)
