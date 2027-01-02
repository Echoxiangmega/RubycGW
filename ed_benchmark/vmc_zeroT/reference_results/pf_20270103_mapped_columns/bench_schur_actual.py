"""Use actual projected raw VMC designs, then compare fixed-shift SR algorithms."""
import sys,os,time,json,hashlib,argparse
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
sys.path.insert(0,sys.argv[1]+'/ed_benchmark/vmc_zeroT')
import numpy as np
from types import SimpleNamespace
import run_unrestricted_vmc as r
from fullpf_periodic_projection import periodic_trial,lift
from fullpf_symmetry import projectors
from run_fullpf_vap import sampler
from fullpf_projected import ProjectedPool,evaluate,sr_system
from unrestricted_ansatz import sr_direction
from unrestricted_sr import parameter_row_cg_direction,sample_cg_direction
from threadpoolctl import threadpool_limits
ap=argparse.ArgumentParser();ap.add_argument('repo');ap.add_argument('output');ap.add_argument('--sites',nargs='+',type=int,default=[72,144,288]);ap.add_argument('--samples',type=int,default=8192);ap.add_argument('--modes',nargs='+',default=['base','row64','row128','primal','sample128','sample256']);ap.add_argument('--threads',type=int,default=3);ap.add_argument('--seed',default='lc_opposite');a=ap.parse_args()
out=[]
for ns in a.sites:
 l1,l2={72:(1,1),144:(2,1),288:(2,2)}[ns]
 cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',pf_threads=a.threads,random_kind='mixed')
 g,nf=r.geometry(cfg);t=r.make_trial(g,nf,cfg);p=periodic_trial(t,cfg);rng=np.random.default_rng(41);tp=p.initialize(a.seed,.09,.01,2026);tp[-2*p.nb:]=rng.normal(0,.03,2*p.nb);tp[2*p.norb:2*p.norb+p.nj]=rng.normal(0,.04,p.nj);theta=lift(t,p,tp)
 sec=projectors(g,'off','none')
 opts=SimpleNamespace(seed=341,chains=32,micro=120,samples=a.samples,batch=64,max_mib=8192,probes=0,full_from=0,thin=1,burn=6,global_probability=.05,balanced_probability=0.,raw_burn=0,correction_span=1)
 occ,logs,stats=sampler(t,sec,opts,2).draw(theta,a.samples,6,1);pool=ProjectedPool(sec,occ,logs)
 el,z,j=evaluate(t,theta,sec,pool.occ,pool.logs,4.,True,64,8192,0,None,None,restriction=p)
 with threadpool_limits(limits=a.threads,user_api='blas'):
  design,g,f=sr_system(p,sec,pool.weights,el,z,j,8192,None)
 del z,j
 gnorm=np.linalg.norm(g);print(ns,nf,design.shape,design.nbytes,'unique',len(pool.occ),flush=True)
 with threadpool_limits(limits=a.threads,user_api='blas'):
  for mode in a.modes:
   if mode=='primal' and design.shape[1]>12000:continue
   if mode.startswith(('sample','mixsample')) and design.shape[0]>=design.shape[1]:continue
   if mode.startswith(('row','mixrow')) and design.shape[0]<design.shape[1]:continue
   t0=time.perf_counter();c0=time.process_time()
   try:
    if mode=='schur':
     from schur_pf_experiment import schur_direction
     direction,info=schur_direction(design,g,.05,1e-6,256)
    elif mode=='primal':direction,info=design.primal_direction(g,.05,1e-6)
    elif mode=='base':direction,info=sr_direction(design,g,.05,1e-6,100,solver='auto',dual_max_rows=2048,sample_force=f,parameter_row_rank=64,precondition_rank=64,mixed_max_mib=8192)
    elif mode.startswith('mixrow'):
     rank,until,refine=map(int,mode[6:].split(':'));direction,info=parameter_row_cg_direction(design,g,.05,1e-6,100,rank,8192,mixed_until=until,refine_mixed=bool(refine))
    elif mode.startswith('mixsample'):
     rank,until=map(int,mode[9:].split(':'));direction,info=sample_cg_direction(design,g,f,.05,1e-6,100,rank,mixed_until=until,mixed_max_mib=8192)
    elif mode.startswith('row'):direction,info=parameter_row_cg_direction(design,g,.05,1e-6,100,int(mode[3:]),8192)
    elif mode.startswith('sample'):direction,info=sample_cg_direction(design,g,f,.05,1e-6,100,int(mode[6:]))
    else:continue
    shift=info.get('sr_shift_effective',.05);error=np.linalg.norm(design.T@(design@direction)+.05*direction-g)/max(gnorm,1e-30)
    info.update(fixed_original_residual=float(error),direction_norm=float(np.linalg.norm(direction)),g_dot_d=float(g@direction),shift=shift,direction_sha=hashlib.sha256(direction.tobytes()).hexdigest())
   except Exception as e:info=dict(error=str(e))
   row=dict(Ns=ns,Nf=nf,nparam=len(g),unique=len(pool.occ),samples=a.samples,mode=mode,wall=time.perf_counter()-t0,cpu=time.process_time()-c0,energy=float(pool.weights@el.real),sha_occ=hashlib.sha256(occ.tobytes()).hexdigest(),**info)
   out.append(row);open(a.output,'w').write(json.dumps(out,default=lambda x:x.item(),indent=2));print(row,flush=True)
 del design,g,f,el
