"""Actual projected/real-TR SR system, compare exact CG and mixed factor."""
import os,sys,time,json,argparse,hashlib,resource
sys.path.insert(0,sys.argv.pop(1)+"/ed_benchmark/vmc_zeroT")
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from types import SimpleNamespace
import run_unrestricted_vmc as r
from fullpf_periodic_projection import periodic_trial,lift
from fullpf_symmetry import projectors,little_irreps,momentum_vector
from run_fullpf_vap import sampler
from fullpf_projected import ProjectedPool,evaluate,sr_system
from unrestricted_ansatz import sr_direction
from threadpoolctl import threadpool_limits
a=argparse.ArgumentParser();a.add_argument('--output',required=True);a.add_argument('--sites',type=int,default=288);a.add_argument('--samples',type=int,default=8192);a=a.parse_args()
from pathlib import Path
from run_fullpf_vap import read_start
from fullpf_periodic_projection import release_perturbation
from fullpf_gauge_symmetry import gauge_projectors
if a.sites!=288:raise ValueError('This fixture is 288 sites')
if a.samples<32 or a.samples%32:raise ValueError('Use complete 32-chain frames')
if Path(a.output).exists():raise FileExistsError(a.output)
source=Path('synthetic_full_raw_lc')
cfg=dict(geometry='fullpf72',L1=2,L2=2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',pf_threads=3,random_kind='mixed')
g,nf=r.geometry(cfg);t=r.make_trial(g,nf,cfg);p=periodic_trial(t,cfg);rng=np.random.default_rng(41)
tp=p.initialize('lc_opposite',.09,.01,2026);tp[-2*p.nb:]=rng.normal(0,.03,2*p.nb);tp[2*p.norb:2*p.norb+p.nj]=rng.normal(0,.04,p.nj)
theta=lift(t,p,tp)+np.random.default_rng(123).normal(0,.005,t.nparam)
initial_sha=hashlib.sha256(theta.tobytes()).hexdigest();ns=g.Ns;q='off';point='none';sec=projectors(g,q,point)
opts=SimpleNamespace(seed=9271,chains=32,micro=120,global_probability=.05,balanced_probability=0.,raw_burn=0,correction_span=1)
# Compile a small actual same-sector sample before timing.
warm=sampler(t,sec,opts,2);occ,logs,_=warm.draw(theta,32,1,1);evaluate(t,theta,sec,occ,logs,4.,True,64,8192)
start=time.perf_counter();occ,logs,stats=sampler(t,sec,opts,2).draw(theta,a.samples,6,1);sampletime=time.perf_counter()-start
pool=ProjectedPool(sec,occ,logs)
start=time.perf_counter();el,z,j=evaluate(t,theta,sec,pool.occ,pool.logs,4.,True,64,8192);evaltime=time.perf_counter()-start
with threadpool_limits(limits=3,user_api='blas'):
 design,gradient,force=sr_system(t,sec,pool.weights,el,z,j,8192)
del z,j
print('actual',ns,nf,sec.point,len(sec.coeff),design.shape,design.nbytes,len(pool.occ),sampletime,evaltime,flush=True)
from unrestricted_sr import mixed_dual_direction
m=len(design.z);p=len(gradient);nj=design.j.shape[1];width=design.z.shape[1]
base_mem=design.nbytes+16*m*m+32*m*nj+16*nj*nj+64*p
low_mem=8192
print('forced budget',low_mem,'MiB vs full factor',(base_mem+.5*design.nbytes)/2**20,flush=True)
rows=[];ref=None
for mode in ('base','tile'):
 with threadpool_limits(limits=3,user_api='blas'):
  start=time.perf_counter();cpu=time.process_time()
  if mode=='base':
   d,info=sr_direction(design,gradient,.05,1e-6,100,solver='auto',dual_max_rows=2048,sample_force=force,precondition_rank=64,mixed_max_mib=8192,parameter_row_rank=64)
  else:
   d,info=mixed_dual_direction(design,gradient,force,.05,1e-6,8192 if mode=='full' else low_mem)
   assert info['sr_mixed_dual_tile_columns']==width if mode=='full' else info['sr_mixed_dual_tile_columns']<width
  elapsed=time.perf_counter()-start;cost=time.process_time()-cpu
  residual=float(np.linalg.norm(design.T@(design@d)+.05*d-gradient)/max(1e-30,np.linalg.norm(gradient)))
 if ref is None:ref=d.copy()
 row=dict(Ns=ns,Nf=nf,samples=a.samples,unique=len(pool.occ),images=len(sec.coeff),momentum=q,point=point,TR=False,seed=cfg.get('seed','lc_opposite'),source=str(source.name),initial_sha=initial_sha,mode=mode,energy=float(pool.weights@el.real),sha_occ=hashlib.sha256(occ.tobytes()).hexdigest(),sampletime=sampletime,evaltime=evaltime,wall=elapsed,cpu=cost,original_residual=residual,direction_diff_norm=float(np.linalg.norm(d-ref)),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**info)
 rows.append(row);open(a.output,'w').write(json.dumps(rows,default=lambda x:x.item(),indent=2));print(row,flush=True)
