"""Actual full projected VAP iterations on saved raw checkpoints."""
import argparse,os,sys,time,hashlib,json,resource
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
a=argparse.ArgumentParser()
a.add_argument('repo',type=Path);a.add_argument('source',type=Path);a.add_argument('output',type=Path)
a.add_argument('--samples',type=int,default=8192);a.add_argument('--mode',choices=('default','new'),required=True)
a.add_argument('--threads',type=int,default=3);a.add_argument('--passes',type=int,default=1)
a=a.parse_args();sys.path.insert(0,str(a.repo.resolve()/'ed_benchmark'/'vmc_zeroT'))
import numpy as np
from types import SimpleNamespace
from run_fullpf_vap import read_start,sampler,step
from fullpf_periodic_projection import periodic_trial,release_perturbation
from fullpf_gauge_symmetry import gauge_projectors,little_irreps
from fullpf_symmetry import momentum_vector
from fullpf_sr import _norms_once
from fullpf_projected import _center_scale
t,theta,cfg,initial_sha=read_start(a.source.resolve(),a.threads)
g=t.g;q='0,1/2'
point_names=little_irreps(g,momentum_vector(g,q),t.nf)
point='sg_B1' if 'sg_B1' in point_names else point_names[0]
theta,_=release_perturbation(t,periodic_trial(t,cfg),theta,.005,619)
sec=gauge_projectors(g,q,point,t.nf,True)
opts=SimpleNamespace(seed=9271,chains=32,micro=120,samples=a.samples,batch=64,max_mib=8192,probes=0,full_from=0,thin=1,burn=6,global_probability=.05,balanced_probability=.4,raw_burn=0,correction_span=1,sr_blas_threads=a.threads,sr_scratch_dir=None,shift=.05,lr=.01,max_norm=.25,radius=.1,max_backtracks=5,min_ess=.6,control='energy',cg_tol=1e-6,cg_maxiter=100,dual_rows=2048,sr_precondition_rank=64,
    sr_parameter_row_rank=64 if a.mode=='default' else 256,sr_mixed_iterations=0 if a.mode=='default' else 200,sr_mixed_dual=a.mode=='new')
_norms_once(np.ones((4,4),complex));_norms_once(np.ones((4,4)));_center_scale(np.ones((4,4),complex),np.zeros(4,complex),np.ones(4))
warm=SimpleNamespace(**dict(vars(opts),samples=32));step(t,theta,sampler(t,sec,warm,2),cfg['V'],warm,0,1)
rows=[]
for i in range(a.passes):
    c=sampler(t,sec,opts,2);start=time.perf_counter();cpu=time.process_time()
    final,row=step(t,theta,c,cfg['V'],opts,6,1)
    row.update(Ns=g.Ns,Nf=t.nf,source=str(a.source.name),initial_sha=initial_sha,
        released_sha=hashlib.sha256(theta.tobytes()).hexdigest(),momentum=q,point=point,images=len(sec.coeff),
        mode=a.mode,wall=time.perf_counter()-start,cpu=time.process_time()-cpu,
        endpoint_sha=hashlib.sha256(c.occ.tobytes()).hexdigest(),rng_sha=hashlib.sha256(repr(c.rng.bit_generator.state).encode()).hexdigest(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rows.append(row);a.output.write_text(json.dumps(rows,default=lambda x:x.item(),indent=2));np.save(a.output.with_suffix('.npy'),final)
    print(row,flush=True)
