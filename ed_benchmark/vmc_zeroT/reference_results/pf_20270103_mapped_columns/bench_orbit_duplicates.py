"""Measure exact intrinsic orbit duplicates on actual projected Markov histories."""
import os,sys,json,time,argparse
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--samples',type=int,default=8192);a=p.parse_args()
sys.path.insert(0,str(a.repo.resolve()/'ed_benchmark'/'vmc_zeroT'))
import numpy as np
from types import SimpleNamespace
from run_fullpf_vap import read_start,sampler
from fullpf_periodic_projection import periodic_trial,release_perturbation,quotient
from fullpf_gauge_symmetry import gauge_projectors,little_irreps
from fullpf_symmetry import momentum_vector
from fullpf_projected import ProjectedPool
from fullpf_projected_sampler import _pull
from numba import njit
@njit(cache=True)
def masks(rows,ns):
    n=(ns+63)//64
    out=np.zeros((len(rows),n),np.uint64)
    for i,rr in enumerate(rows):
        for x in rr:out[i,x//64] |= np.uint64(1)<<np.uint64(x%64)
    return out
t,theta,cfg,sha=read_start(a.source,3);q='0,1/2';points=little_irreps(t.g,momentum_vector(t.g,q),t.nf);sec=gauge_projectors(t.g,q,'sg_B1' if 'sg_B1' in points else points[0],t.nf,True)
opts=SimpleNamespace(seed=9271,chains=32,micro=120,global_probability=.05,balanced_probability=.4,raw_burn=0,correction_span=1)
res=[]
for label,proj,state in [('released',sec,release_perturbation(t,periodic_trial(t,cfg),theta,.005,619)[0]),('tied',quotient(periodic_trial(t,cfg),sec),theta)]:
    st=time.perf_counter();occ,logs,stat=sampler(t,proj,opts,2).draw(state,a.samples,6,1)
    pool=ProjectedPool(proj,occ,logs);t_draw=time.perf_counter()-st
    m,ng=len(pool.occ),len(proj.coeff)
    bit=np.empty((m*ng,(t.g.Ns+63)//64),np.uint64)
    st=time.perf_counter()
    for i,x in enumerate(pool.occ):bit[i*ng:(i+1)*ng]=masks(_pull(proj.inverse,x),t.g.Ns)
    uniq,idx,counts=np.unique(bit,axis=0,return_inverse=True,return_counts=True)
    byroot=idx.reshape(m,ng)
    within=sum(ng-len(np.unique(r)) for r in byroot)
    di=dict(Ns=t.g.Ns,Nf=t.nf,label=label,samples=a.samples,unique_samples=m,images=ng,images_total=m*ng,unique_intrinsic=len(uniq),duplicates=int(m*ng-len(uniq)),within_sample_duplicates=int(within),fraction_saved=1-len(uniq)/(m*ng),draw_seconds=t_draw,duplicate_scan_seconds=time.perf_counter()-st,max_multiplicity=int(counts.max()))
    res.append(di);print(di,flush=True)
    a.output.write_text(json.dumps(res,indent=2))
