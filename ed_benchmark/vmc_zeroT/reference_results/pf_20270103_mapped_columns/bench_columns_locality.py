"""Actual design column locality; exact norms/values, not an SR approximation."""
import os,sys,time,json,argparse,tempfile
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
pa=argparse.ArgumentParser();pa.add_argument('repo',type=Path);pa.add_argument('output',type=Path);pa.add_argument('--sites',type=int,default=288);pa.add_argument('--samples',type=int,default=8192);pa.add_argument('--full',action='store_true');pa.add_argument('--scratch',type=Path);pa.add_argument('--seed',default='lc_opposite');pa.add_argument('--mapped-refine',action='store_true');a=pa.parse_args()
sys.path.insert(0,str(a.repo.resolve()/'ed_benchmark'/'vmc_zeroT'))
import numpy as np
from types import SimpleNamespace
import run_unrestricted_vmc as r
from fullpf_periodic_projection import periodic_trial,lift
from fullpf_symmetry import projectors
from fullpf_projected import ProjectedPool,evaluate,sr_system
from run_fullpf_vap import sampler
from threadpoolctl import threadpool_limits
from numba import njit
@njit(cache=True,nogil=True)
def gather(z,j,codes,jids,out):
    nr=len(z)
    for i in range(nr):
        for c in range(len(codes)):
            k=codes[c]
            if k>0:
                v=z[i,k-1]
                out[i,c]=v.real;out[nr+i,c]=v.imag
            elif k<0:
                v=z[i,-k-1]
                out[i,c]=-v.imag;out[nr+i,c]=v.real
            else:
                out[i,c]=j[i,jids[c]];out[nr+i,c]=0.
def new_columns(d,ids):
    code=np.arange(1,d.z.shape[1]+1)
    enc=d._pack(code,-code,np.zeros(d.j.shape[1],int))[ids]
    out=np.empty((len(d),len(ids)),float)
    gather(d.z,d.j,enc,ids-2*d.n,out)
    return out
ns=a.sites;n=a.samples;l1,l2={144:(2,1),288:(2,2)}[ns]
cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',pf_threads=3,random_kind='mixed')
g,nf=r.geometry(cfg);t=r.make_trial(g,nf,cfg);chart=periodic_trial(t,cfg);rng=np.random.default_rng(41)
tp=chart.initialize(a.seed,.09,.01,2026);tp[-2*chart.nb:]=rng.normal(0,.03,2*chart.nb);tp[2*chart.norb:2*chart.norb+chart.nj]=rng.normal(0,.04,chart.nj)
theta=lift(t,chart,tp)
if a.full:
    from fullpf_periodic_projection import release_perturbation
    theta,_=release_perturbation(t,chart,theta,.005,619);chart=None
sec=projectors(g,'off','none')
opts=SimpleNamespace(seed=341,chains=32,micro=120,global_probability=.05,balanced_probability=0.,raw_burn=0,correction_span=1)
occ,logs,_=sampler(t,sec,opts,2).draw(theta,n,6,1);pool=ProjectedPool(sec,occ,logs)
with threadpool_limits(limits=3,user_api='blas'):
    el,z,j=evaluate(t,theta,sec,pool.occ,pool.logs,4.,True,64,8192,scratch=None if a.scratch is None else str(a.scratch),restriction=chart)
    design,gg,f=sr_system(t if chart is None else chart,sec,pool.weights,el,z,j,8192,None if a.scratch is None else str(a.scratch))
del z,j
norms,rows=design.preconditioner_norms()
warm_ids=np.argsort(norms,kind='stable')[-16:]
assert np.array_equal(design.columns(warm_ids),new_columns(design,warm_ids))
out=[]
for k in (64,256):
    ids=np.argsort(norms,kind='stable')[-k:]
    modes=('new','base','base','new') if k==64 else ('base','new','new','base')
    last=None
    for mode in modes:
        st=time.perf_counter();cpu=time.process_time()
        x=(design.columns if mode=='base' else lambda i:new_columns(design,i))(ids)
        wall=time.perf_counter()-st;cpu=time.process_time()-cpu
        if last is not None:assert np.array_equal(x,last)
        last=x
        row=dict(Ns=ns,Nf=nf,samples=n,unique=len(pool.occ),full=a.full,storage='mapped' if a.scratch else 'ram',bytes=design.nbytes,rank=k,jastrow_columns=int(np.sum((ids>=2*design.n)&(ids<2*design.n+design.j.shape[1]))),mode=mode,wall=wall,cpu=cpu)
        out.append(row);print(row,flush=True);a.output.write_text(json.dumps(out,indent=2))

if a.mapped_refine:
    import resource
    from mapped_sr_refine_experiment import mapped_sample_refine
    from unrestricted_sr import sample_cg_direction
    file=a.output.with_name(a.output.stem+'_solver.json')
    rows=[]
    with threadpool_limits(limits=3,user_api='blas'):
        st=time.perf_counter()
        d,info=mapped_sample_refine(design,gg,f,.05,1.e-6,new_columns,callback=lambda r:print('mapped refine',r,flush=True))
        row=dict(mode='mapped_fp32_refine',wall=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,Ns=ns,Nf=nf,samples=n,unique=len(pool.occ),**info)
        rows.append(row);file.write_text(json.dumps(rows,indent=2));print(row,flush=True)
        if info['accepted']:
            # This baseline uses the original exact, fixed-shift sample CG
            # and the same column arithmetic. A wall-time comparison is
            # only reported if it actually completes.
            st=time.perf_counter()
            old_columns=design.columns
            design.columns=lambda ids:new_columns(design,ids)
            try:
                ref,old=sample_cg_direction(design,gg,f,.05,1.e-6,100,64,progress=lambda i,_,m: print(m,flush=True) if i%8==0 else None)
                row=dict(mode='exact_sample_cg',wall=time.perf_counter()-st,original_residual=float(np.linalg.norm(design.T@(design@ref)+.05*ref-gg)/np.linalg.norm(gg)),direction_difference=float(np.linalg.norm(ref-d)),**old)
                rows.append(row);file.write_text(json.dumps(rows,indent=2));print(row,flush=True)
            finally:design.columns=old_columns
