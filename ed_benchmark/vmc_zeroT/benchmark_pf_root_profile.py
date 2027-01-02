"""Profile actual projected root evaluation substeps, single CPU only."""
import os,sys,time,json,argparse
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--roots',type=int,default=128);a=p.parse_args()
sys.path.insert(0,str(a.repo.resolve()/'ed_benchmark'/'vmc_zeroT'))
import numpy as np
from numba import njit
from types import SimpleNamespace
from fullpf_periodic_projection import periodic_trial,release_perturbation
from fullpf_gauge_symmetry import gauge_projectors,little_irreps
from fullpf_symmetry import momentum_vector
from run_fullpf_vap import read_start,sampler
from fullpf_kernels import parameters,_row_data,_matrix,_sweep_inverse,_inverse,_green_residual,_hop_mask,_fill_local,_energy_scratch,_energy,image_table,_root_logpf
from fullpf_projected import _workspace
from fullpf_projected_sampler import _pull
from fullpf_joint import write_root
from fullpf_transitions import single_hop,jastrow_field,jastrow_change

@njit(cache=True,nogil=True)
def hops(s,reverse,work,index,r,inv,gt,h,x,edge_i,edge_j,edge_t,v,mat,safe):
    e=0j;fallbacks=0
    field=jastrow_field(s,x)
    for u in x:
        for j in range(3*(u//3),u):
            if index[j]>=0:e+=v
    for k in range(len(edge_i)):
        i,j=edge_i[k],edge_j[k]
        if (index[i]<0)==(index[j]<0):continue
        src,dst=(i,j) if index[i]>=0 else (j,i)
        if safe:ratio,_=single_hop(s,reverse,work,index,r,inv,gt,h,src,dst)
        else:ratio=complex(np.nan,0)
        if not np.isfinite(ratio) or abs(ratio)<1.e-10:
            y=x.copy();y[index[src]]=dst
            ratio=np.exp(_root_logpf(_matrix(s,y,_row_data(s,y)))-_root_logpf(mat))
            fallbacks+=1
        e+=edge_t[k]*ratio*np.exp(jastrow_change(s[4],field,src,dst,-1,-1))
    return e,fallbacks

t,theta,cfg,sha=read_start(a.source,1);g=t.g
q='0,1/2';points=little_irreps(g,momentum_vector(g,q),t.nf);sec=gauge_projectors(g,q,'sg_B1' if 'sg_B1' in points else points[0],t.nf,True)
theta,_=release_perturbation(t,periodic_trial(t,cfg),theta,.005,619)
opts=SimpleNamespace(seed=9271,chains=8,micro=120,global_probability=.05,balanced_probability=.4,raw_burn=0,correction_span=1)
occ,logs,_=sampler(t,sec,opts,2).draw(theta,64,6,1)
roots=np.concatenate([_pull(sec.inverse,x) for x in occ[:max(1,(a.roots+len(sec.coeff)-1)//len(sec.coeff))]],axis=0)[:a.roots]
prep=t.prepare(theta);s=parameters(prep);table=image_table(s,4096)
reverse,work,local=_energy_scratch(s,t.edge_i,t.edge_j);rows,cols,h=local
data=_workspace(t,1,t.norb,False)
def one(x,track=True):
    times={}
    def timed(k,fn):
        st=time.perf_counter();v=fn();times[k]=time.perf_counter()-st;return v
    r=timed('rows',lambda:_row_data(s,x));pt=np.empty((len(x),g.Ns),complex)
    mat=timed('matrix',lambda:_matrix(s,x,r,pt,table))
    inv,log=timed('sweep_inverse',lambda:_sweep_inverse(mat))
    def green():
        p=np.ascontiguousarray(pt.T);gg=p@inv;return p,gg,_green_residual(s,x,r,mat,inv,p,gg)
    p,gg,safe=timed('green_and_residual',green)
    if not safe:
        inv,safe=_inverse(mat);gg=p@inv
    index=np.full(g.Ns,-1,np.int64);index[x]=np.arange(len(x))
    active=np.empty((g.Ns,g.Ns),bool)
    timed('hop_mask',lambda:_hop_mask(s,reverse,t.edge_i,t.edge_j,index,active))
    timed('local_H',lambda:_fill_local(s[0],gg,p,rows,cols,h,active))
    e,fail=timed('local_hops',lambda:hops(s,reverse,work,index,r,inv,gg.T,h,x,t.edge_i,t.edge_j,t.edge_t,cfg['V'],mat,safe))
    timed('gradient',lambda:write_root(data,0,x,index,r,inv,gg.T,False,None))
    b,ok=timed('lapack_checked',lambda:_inverse(mat))
    plog=timed('separate_log_pf',lambda:_root_logpf(mat))
    assert np.isfinite(e)
    ref=_energy(s,x[None],t.edge_i,t.edge_j,t.edge_t,cfg['V'],False,None,None,None,None,None,None,table)[0][0]
    assert abs(e-ref)<1e-8
    return times,fail,safe,ok,float(np.linalg.norm(inv-b)/max(np.linalg.norm(inv),1e-300))
one(roots[0]) # exclude compile
data_rows=[]
for x in roots:
    row,fail,safe,ok,diff=one(x);data_rows.append(dict(**row,fallbacks=fail,safe=bool(safe),lapack_safe=bool(ok),inverse_diff=diff))
res=dict(Ns=g.Ns,Nf=t.nf,roots=len(roots),images=len(sec.coeff),source_sha=sha,
         medians={k:float(np.median([r[k] for r in data_rows])) for k in data_rows[0] if k not in ('safe','lapack_safe')},
         stable=sum(r['safe'] for r in data_rows),lapack_stable=sum(r['lapack_safe'] for r in data_rows),rows=data_rows)
a.output.write_text(json.dumps(res,indent=2));print({k:v for k,v in res.items() if k!='rows'},flush=True)
