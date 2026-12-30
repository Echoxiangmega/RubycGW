import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np,time
from numba import njit
from fullpf_kernels import _fill_local,_hop_support,parameters
import run_unrestricted_vmc as r
from fullpf_periodic_projection import periodic_trial,lift
@njit(cache=False,nogil=True,fastmath=False)
def fill_dot(f,g,p,rows,cols,h):
    for a in range(len(rows)):
        i,j=rows[a],cols[a]
        v=f[i,j]+np.dot(g[i],p[j])
        h[i,j],h[j,i]=v,-v
@njit(cache=False,nogil=True,fastmath=False)
def repeats(fn,f,g,p,rows,cols,h,n):
    for k in range(n):
        fn(f,g,p,rows,cols,h)
rng=np.random.default_rng(441)
for ns,nf in [(144,44),(288,88)]:
    l1,l2=(2,1) if ns==144 else (2,2)
    cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',
            ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',
            kernel_backend='numba',pf_threads=1,random_kind='mixed')
    g,n=r.geometry(cfg);t=r.make_trial(g,n,cfg);p=periodic_trial(t,cfg)
    tp=p.initialize('lc_opposite',.09,.01,2026);tp[-2*p.nb:]=rng.normal(0,.03,2*p.nb)
    s=parameters(t.prepare(lift(t,p,tp)));rows,cols,h=_hop_support(s,t.edge_i,t.edge_j)
    f=s[0];gg=rng.normal(size=(ns,nf))+1j*rng.normal(size=(ns,nf));pp=rng.normal(size=(ns,nf))+1j*rng.normal(size=(ns,nf))
    hh=h.copy();repeats(_fill_local,f,gg,pp,rows,cols,h,1);repeats(fill_dot,f,gg,pp,rows,cols,hh,1)
    print(ns,len(rows),'relative error',np.max(abs(h-hh))/np.max(abs(h)),flush=True)
    for fn in (_fill_local,fill_dot,_fill_local,fill_dot):
        st=time.perf_counter();repeats(fn,f,gg,pp,rows,cols,h,1000);print(fn.__name__,time.perf_counter()-st,flush=True)
