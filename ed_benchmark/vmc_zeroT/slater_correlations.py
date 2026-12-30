"""LC/CO/CDW only, using exact operator action even when amplitudes vanish.

Even N can use the existing fast, node-safe correlation kernel through the
algebraic identity Pf(Q J Q^T)=det Q.  The Pfaffian is only an instantaneous
evaluation chart, never an optimized degree of freedom. Odd N uses the
number-conserving determinant reference below.
"""
from pathlib import Path
import numpy as np
from unrestricted_ansatz import FullSpaceTrial,Evaluation
from unrestricted_observables import OrderAccumulator,measure_orders,transition
from fullpf_projected_correlations import plans,expand_gram
from fullpf_projected_sampler import coherent_logs
from slater_projected import image_logs
from fullpf_kernels import _map

def embedded(trial,theta):
    if trial.nf%2:raise ValueError('Even determinant needed for Pf identity')
    t=FullSpaceTrial(trial.g,trial.nf,'pfaffian',trial.nb>0,getattr(trial,'slater_shells',4),
                     star=trial.star,kernel_backend='numba')
    if t.nj!=trial.nj or not np.array_equal(t.jmats,trial.jmats) or not np.array_equal(t.bmats,trial.bmats):
        raise ValueError('Correlation channel mismatch')
    t.pf_threads=trial.pf_threads
    q,v,eta=trial.unpack(theta)
    f=q[:,::2]@q[:,1::2].T-q[:,1::2]@q[:,::2].T
    return t,t.pack(f,v,eta)

def direct(trial,theta,x,logs,sec,out,chains,subgroup=None):
    """Reference implementation for arbitrary particle number.

    Apply product O_a O_b to each sampled ket and independently evaluate
    its target amplitude, rather than multiply local estimators (incorrect
    on nodes). Diagonal density estimators are shared with PF normalization.
    """
    t=trial;ns=t.g.Ns;nt=ns//3;w=np.ones(len(x))/len(x)
    acc=OrderAccumulator(t,w)
    sites,coef,anchors,perms=plans(t,acc,sec.q is not None,subgroup)
    p=t.prepare(theta);base=coherent_logs(logs,sec)
    edgeops=[[(e.i,e.j),(e.j,e.i)] for e in t.g.edges]
    # Outgoing c^dag(k)c(i) from a sorted ket, retaining its Fock sign.
    def single(state,k,i):
        at=np.searchsorted(state,i)
        if at==len(state) or state[at]!=i:return None
        if k==i:return tuple(state),1.
        dst=np.searchsorted(state,k)
        if dst<len(state) and state[dst]==k:return None
        sign=(-1.)**abs(dst-at-(dst>at))
        y=state.copy();y[at]=k;y.sort()
        return tuple(y),sign
    def accumulate(ids):
        gram=np.zeros((len(anchors),4,nt,4),complex)
        means=np.zeros((len(ids),nt,4),complex)
        hops=np.zeros((len(t.g.edges),2),complex)
        js=np.zeros((len(ids),3),complex)
        for b,r in enumerate(ids):
            state=x[r];unique={};single_rows=[];product_rows=[]
            def add(y):
                if y not in unique:unique[y]=len(unique)
                return unique[y]
            directops=[]
            for h,lp in enumerate(sites):
                ops=[(k,i,coef[h,a,c]) for a,k in enumerate(lp) for c,i in enumerate(lp) if np.any(coef[h,a,c])]
                directops.append(ops)
                for k,i,c in ops:
                    z=single(state,k,i)
                    if z is not None:single_rows.append((h,add(z[0]),z[1]*c))
            edge_rows=[]
            for h,m in enumerate(edgeops):
                for d,(k,i) in enumerate(m):
                    z=single(state,k,i)
                    if z is not None:edge_rows.append((h,d,add(z[0]),z[1]))
            for h,lp in enumerate(sites):
                for k,i,c in directops[h]:
                    z=single(state,k,i)
                    if z is None:continue
                    zstate=np.asarray(z[0])
                    for ai,a in enumerate(anchors):
                        for l,j,d in directops[a]:
                            zz=single(zstate,l,j)
                            if zz is not None:
                                product_rows.append((ai,h,add(zz[0]),z[1]*zz[1]*np.outer(d,c)))
            if not unique:continue
            targets=np.asarray(list(unique),np.int64)
            vals=[]
            for start in range(0,len(targets),128):
                vals.append(coherent_logs(image_logs(p,sec,targets[start:start+128]),sec))
            ratios=np.exp((np.concatenate(vals)-base[r]).conj())
            for h,k,c in single_rows:means[b,h]+=c*ratios[k]
            for h,d,k,c in edge_rows:hops[h,d]+=c*ratios[k]
            gram_b=np.zeros_like(gram)
            for ai,h,k,c in product_rows:gram_b[ai,:,h,:]+=c*ratios[k]
            gram+=gram_b
            # Two gamma second moments and the on-triangle term per frame, reconstructed with
            # the same translation anchor average as the full Gram.
            gb=expand_gram(gram_b,anchors,perms,nt)[:,0,:,0]
            ab=np.array([1 if lp[0]%6<3 else -1 for lp in sites])
            js[b]=gb.sum()/nt**2,ab@gb@ab/nt**2,np.trace(gb)/nt**2
        return means,hops/len(ids),gram/len(ids),js
    # The reference path does not launch inner threads concurrently.
    old=t.pf_threads;t.pf_threads=1
    try:result=[accumulate(np.arange(i,len(x),chains)) for i in range(chains)]
    finally:t.pf_threads=old
    n=np.zeros((len(x),ns));np.put_along_axis(n,x,1.,axis=1)
    acc.density=w@n;acc.nn=n.T@(w[:,None]*n)
    acc.rho=np.mean([r[1] for r in result],axis=0)
    local=np.empty((len(x),nt,4),complex);second=np.empty((len(x),3))
    for i,(means,_,_,js) in enumerate(result):local[i::chains]=means;second[i::chains]=js.real
    gram=expand_gram(np.mean([r[2] for r in result],axis=0),anchors,perms,nt)
    gram=.5*(gram+gram.transpose(2,3,0,1).conj())
    acc.jm=local[:,:,0].mean(0);acc.jj=gram[:,0,:,0]
    order=np.argsort(sites[:,0]);acc.pm=local[:,order,1:].mean(0).ravel()
    acc.pp=gram[order][:,1:,order,1:].reshape(ns,ns)
    acc.jsamples=[local[:,:,0]];acc.jsecondsamples=second
    acc.chain_jj=np.asarray([expand_gram(r[2],anchors,perms,nt)[:,0,:,0] for r in result])
    acc.chain_jm=np.asarray([r[0][:,:,0].mean(0) for r in result])
    acc.consumed=len(x);acc.bm=np.sum((acc.rho[:,0]+acc.rho[:,1])*t.star)/len(t.g.edges);acc.b2=None
    acc.measurement_name='slater_coherent_direct_operator_products'
    num=n.reshape(len(n),-1,3).sum(axis=2)
    acc.triangle_probs=np.array([(num==k).mean() for k in range(4)])
    ev=Evaluation(x,np.zeros(len(x)),w,0.,np.zeros(len(x)),0.)
    return measure_orders(t,theta,ev,Path(out),chains=chains,pair_samples=0,
                          accumulated=acc,pair_basis='off')

def measure(trial,theta,x,logs,sec,out,chains,engine='auto',subgroup=None,competition_only=False):
    if getattr(sec,'gauge_mask',None) is not None and np.any(sec.gauge_mask) and (not competition_only or engine=='direct'):
        raise ValueError('Gauge-compensated correlations require native/embedding competition-only LC/CO/CDW')
    if competition_only and engine=='direct':raise ValueError('Competition-only is supported by native or embedding engines; direct is the full reference')
    if engine in ('native','auto'):
        from slater_correlations_native import measure_native
        return measure_native(trial,theta,x,logs,sec,out,chains,subgroup,competition_only)
    if engine=='direct':
        return direct(trial,theta,x,logs,sec,out,chains,subgroup)
    from fullpf_projected_sampler import image_logs as pf_logs
    from fullpf_projected_correlations import measure_correlations
    t,f=embedded(trial,theta)
    al=pf_logs(t.prepare(f),sec,x)
    # Verify the signed amplitude identity, including the phase required by
    # real-component TR projection. A common normalization is not silently fitted.
    a=coherent_logs(logs,sec);b=coherent_logs(al,sec)
    if not np.allclose(np.exp(b-a),1.,atol=1e-6,rtol=1e-6):
        raise FloatingPointError('Exact determinant embedding failed on measured roots')
    result=measure_correlations(t,f,x,al,sec,out,chains,probes=0,subgroup=subgroup,competition_only=competition_only)
    result['hopping_measurement']='slater_exact_determinant_embedding_direct_operator_products'
    return result
