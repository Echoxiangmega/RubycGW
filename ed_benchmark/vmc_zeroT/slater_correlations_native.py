"""Compiled number-conserving determinant LC/CO/CDW operator products."""
from pathlib import Path
from time import perf_counter
import numpy as np
from fullpf_kernels import jit,parameters,_map
from fullpf_projected_sampler import _parts,_gauge_parity
from fullpf_projected_order import _operator_gauge_sign
from fullpf_projected_correlations import plans,expand_gram,_sequential
from slater_projected import _root,_matrix,_checked,_filled
from slater_sparse_ratios import incoming,jastrow_field,work_arrays,green_ratio
from unrestricted_observables import OrderAccumulator,measure_orders
from unrestricted_ansatz import Evaluation

@jit
def _two(s,x,n,green,index,i,k,j,l):
    """Simultaneous two-slot replacement with exact backflow and Jastrow.
    No two-point factorization. Both final destinations are empty at root.
    """
    src=np.array([i,j]);dst=np.array([k,l]);sites,b,nu=s[1],s[2],s[3]
    nf=len(x);ids=np.empty(nf,np.int64);cs=np.zeros((nf,4),np.complex128)
    rank=0;ch=np.array([i,j,k,l]);sg=np.array([-1.,-1.,1.,1.])
    for a,u in enumerate(x):
        if u==i or u==j:
            ids[rank]=a;rank+=1;continue
        delta=False
        for p in range(sites.shape[1]):
            for z in range(4):
                if sites[u,p]==ch[z] and b[u,p]!=0:
                    cs[rank,z]+=sg[z]*b[u,p];delta=True
        if delta:
            ids[rank]=a;rank+=1
    small=np.empty((rank,rank),np.complex128)
    n[i]=False;n[j]=False;n[k]=True;n[l]=True
    for a in range(rank):
        u=x[ids[a]]
        for bb in range(rank):
            c=ids[bb]
            if u==i or u==j:
                v=k if u==i else l
                value=green[v,c]
                for p in range(sites.shape[1]):
                    z=sites[v,p];value+=b[v,p]*((1. if n[z] else 0.)-nu)*green[z,c]
            else:
                value=1.+0j if a==bb else 0j
                for z in range(4):value+=cs[a,z]*green[ch[z],c]
            small[a,bb]=value
    n[i]=True;n[j]=True;n[k]=False;n[l]=False
    jm,jr=s[4],s[5];dj=0.
    for a,u in enumerate(ch):
        v=-nu*jr[u]
        for z in x:v+=jm[u,z]
        dj+=sg[a]*v
        for bb,z in enumerate(ch):dj+=.5*sg[a]*sg[bb]*jm[u,z]
    return np.linalg.det(small)*np.exp(dj)

@jit
def _weighted(s,constant,scale,den,coeff,a,x,n,green,index,safe,reverse,field,work,i,k,j,l):
    # For a healthy root use the exterior-product ratio. At exact/near
    # image nodes evaluate the signed target amplitude itself.
    valid_two=j<0 or (not n[k] and not n[l] and k!=l and i!=j)
    if safe and valid_two:
        r=green_ratio(s,x,n,green,index,reverse,field,work,i,k,j,l)
        if np.isfinite(r):return np.conj(a*r/den)
    y=x.copy();y[index[i]]=k
    if j>=0:y[index[j]]=l
    return np.conj(coeff*np.exp(_root(s,y,constant)-scale)/den)

@jit
def _corr(s,roots,logs,inverse,coeff,real,constant,sites,op,anchors,edges,weights,lc_only=False,gauge_mask=None,mirror_full=True):
    m,nt,ne=len(roots),len(sites),len(edges)
    nc=1 if lc_only else 4
    # For disjoint triangles all number-conserving bilinears commute.
    # With a complete anchor roster the ordered partner contribution can
    # be transposed exactly, *not* conjugated. Overlapping same-triangle
    # products and projected partial-anchor paths retain their order.
    mirror=(lc_only or mirror_full) and len(anchors)==nt
    if mirror:
        for ar,ti in enumerate(anchors):
            if ar!=ti:mirror=False
    means=np.zeros((m,nt,nc),np.complex128);hops=np.zeros((ne,2),np.complex128)
    gram=np.zeros((len(anchors),nc,nt,nc),np.complex128);js=np.zeros((m,3),np.complex128)
    reverse=incoming(s);work=work_arrays(reverse)
    for b,physical in enumerate(roots):
        amp,den,scale,_=_parts(logs[b],coeff,real)
        if den==0:raise ValueError('Projected node in Slater correlations')
        gp=_gauge_parity(physical) if gauge_mask is not None else 1
        for im,p in enumerate(inverse):
            if coeff[im]==0:continue
            signed=gauge_mask is not None and gauge_mask[im]
            coef0=coeff[im]*(-1 if gp<0 and signed else 1)
            x=p[physical];n=_filled(len(s[0]),x);index=np.full(len(n),-1,np.int64)
            for slot,i in enumerate(x):index[i]=slot
            a=_matrix(s,x,n);inv,safe=_checked(a)
            green=s[0]@inv if safe else np.empty((0,0),np.complex128)
            if not np.isfinite(logs[b,im].real):safe=False
            field=jastrow_field(s,x)
            contact=np.conj(amp[im]/den)
            single=np.zeros((nt,3,3),np.complex128);active=np.zeros((nt,3,3),np.bool_)
            for ti in range(nt):
                for bb in range(3):
                    i=p[sites[ti,bb]]
                    if index[i]<0:continue
                    for aa in range(3):
                        if lc_only and op[ti,aa,bb,0]==0:continue
                        k=p[sites[ti,aa]]
                        if i==k:value=contact
                        elif index[k]<0:value=_weighted(s,constant,scale,den,coef0,amp[im],x,n,green,index,safe,reverse,field,work,i,k,-1,-1)
                        else:continue
                        active[ti,aa,bb]=True;single[ti,aa,bb]=value
                        if real:value=complex(value.real,0.)
                        for c in range(nc):means[b,ti,c]+=op[ti,aa,bb,c]*value
            for ee in range(ne):
                for d in range(2):
                    k,i=p[edges[ee,d]],p[edges[ee,1-d]]
                    if index[i]>=0 and index[k]<0:
                        value=_weighted(s,constant,scale,den,coef0,amp[im],x,n,green,index,safe,reverse,field,work,i,k,-1,-1)
                        if signed:value *= _operator_gauge_sign(i,k)
                        hops[ee,d]+=weights[b]*(complex(value.real,0.) if real else value)
            for ar,ti in enumerate(anchors):
                for tj in range(nt):
                    if mirror and tj<ti:continue
                    for bb in range(3):
                        i=p[sites[ti,bb]]
                        for aa in range(3):
                            if lc_only and op[ti,aa,bb,0]==0:continue
                            k=p[sites[ti,aa]]
                            if ti!=tj and not active[ti,aa,bb]:continue
                            for dd in range(3):
                                j=p[sites[tj,dd]]
                                for cc in range(3):
                                    if not active[tj,cc,dd]:continue
                                    l=p[sites[tj,cc]]
                                    if ti!=tj:
                                        if i==k:value=single[tj,cc,dd]
                                        elif j==l:value=single[ti,aa,bb]
                                        else:value=_weighted(s,constant,scale,den,coef0,amp[im],x,n,green,index,safe,reverse,field,work,i,k,j,l)
                                    else:
                                        ii,kk,jj,ll=_sequential(index,i,k,j,l)
                                        if ii==-2:continue
                                        if ii==-1:value=contact
                                        else:value=_weighted(s,constant,scale,den,coef0,amp[im],x,n,green,index,safe,reverse,field,work,ii,kk,jj,ll)
                                    if real:value=complex(value.real,0.)
                                    for c in range(nc):
                                        v=op[ti,aa,bb,c]*value
                                        for d in range(nc):
                                            wv=weights[b]*v*op[tj,cc,dd,d]
                                            gram[ar,c,tj,d]+=wv
                                            if mirror and ti!=tj:gram[tj,d,ti,c]+=wv
                                    v=op[ti,aa,bb,0]*op[tj,cc,dd,0]*value
                                    if mirror and ti!=tj:
                                        v*=2.
                                    js[b,0]+=v
                                    sign=1 if sites[ti,0]%6//3==sites[tj,0]%6//3 else -1
                                    js[b,1]+=sign*v
                                    if ti==tj:js[b,2]+=v
    if len(anchors):js/=len(anchors)*nt
    return means,hops,gram,js

def measure_native(trial,theta,x,logs,sec,out,chains,subgroup=None,competition_only=False):
    st=perf_counter();t=trial;p=t.prepare(theta);s=parameters(p)
    w=np.ones(len(x))/len(x);acc=OrderAccumulator(t,w)
    sites,op,anchors,perms=plans(t,acc,sec.q is not None,subgroup)
    edges=np.empty((0,2),np.int64) if competition_only else np.asarray([(e.i,e.j) for e in t.g.edges],np.int64)
    def run(i):
        occ=x[i::chains].copy();ll=logs[i::chains].copy()
        uniq,first,idx,count=np.unique(occ,axis=0,return_index=True,return_inverse=True,return_counts=True)
        idx=idx.reshape(-1)
        def kernel(xx,logs,weights):
            args=(s,xx,logs,sec.inverse,sec.coeff,sec.real,p.jconstant,sites,op,anchors,edges,weights)
            return _corr(*args,competition_only,getattr(sec,'gauge_mask',None))
        if np.array_equal(ll,ll[first][idx]):
            a,b,c,d=kernel(uniq,ll[first],count/len(occ))
            return a[idx],b,c,d[idx]
        return kernel(occ,ll,np.ones(len(occ))/len(occ))
    r=_map(run,list(range(chains)),t.pf_threads);nt=len(sites);ns=t.g.Ns
    local=np.empty((len(x),nt,1 if competition_only else 4),complex);seconds=np.empty((len(x),3),complex)
    for i,(a,_,_,d) in enumerate(r):local[i::chains]=a;seconds[i::chains]=d
    gram=expand_gram(np.mean([a[2] for a in r],axis=0),anchors,perms,nt)
    gram=.5*(gram+gram.transpose(2,3,0,1).conj())
    n=np.zeros((len(x),ns));np.put_along_axis(n,x,1.,axis=1)
    acc.density=w@n;acc.nn=n.T@(w[:,None]*n)
    acc.jm=local[:,:,0].mean(0);acc.jj=gram[:,0,:,0]
    acc.jsamples=[local[:,:,0]];acc.jsecondsamples=seconds.real
    acc.chain_jj=np.asarray([expand_gram(a[2],anchors,perms,nt)[:,0,:,0] for a in r])
    acc.chain_jm=np.asarray([a[0][:,:,0].mean(0) for a in r])
    acc.consumed=len(x)
    num=n.reshape(len(n),-1,3).sum(axis=2);acc.triangle_probs=np.array([(num==k).mean() for k in range(4)])
    ev=Evaluation(x,np.zeros(len(x)),w,0.,np.zeros(len(x)),0.)
    if competition_only:
        from order_competition import competition_only_summary
        result=competition_only_summary(t,ev,acc,Path(out),chains)
    else:
        acc.rho=np.mean([a[1] for a in r],axis=0)
        order=np.argsort(sites[:,0]);acc.pm=local[:,order,1:].mean(0).ravel()
        acc.pp=gram[order][:,1:,order,1:].reshape(ns,ns)
        acc.bm=np.sum((acc.rho[:,0]+acc.rho[:,1])*t.star)/len(edges);acc.b2=None
        acc.measurement_name='slater_native_coherent_direct_operator_products'
        result=measure_orders(t,theta,ev,Path(out),chains=chains,pair_samples=0,accumulated=acc,pair_basis='off')
    result.update(correlation_measurement_seconds=perf_counter()-st,correlation_reference_triangles=len(anchors),correlation_image_probes=0)
    return result
