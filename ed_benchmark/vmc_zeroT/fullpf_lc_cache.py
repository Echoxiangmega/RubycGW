"""Exact reuse of one-hop Pfaffian factors in disjoint triangle-current products.

For D R = U V.T the small skew matrix is the one used by transition_minor.
Two separated hops add their single-hop orbital changes exactly. Reorder to
the original joint particle-response order and retain the two already
computed self blocks, forming only the cross blocks. Preserve the original
joint rank order and complex summation order to avoid extra roundoff. If endpoints are
neighbors in the orbital map, do not assume additivity.
"""
import numpy as np
from fullpf_transitions import jit,small_pf_value,_pf_inplace

@jit
def make_cache(s,reverse,count):
    maxu=reverse[-1]
    w=s[1].shape[1]
    return (np.zeros(count,np.int64),np.empty((count,3,maxu),np.int64),
            np.empty((count,3,maxu),np.complex128),np.empty((count,3),np.int64),
            np.empty((count,3,2*w),np.int64),np.empty((count,3,2*w),np.complex128),
            np.empty((count,3),np.int64),np.empty((count,6,6),np.complex128))

@jit
def cache_single(s,reverse,index,r,inv,gt,h,i,k,cache,tag):
    ranks,cui,cuc,cun,cvi,cvc,cvn,cm=cache
    ui,uc,un,vi,vc,vn,small=cui[tag],cuc[tag],cun[tag],cvi[tag],cvc[tag],cvn[tag],cm[tag]
    sites,weights,nu=s[1],s[2],s[3]
    ptr,sources,values,_=reverse
    slot=index[i]
    ui[0,0],uc[0,0],un[0]=slot,1.,1
    p=0
    for t in range(sites.shape[1]):
        if r[slot,t]!=0.:
            vi[0,p],vc[0,p]=sites[i,t],-r[slot,t]
            p+=1
        u=sites[k,t]
        occ=(u==k or (index[u]>=0 and u!=i))
        val=weights[k,t]*((1. if occ else 0.)-nu)+(1. if t==0 else 0.)
        if val!=0.:
            vi[0,p],vc[0,p]=u,val
            p+=1
    vn[0]=p
    rank=1
    for z in range(2):
        u=i if z==0 else k
        q=0
        for off in range(ptr[u],ptr[u+1]):
            site=sources[off]
            if index[site]>=0 and site!=i:
                ui[rank,q]=index[site]
                uc[rank,q]=values[off] if z else -values[off]
                q+=1
        if q:
            un[rank],vn[rank]=q,1
            vi[rank,0],vc[rank,0]=u,1.
            rank+=1
    ranks[tag]=rank
    for a in range(rank):
        for b in range(rank):
            m=-1.+0j if a==b else 0j
            # Same ordered contractions as transition_minor.
            for p in range(un[a]):
                val=0j;row=ui[a,p]
                for q in range(vn[b]):
                    val+=gt[row,vi[b,q]]*vc[b,q]
                m-=val*uc[a,p]
            small[a,rank+b]=m
        for b in range(a+1,rank):
            m=0j
            for p in range(un[a]):
                for q in range(un[b]):
                    m+=uc[a,p]*inv[ui[a,p],ui[b,q]]*uc[b,q]
            small[a,b]=m
            m=0j
            for p in range(vn[a]):
                val=0j;row=vi[a,p]
                for q in range(vn[b]):
                    col=vi[b,q]
                    val+=(h[row,col]-h[col,row])*vc[b,q]
                m+=vc[a,p]*val
            small[rank+a,rank+b]=.5*m
    if rank==1:
        return -small[0,1]
    if rank==2:
        return small[0,2]*small[1,3]-small[0,3]*small[1,2]-small[0,1]*small[2,3]
    value,safe=small_pf_value(small,6)
    # Unsafe polynomial retains the cached block for later pair use,
    # but the caller recomputes the robust single-hop value.
    return value if safe else complex(np.nan,0.)

@jit
def additive(s,i,k,j,l):
    sites=s[1]
    for endpoint in (i,k):
        for u in sites[endpoint]:
            if u==j or u==l:return False
    for endpoint in (j,l):
        for u in sites[endpoint]:
            if u==i or u==k:return False
    return True

@jit
def pair_cached(s,inv,gt,h,cache,tag1,tag2,small):
    ranks,ui,uc,un,vi,vc,vn,cm=cache
    n,m=ranks[tag1],ranks[tag2]
    assert n>0 and m>0
    rank=n+m
    # Preserve transition_minor's original joint order exactly: two
    # moving slots first, then the response columns in endpoint order.
    # Different skew pivot order can lose accuracy in nearly singular
    # determinant-like pairing states even if the Pfaffian is unchanged
    # algebraically.
    tags=np.empty(6,np.int64)
    pos=np.empty(6,np.int64)
    tags[0],tags[1],pos[0],pos[1]=tag1,tag2,0,0
    count=2
    for k in range(1,n):
        tags[count],pos[count]=tag1,k
        count+=1
    for k in range(1,m):
        tags[count],pos[count]=tag2,k
        count+=1
    for a in range(rank):
        ta,aa=tags[a],pos[a]
        for b in range(rank):
            tb,bb=tags[b],pos[b]
            if ta==tb:
                small[a,rank+b]=cm[ta,aa,ranks[ta]+bb]
            else:
                value0=0j
                for p in range(un[ta,aa]):
                    value=0j;row=ui[ta,aa,p]
                    for q in range(vn[tb,bb]):
                        value+=gt[row,vi[tb,bb,q]]*vc[tb,bb,q]
                    value0-=value*uc[ta,aa,p]
                small[a,rank+b]=value0
        for b in range(a+1,rank):
            tb,bb=tags[b],pos[b]
            if ta==tb:
                small[a,b]=cm[ta,aa,bb]
                small[rank+a,rank+b]=cm[ta,ranks[ta]+aa,ranks[ta]+bb]
            else:
                z=0j
                for p in range(un[ta,aa]):
                    for q in range(un[tb,bb]):
                        z+=uc[ta,aa,p]*inv[ui[ta,aa,p],ui[tb,bb,q]]*uc[tb,bb,q]
                small[a,b]=z
                z=0j
                for p in range(vn[ta,aa]):
                    value=0j;row=vi[ta,aa,p]
                    for q in range(vn[tb,bb]):
                        col=vi[tb,bb,q]
                        value+=(h[row,col]-h[col,row])*vc[tb,bb,q]
                    z+=vc[ta,aa,p]*value
                small[rank+a,rank+b]=.5*z
    if rank==2:
        return small[0,2]*small[1,3]-small[0,3]*small[1,2]-small[0,1]*small[2,3]
    sign=-1. if rank*(rank+1)//2%2 else 1.
    if rank==3:
        value,safe=small_pf_value(small,6)
        if safe:return sign*value
    return sign*_pf_inplace(small,2*rank)
