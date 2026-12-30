"""Exact incoming-support determinant ratios for single and double moves."""
import numpy as np
from fullpf_kernels import jit
from fullpf_transitions import incoming,jastrow_field,jastrow_change

@jit
def work_arrays(reverse):
    width=2+4*reverse[3]
    return np.empty(width,np.int64),np.empty((width,4),np.complex128),np.empty((width,width),np.complex128)

@jit
def changed_rows(reverse,index,src,dst,j,l,ids,coef):
    """Collect only occupied slots incident to changed density columns."""
    ptr,sources,weights,_=reverse
    ids[0]=index[src];rank=1;count=2 if j<0 else 4
    if j>=0:ids[1]=index[j];rank=2
    moved=rank;coef[:moved,:]=0.
    for h in range(count):
        u=src if h==0 else dst if h==1 else j if h==2 else l
        sign=-1. if h%2==0 else 1.
        for k in range(ptr[u],ptr[u+1]):
            slot=index[sources[k]]
            if slot<0 or slot==ids[0] or (moved==2 and slot==ids[1]):continue
            r=moved
            while r<rank and ids[r]!=slot:r+=1
            if r==rank:
                ids[rank]=slot;coef[rank,:]=0.;rank+=1
            coef[r,h]+=sign*weights[k]
    return rank

@jit
def small_det(a,n):
    if n==1:return a[0,0]
    if n==2:
        p=a[0,0]*a[1,1];q=a[0,1]*a[1,0];v=p-q
        scale=abs(p)+abs(q)
    elif n==3:
        p=a[0,0]*(a[1,1]*a[2,2]-a[1,2]*a[2,1])
        q=a[0,1]*(a[1,0]*a[2,2]-a[1,2]*a[2,0])
        r=a[0,2]*(a[1,0]*a[2,1]-a[1,1]*a[2,0])
        v=p-q+r
        scale=abs(a[0,0])*(abs(a[1,1]*a[2,2])+abs(a[1,2]*a[2,1]))+abs(a[0,1])*(abs(a[1,0]*a[2,2])+abs(a[1,2]*a[2,0]))+abs(a[0,2])*(abs(a[1,0]*a[2,1])+abs(a[1,1]*a[2,0]))
    else:return np.linalg.det(a[:n,:n])
    if not np.isfinite(v) or abs(v)<1.e-10*scale:return np.linalg.det(a[:n,:n])
    return v

@jit
def green_ratio(s,x,n,green,index,reverse,field,work,src,dst,j=-1,l=-1):
    """Slater det ratio from Q A^-1 and sparse changed orbital rows."""
    sites,b,nu=s[1],s[2],s[3]
    ids,coef,small=work
    rank=changed_rows(reverse,index,src,dst,j,l,ids,coef)
    n[src]=False;n[dst]=True
    if j>=0:n[j]=False;n[l]=True
    moved=1 if j<0 else 2
    for k in range(rank):
        for h in range(rank):
            c=ids[h]
            if k<moved:
                site=dst if k==0 else l
                val=green[site,c]
                for z in range(sites.shape[1]):
                    u=sites[site,z];val+=b[site,z]*((1. if n[u] else 0.)-nu)*green[u,c]
            else:
                val=(1. if k==h else 0.)+coef[k,0]*green[src,c]+coef[k,1]*green[dst,c]
                if j>=0:val+=coef[k,2]*green[j,c]+coef[k,3]*green[l,c]
            small[k,h]=val
    n[src]=True;n[dst]=False
    if j>=0:n[j]=True;n[l]=False
    return small_det(small,rank)*np.exp(jastrow_change(s[4],field,src,dst,j,l))
