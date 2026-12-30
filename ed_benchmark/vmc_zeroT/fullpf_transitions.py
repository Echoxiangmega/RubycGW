"""Sparse rank-bounded moves for normal and two-particle estimators.

One slot replacement changes one row and at most two columns of the
orbital map R. For two replacements the bound is six. Use sparse U,V in
R' = R + U V.T. This also handles overlaps and exchanged particle slots.
"""
from numba import njit
import numpy as np

jit = njit(cache=True,nogil=True,fastmath=False,error_model='numpy')


@jit
def incoming(s):
    """CSR by affected site. No assumption that the backflow map is symmetric."""
    targets, weights = s[1],s[2]
    counts = np.zeros(len(targets),np.int64)
    for i in range(len(targets)):
        for t in range(targets.shape[1]):
            if weights[i,t] != 0.:
                counts[targets[i,t]] += 1
    ptr = np.zeros(len(targets)+1,np.int64)
    ptr[1:] = np.cumsum(counts)
    source = np.empty(ptr[-1],np.int64)
    weight = np.empty(ptr[-1],np.complex128)
    insert = ptr[:-1].copy()
    for i in range(len(targets)):
        for t in range(targets.shape[1]):
            u = targets[i,t]
            if weights[i,t] != 0.:
                pos = insert[u]
                source[pos],weight[pos] = i,weights[i,t]
                insert[u] += 1
    return ptr,source,weight,max(1,counts.max())


@jit
def workspace(s, reverse):
    """Reuse one scratch area for the entire sample batch."""
    max_u = reverse[-1]
    return (np.empty((6,max_u),np.int64),np.empty((6,max_u),np.complex128),
            np.empty(6,np.int64),np.empty((6,2*s[1].shape[1]),np.int64),
            np.empty((6,2*s[1].shape[1]),np.complex128),np.empty(6,np.int64),
            np.empty((12,12),np.complex128))


@jit
def jastrow_field(s,x):
    nu,j,rows = s[3],s[4],s[5]
    field = -nu*rows
    for i in x:
        for k in range(len(rows)):
            field[k] += j[i,k]
    return field


@jit
def jastrow_change(j,field,i,k,jj,l):
    """dn.T J(n-nu) + dn.T J dn / 2. Contacts need no special cases."""
    delta = field[k]-field[i]+.5*(j[i,i]+j[k,k])-j[i,k]
    if jj >= 0:
        delta += field[l]-field[jj]+.5*(j[jj,jj]+j[l,l])-j[jj,l]
        delta += j[i,jj]-j[i,l]-j[k,jj]+j[k,l]
    return delta


@jit
def _pf_inplace(a,n):
    """Pivot the active leading block. Only its upper triangle is read."""
    result = 1.+0j
    for k in range(0,n,2):
        pivot = k+1
        norm = abs(a[k,pivot])
        for j in range(k+2,n):
            v = abs(a[k,j])
            if v > norm:
                norm,pivot = v,j
        if not np.isfinite(norm) or norm <= np.finfo(np.float64).tiny:
            return complex(np.nan,0.)
        if pivot != k+1:
            result = -result
            a[k,k+1],a[k,pivot] = a[k,pivot],a[k,k+1]
            for j in range(k+2,pivot):
                a[k+1,j],a[j,pivot] = -a[j,pivot],-a[k+1,j]
            a[k+1,pivot] = -a[k+1,pivot]
            for j in range(pivot+1,n):
                a[k+1,j],a[pivot,j] = a[pivot,j],a[k+1,j]
        p = a[k,k+1]
        result *= p
        for i in range(k+2,n):
            u,v = a[k+1,i]/p,a[k,i]/p
            for j in range(i+1,n):
                a[i,j] += u*a[k,j]-v*a[k+1,j]
    return result


@jit
def _pf4(a,i,j,k,l):
    return a[i,j]*a[k,l]-a[i,k]*a[j,l]+a[i,l]*a[j,k]


@jit
def small_pf_value(a,n):
    """Direct Pfaffian for a 4x4 or 6x6 leading block; do not mutate A.

    A rank-three move needs only the 15 triple products of a six-by-six
    Pfaffian. Avoid complex pivots/divisions on well-scaled minors. For
    cancellation, extreme scales, or nonfinite values use the old pivoted
    evaluation in the caller. The conservative max-entry guard bounds the
    scale of every polynomial term, not merely the final cancellation.
    """
    if n == 4:
        value = _pf4(a,0,1,2,3)
    elif n == 6:
        value = (_pf4(a,2,3,4,5)*a[0,1]-_pf4(a,1,3,4,5)*a[0,2]
                 +_pf4(a,1,2,4,5)*a[0,3]-_pf4(a,1,2,3,5)*a[0,4]
                 +_pf4(a,1,2,3,4)*a[0,5])
    else:
        return 0j,False
    largest = 0.
    for i in range(n-1):
        for j in range(i+1,n):
            z = a[i,j]
            largest = max(largest,abs(z.real)+abs(z.imag))
    if not np.isfinite(value) or not 1.e-90 < largest < 1.e90:
        return value,False
    scale = largest*largest
    if n == 6:
        scale *= largest
    return value,abs(value.real)+abs(value.imag) >= 1.e-4*scale


@jit
def transition_minor(s, reverse, work, index, r, inv, gt, h, i, k, j, l):
    """Ratio in particle-slot order for i->k and optionally j->l.

    For P=F R.T, gt=(P A^-1).T and h=F+gt.T P.T, gather blocks
    U.T inv U, -(I+V.T gt.T U).T, V.T h V of the Pfaffian lemma.
    """
    sites,weights,nu = s[1],s[2],s[3]
    if sites.shape[1] == 1:
        a = index[i]
        if j < 0:
            return gt[a,k]
        b = index[j]
        return gt[a,k]*gt[b,l]-gt[a,l]*gt[b,k]-.5*inv[a,b]*(h[k,l]-h[l,k])
    ui,uc,un,vi,vc,vn,small = work
    ptr,sources,values,_ = reverse
    moves = 1 if j < 0 else 2
    for z in range(moves):
        src,dst = (i,k) if z==0 else (j,l)
        slot = index[src]
        ui[z,0],uc[z,0],un[z] = slot,1.,1
        p = 0
        for t in range(sites.shape[1]):
            if r[slot,t] != 0.:
                vi[z,p],vc[z,p] = sites[src,t],-r[slot,t]
                p += 1
            u = sites[dst,t]
            occupied = (u==k or u==l or (index[u]>=0 and u!=i and u!=j))
            val = weights[dst,t]*((1. if occupied else 0.)-nu)+(1. if t==0 else 0.)
            if val != 0.:
                vi[z,p],vc[z,p] = u,val
                p += 1
        vn[z] = p
    # Other slots respond only to occupations that really changed.
    rank = moves
    for z in range(2*moves):
        u = (i if z==0 else k) if z<2 else (j if z==2 else l)
        if (u==i or u==j) and (u==k or u==l):
            continue
        q = 0
        for off in range(ptr[u],ptr[u+1]):
            site = sources[off]
            if index[site]>=0 and site!=i and site!=j:
                ui[rank,q] = index[site]
                uc[rank,q] = values[off] if z%2 else -values[off]
                q += 1
        if q:
            un[rank],vn[rank] = q,1
            vi[rank,0],vc[rank,0] = u,1.
            rank += 1
    for a in range(rank):
        # Fill the upper triangle. U and V are complex, with no conjugation.
        for b in range(rank):
            m = -1.+0j if a==b else 0j
            for p in range(un[a]):
                value = 0j
                row = ui[a,p]
                for q in range(vn[b]):
                    value += gt[row,vi[b,q]]*vc[b,q]
                m -= value*uc[a,p]
            small[a,rank+b] = m
        for b in range(a+1,rank):
            m = 0j
            for p in range(un[a]):
                for q in range(un[b]):
                    m += uc[a,p]*inv[ui[a,p],ui[b,q]]*uc[b,q]
            small[a,b] = m
            m = 0j
            for p in range(vn[a]):
                value = 0j
                row = vi[a,p]
                for q in range(vn[b]):
                    col = vi[b,q]
                    value += (h[row,col]-h[col,row])*vc[b,q]
                m += vc[a,p]*value
            small[rank+a,rank+b] = .5*m
    if rank == 1:
        return -small[0,1]
    if rank == 2:
        return small[0,2]*small[1,3]-small[0,3]*small[1,2]-small[0,1]*small[2,3]
    sign = -1. if rank*(rank+1)//2 % 2 else 1.
    if rank == 3:
        value,safe = small_pf_value(small,6)
        if safe:
            return sign*value
    return sign*_pf_inplace(small,2*rank)
