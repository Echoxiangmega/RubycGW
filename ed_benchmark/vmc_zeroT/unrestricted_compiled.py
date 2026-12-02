"""Optional strict float64/complex128 kernels; NumPy remains the reference.

No fastmath, parallel reductions, precision reduction, or altered sampling.
Imports are lazy so an installation without Numba still runs normally.
"""
import importlib.util
import warnings
import numpy as np


def resolve_backend(requested):
    if requested not in ('auto','numpy','numba'):
        raise ValueError('kernel backend must be auto, numpy or numba')
    available = importlib.util.find_spec('numba') is not None
    if available and requested!='numpy':
        try:
            import numba  # Validate that its NumPy/LLVM dependencies import.
        except Exception as error:
            if requested=='numba':
                raise ImportError(f'Numba backend could not import: {error}') from error
            warnings.warn(f'Numba unavailable ({error}); using NumPy kernels',RuntimeWarning)
            available = False
    if requested=='numba' and not available:
        raise ImportError('Numba backend requested; install with: python -m pip install "numba>=0.59"')
    return 'numba' if available and requested!='numpy' else 'numpy'


_KERNELS = None


def kernels():
    global _KERNELS
    if _KERNELS is None:
        from numba import njit
        decorator = njit(cache=True,fastmath=False,error_model='numpy')
        pf = decorator(_logpf_one)
        batch = decorator(_logpf_many)
        proposal = decorator(_proposal)
        accept = decorator(_accept)
        rows = decorator(_matrix_rows)
        projection = decorator(_projection)
        tied = decorator(_tied_derivatives)
        full_derivatives = decorator(_full_pf_derivatives)
        # Compiled functions refer to these dispatchers by module globals.
        globals()['_pf_one_jit'] = pf
        globals()['_pf_many_jit'] = batch
        _KERNELS = (batch,proposal,accept,rows,projection,tied,full_derivatives)
    return _KERNELS


def _logpf_one(matrix):
    a = matrix.copy()
    n = len(a)
    value = 0j
    tiny = np.finfo(np.float64).tiny
    for k in range(0,n,2):
        pivot = k+1
        best = abs(a[k,pivot])
        for j in range(k+2,n):
            candidate = abs(a[k,j])
            if candidate>best:
                best = candidate; pivot = j
        if best<=tiny:
            return complex(-np.inf,0.)
        if not np.isfinite(best):
            return complex(np.nan,np.nan)
        if pivot != k+1:
            for j in range(n):
                a[k+1,j],a[pivot,j] = a[pivot,j],a[k+1,j]
            for i in range(n):
                a[i,k+1],a[i,pivot] = a[i,pivot],a[i,k+1]
            value += 1j*np.pi
        p = a[k,k+1]
        value += np.log(p)
        for i in range(k+2,n):
            for j in range(i+1,n):
                a[i,j] += (a[k+1,i]*a[k,j]-a[k,i]*a[k+1,j])/p
                a[j,i] = -a[i,j]
    return value


def _logpf_many(matrices):
    out = np.empty(len(matrices),np.complex128)
    for b in range(len(matrices)):
        out[b] = _pf_one_jit(matrices[b])
    return out


def _proposal(f,bmat,targets,bweights,nu,all_occ,all_inv,projection,column_order,filled,
              roots,src,dst,need_update):
    batch = len(roots)
    nf = all_occ.shape[1]
    counts = np.zeros(batch,np.int64)
    position = np.empty(batch,np.int64)
    changed = np.zeros((batch,nf),np.bool_)
    target = np.empty((batch,nf),np.int64)
    rank = 0
    for b in range(batch):
        found = 0
        for j in range(nf):
            site = all_occ[roots[b],j]
            if site==dst[b]:raise ValueError('A hop must add an empty site')
            moved = site==src[b]
            if moved:found += 1;position[b] = j
            changed[b,j] = moved or bmat[site,src[b]]!=0 or bmat[site,dst[b]]!=0
            counts[b] += int(changed[b,j])
            target[b,j] = dst[b] if moved else site
        if found!=1:raise ValueError('A hop must remove an occupied site')
        rank = max(rank,counts[b])
    select = np.zeros((batch,rank),np.int64)
    valid = np.zeros((batch,rank),np.bool_)
    for b in range(batch):
        slot = 0
        for j in range(nf):
            if changed[b,j]:
                select[b,slot] = j;valid[b,slot] = True;slot += 1
    width = targets.shape[1]
    size = 2*width
    support = np.empty((batch,size),np.int64)
    coeff = np.zeros((batch,rank,size),np.complex128)
    delta = np.zeros((batch,rank,nf),np.complex128)
    small = np.zeros((batch,2*rank,2*rank),np.complex128)
    inv_u = np.zeros((batch,nf,2*rank),np.complex128) if need_update else np.empty((0,0,0),np.complex128)
    ratio = np.empty(batch,np.complex128)
    denominator = (-1.)**(rank*(rank+1)//2)
    for b in range(batch):
        root = roots[b]
        for p in range(width):
            support[b,p] = targets[src[b],p]
            support[b,width+p] = targets[dst[b],p]
        for i in range(rank):
            if not valid[b,i]:continue
            site = all_occ[root,select[b,i]]
            if site==src[b]:
                for p in range(width):
                    old = support[b,p];new = support[b,width+p]
                    oldn = 1. if filled[root,old] else 0.
                    newn = (1. if filled[root,new] else 0.)-(1. if new==src[b] else 0.)+(1. if new==dst[b] else 0.)
                    coeff[b,i,p] = -bweights[src[b],p]*(oldn-nu)-(1. if p==0 else 0.)
                    coeff[b,i,width+p] = bweights[dst[b],p]*(newn-nu)+(1. if p==0 else 0.)
            else:
                coeff[b,i,0] = -bmat[site,src[b]]
                coeff[b,i,width] = bmat[site,dst[b]]
            for p in range(size):
                if coeff[b,i,p] != 0:
                    value = coeff[b,i,p]
                    for j in range(nf):
                        delta[b,i,j] += value*projection[root,support[b,p],column_order[root,j]]
        block = np.zeros((rank,rank),np.complex128)
        for i in range(rank):
            if not valid[b,i]:continue
            for j in range(rank):
                if valid[b,j]:block[i,j] = delta[b,i,select[b,j]]
        for i in range(rank):
            if not valid[b,i]:continue
            delta[b,i,select[b,i]] = 0.
            for j in range(i+1,rank):
                if not valid[b,j]:continue
                quadratic = 0j
                for p in range(size):
                    if coeff[b,i,p]==0:continue
                    for q in range(size):
                        if coeff[b,j,q]!=0:
                            quadratic += coeff[b,i,p]*f[support[b,p],support[b,q]]*coeff[b,j,q]
                v = .5*(block[i,j]-block[j,i]+quadratic)
                delta[b,i,select[b,j]] = v
                delta[b,j,select[b,i]] = -v
        dinv = np.zeros((rank,nf),np.complex128)
        for i in range(rank):
            if not valid[b,i]:continue
            for k in range(nf):
                value = delta[b,i,k]
                if value!=0:
                    for j in range(nf):dinv[i,j] += value*all_inv[root,k,j]
        for i in range(rank):
            for j in range(rank):
                if valid[b,i] and valid[b,j]:
                    small[b,i,j] = all_inv[root,select[b,i],select[b,j]]
                cross = (dinv[i,select[b,j]] if valid[b,j] else 0j)+(1. if i==j else 0.)
                small[b,rank+i,j] = cross
                small[b,j,rank+i] = -cross
                v = 0j
                for k in range(nf):v += dinv[i,k]*delta[b,j,k]
                small[b,rank+i,rank+j] = v
        for i in range(2*rank):
            small[b,i,i] = 0.
            for j in range(i+1,2*rank):
                v = .5*(small[b,i,j]-small[b,j,i])
                small[b,i,j] = v;small[b,j,i] = -v
        ratio[b] = denominator*np.exp(_pf_one_jit(small[b]))
        if need_update:
            for j in range(nf):
                for i in range(rank):
                    inv_u[b,j,i] = all_inv[root,j,select[b,i]] if valid[b,i] else 0j
                    inv_u[b,j,rank+i] = -dinv[i,j]
    return target,select,valid,delta,support,coeff,small,inv_u,ratio


def _accept(a,inverse,projection,column_order,f,roots,ids,order,select,valid,d,
            inv_u,small,support,coeff):
    nf = a.shape[1]
    for k in range(len(roots)):
        root,b = roots[k],ids[k]
        w = inv_u[b]
        solve = np.linalg.solve(small[b],np.ascontiguousarray(w.T))
        new_inverse = inverse[root]+w@solve
        new_a = a[root].copy()
        for slot in range(select.shape[1]):
            if not valid[b,slot]:continue
            row = select[b,slot]
            for j in range(nf):
                new_a[row,j] += d[b,slot,j]
                new_a[j,row] -= d[b,slot,j]
        for i in range(nf):
            oi = order[k,i]
            for j in range(nf):
                oj = order[k,j]
                a[root,i,j] = .5*(new_a[oi,oj]-new_a[oj,oi])
                inverse[root,i,j] = .5*(new_inverse[oi,oj]-new_inverse[oj,oi])
        for slot in range(select.shape[1]):
            if not valid[b,slot]:continue
            column = column_order[root,select[b,slot]]
            df = np.zeros(f.shape[0],np.complex128)
            for q in range(support.shape[1]):
                if coeff[b,slot,q]!=0:
                    value = coeff[b,slot,q]
                    for i in range(f.shape[0]):df[i] += f[i,support[b,q]]*value
            for i in range(f.shape[0]):projection[root,i,column] += df[i]
        old_order = column_order[root].copy()
        for i in range(nf):column_order[root,i] = old_order[order[k,i]]


def _matrix_rows(f,targets,bweights,nu,occ):
    batch,nf = occ.shape
    width = targets.shape[1]
    a = np.zeros((batch,nf,nf),np.complex128)
    for b in range(batch):
        filled = np.zeros(f.shape[0],np.bool_)
        for i in range(nf):filled[occ[b,i]] = True
        coeff = np.empty((nf,width),np.complex128)
        for i in range(nf):
            site = occ[b,i]
            for p in range(width):
                coeff[i,p] = bweights[site,p]*((1. if filled[targets[site,p]] else 0.)-nu)+(1. if p==0 else 0.)
        for i in range(nf):
            for j in range(i+1,nf):
                value = 0j
                for p in range(width):
                    if coeff[i,p]==0:continue
                    inner = 0j
                    for q in range(width):
                        if coeff[j,q]!=0:
                            inner += f[targets[occ[b,i],p],targets[occ[b,j],q]]*coeff[j,q]
                    value += coeff[i,p]*inner
                a[b,i,j] = value;a[b,j,i] = -value
    return a


def _projection(f,targets,bweights,nu,occ):
    batch,nf = occ.shape
    ns,width = targets.shape
    projected = np.zeros((batch,ns,nf),np.complex128)
    a = np.zeros((batch,nf,nf),np.complex128)
    for b in range(batch):
        filled = np.zeros(ns,np.bool_)
        for j in range(nf):filled[occ[b,j]] = True
        coeff = np.empty((nf,width),np.complex128)
        for j in range(nf):
            site = occ[b,j]
            for p in range(width):
                coeff[j,p] = bweights[site,p]*((1. if filled[targets[site,p]] else 0.)-nu)+(1. if p==0 else 0.)
            for i in range(ns):
                v = 0j
                for p in range(width):
                    if coeff[j,p]!=0:v += f[i,targets[site,p]]*coeff[j,p]
                projected[b,i,j] = v
        for i in range(nf):
            for j in range(i+1,nf):
                value = 0j
                for p in range(width):value += coeff[i,p]*projected[b,targets[occ[b,i],p],j]
                a[b,i,j] = value;a[b,j,i] = -value
    return projected,a


def _tied_derivatives(c,r,occ,targets,target_valid,signed_orbit,norb):
    """Accumulate exactly the same upper triangle of R.T c R into tied F.

    Sum both occupied indices, without assuming numerically perfect skewness
    of c. Skip only structural zeros of R and antisymmetry-forbidden entries.
    """
    batch,nf = occ.shape
    width = targets.shape[1]
    out = np.zeros((batch,norb),np.complex128)
    for b in range(batch):
        for i in range(nf):
            for j in range(nf):
                value = c[b,i,j]
                if value==0:continue
                for p in range(width):
                    if not target_valid[occ[b,i],p]:continue
                    a = targets[occ[b,i],p]
                    ra = r[b,i,a]
                    if ra==0:continue
                    for q in range(width):
                        if not target_valid[occ[b,j],q]:continue
                        d = targets[occ[b,j],q]
                        if a>=d:continue
                        index = signed_orbit[a,d]
                        if index==0:continue
                        rb = r[b,j,d]
                        if rb==0:continue
                        contribution = ra*value*rb
                        if index>0:out[b,index-1] += contribution
                        else:out[b,-index-1] -= contribution
    return out


def _full_pf_derivatives(c,projected,occ,targets,bweights,nu,bmats,jmats,jrows,jconstants):
    """Full-space derivatives using every structurally nonzero backflow entry.

    Evaluate upper(R.T c R), c:(dR F R.T), and Jastrow features without
    dense R.T c R or dR F products. No truncation, skew approximation, or
    precision change is made. Keep the dense Python path as a reference.
    """
    batch,nf = occ.shape
    ns,width = targets.shape
    z = np.zeros((batch,ns*(ns-1)//2),np.complex128)
    eta = np.zeros((batch,len(bmats)),np.complex128)
    features = np.empty((batch,len(jmats)),np.float64)
    for b in range(batch):
        filled = np.zeros(ns,np.bool_)
        for i in range(nf):filled[occ[b,i]] = True
        coeff = np.empty((nf,width),np.complex128)
        for i in range(nf):
            site = occ[b,i]
            for p in range(width):
                a = targets[site,p]
                dn = (1. if filled[a] else 0.)-nu
                coeff[i,p] = bweights[site,p]*dn+(1. if p==0 else 0.)
                # A coefficient can currently be zero while its eta derivative
                # is nonzero (notably at the initial zero-backflow state).
                inner = 0j
                for j in range(nf):inner += c[b,i,j]*projected[b,a,j]
                for k in range(len(bmats)):
                    eta[b,k] += bmats[k,site,a]*dn*inner
        for i in range(nf):
            for j in range(nf):
                value = c[b,i,j]
                if value==0:continue
                for p in range(width):
                    left = coeff[i,p]
                    if left==0:continue
                    a = targets[occ[b,i],p]
                    for q in range(width):
                        right = coeff[j,q]
                        if right==0:continue
                        d = targets[occ[b,j],q]
                        if a<d:
                            index = a*(2*ns-a-1)//2+d-a-1
                            z[b,index] += left*value*right
        for k in range(len(jmats)):
            value = jconstants[k]
            for i in range(nf):
                site = occ[b,i]
                value -= nu*jrows[k,site]
                for j in range(nf):value += .5*jmats[k,site,occ[b,j]]
            features[b,k] = value
    return z,features,eta
