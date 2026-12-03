"""Exact simultaneous two-particle ratios for pair-correlation measurements.

Replacement order is kept until the operator sign is applied. No intermediate
wavefunction, inverse update, spatial cutoff or precision reduction is used.
"""
import numpy as np


_KERNELS=None


def pair_kernels():
    global _KERNELS
    if _KERNELS is None:
        from numba import njit
        import unrestricted_compiled as compiled
        compiled.kernels()
        globals()['_small_pf']=compiled._pf_one_jit
        options=dict(cache=True,fastmath=False,error_model='numpy')
        _KERNELS=(njit(**options)(_operator_targets),njit(**options)(_projected_ratios))
    return _KERNELS


def _operator_targets(occ,terms,ns):
    """Apply c_l^dag c_k^dag c_i c_j, retaining a two-row replacement basis."""
    batch,nf=occ.shape
    valid=np.zeros((batch,len(terms)),np.bool_)
    signs=np.ones((batch,len(terms)),np.int64)
    count=0
    for b in range(batch):
        filled=np.zeros(ns,np.int64)
        for site in occ[b]:filled[site]=1
        prefix=np.zeros(ns+1,np.int64)
        for site in range(ns):prefix[site+1]=prefix[site]+filled[site]
        for t in range(len(terms)):
            k,l,i,j=terms[t]
            sites=(j,i,k,l);change=(-1,-1,1,1)
            good=True;sign=1
            for p in range(4):
                site=sites[p];n=filled[site];below=prefix[site]
                for q in range(p):
                    if sites[q]==site:n+=change[q]
                    if sites[q]<site:below+=change[q]
                if (change[p]==-1 and n!=1) or (change[p]==1 and n!=0):
                    good=False;break
                if below%2:sign=-sign
            if good:valid[b,t]=True;signs[b,t]=sign;count+=1
    targets=np.empty((count,nf),np.int64)
    roots=np.empty(count,np.int64);indices=np.empty(count,np.int64)
    phases=np.empty(count,np.int64);out=0
    for b in range(batch):
        filled=np.zeros(ns,np.bool_)
        for site in occ[b]:filled[site]=True
        for t in range(len(terms)):
            if not valid[b,t]:continue
            k,l,i,j=terms[t]
            removed=np.empty(2,np.int64);added=np.empty(2,np.int64)
            nr=0;na=0
            # Repeated creator/annihilator indices have already failed above.
            for site in (i,j):
                if site!=k and site!=l:removed[nr]=site;nr+=1
            for site in (k,l):
                if not filled[site]:added[na]=site;na+=1
            if nr!=na:raise ValueError('Nonconserving pair transition')
            if na==2 and added[0]>added[1]:added[0],added[1]=added[1],added[0]
            moved=np.empty(2,np.int64);nmove=0
            for p in range(nf):
                targets[out,p]=occ[b,p]
                for q in range(nr):
                    if occ[b,p]==removed[q]:moved[nmove]=p;nmove+=1
            for p in range(nmove):targets[out,moved[p]]=added[p]
            # Only pairs involving replaced rows can invert a sorted root.
            parity=0
            for p in range(nmove):
                slot=moved[p]
                for q in range(nf):
                    if q==slot:continue
                    if q<slot and nmove==2 and q==moved[0]:continue
                    if ((q<slot and targets[out,q]>targets[out,slot]) or
                        (q>slot and targets[out,slot]>targets[out,q])):parity^=1
            roots[out]=b;indices[out]=t;phases[out]=signs[b,t]*(1-2*parity);out+=1
    return targets,roots,indices,phases


class PairCache:
    def __init__(self,prepared,occ):
        self.p=prepared
        self.root=prepared.root_cache(occ)
        self.ratio_count=0;self.fallback_count=0

    def ratios(self,roots,target):
        """psi(target)/psi(root), with target in an unsorted replacement basis."""
        roots=np.asarray(roots,int);target=np.asarray(target,int)
        if not len(roots):return np.empty(0,complex)
        c=self.root;p=self.p;occ=c.occ[roots]
        moved=occ!=target
        if np.any(moved.sum(axis=1)>2):raise ValueError('At most two occupied rows may be replaced')
        if c.projected is not None and p.trial.kernel_backend=='numba':
            ratio,finite=pair_kernels()[1](p.matrix,p.bmatrix,p.trial.btargets,p.bweights,p.nu,
                c.occ,c.inv,c.projected,c.column_order,c.filled,roots,target,p.jmat,p.jrows,p.has_jastrow)
        else:
            ratio,finite=self._numpy_ratios(roots,target,moved)
        ratio[~moved.any(axis=1)]=1.
        safe=c.safe[roots]&finite&np.isfinite(ratio)
        bad=np.flatnonzero(~safe)
        if len(bad):ratio[bad]=c._full_ratios(roots[bad],target[bad])
        self.ratio_count+=len(roots);self.fallback_count+=len(bad)
        return ratio

    def _numpy_ratios(self,roots,target,moved):
        c=self.root;p=self.p;occ=c.occ[roots]
        batch,nf=occ.shape
        changed=moved.copy()
        for b in range(batch):
            for slot in np.flatnonzero(moved[b]):
                if p.has_backflow:
                    changed[b]|=(p.bmatrix[occ[b],occ[b,slot]]!=0)|(p.bmatrix[occ[b],target[b,slot]]!=0)
        counts=changed.sum(axis=1);rank=int(counts.max())
        if rank==0:return np.ones(batch,complex),np.ones(batch,bool)
        select=np.zeros((batch,rank),int);valid=np.arange(rank)[None,:]<counts[:,None]
        for b in range(batch):select[b,:counts[b]]=np.flatnonzero(changed[b])
        # NumPy reference builds selected target rows only; the compiled Pf
        # path below reuses F R.T and never builds the transformed target.
        delta=p.matrix_rows(target,select)-c.a[roots[:,None],select]
        delta*=valid[:,:,None]
        inverse=c.inv[roots]
        col=inverse[np.arange(batch)[:,None,None],np.arange(nf)[None,:,None],select[:,None,:]]*valid[:,None,:]
        if c.pf:
            block=delta[np.arange(batch)[:,None,None],np.arange(rank)[None,:,None],select[:,None,:]].copy()
            b,i,j=np.nonzero(valid[:,:,None]&valid[:,None,:])
            delta[b,i,select[b,j]]=.25*(block[b,i,j]-block[b,j,i])
            dinv=delta@inverse
            cross=dinv[np.arange(batch)[:,None,None],np.arange(rank)[None,:,None],select[:,None,:]]*valid[:,None,:]+np.eye(rank)
            small=np.zeros((batch,2*rank,2*rank),complex)
            small[:,:rank,:rank]=inverse[np.arange(batch)[:,None,None],select[:,:,None],select[:,None,:]]*valid[:,:,None]*valid[:,None,:]
            small[:,rank:,:rank]=cross;small[:,:rank,rank:]=-cross.swapaxes(1,2)
            small[:,rank:,rank:]=dinv@delta.swapaxes(1,2)
            small=.5*(small-small.swapaxes(1,2))
            ratio=(-1.)**(rank*(rank+1)//2)*np.exp(p.trial.pfaffian_log(small))
        else:
            small=np.eye(rank)+delta@col
            sign,logs=np.linalg.slogdet(small);ratio=sign*np.exp(logs)
        finite=np.all(np.isfinite(small),axis=(1,2))
        for b in range(batch):
            ids=np.flatnonzero(moved[b]);src=occ[b,ids];dst=target[b,ids]
            if p.has_jastrow and len(ids):
                jd=(p.jmat[dst[:,None],occ[b]]-p.jmat[src[:,None],occ[b]]).sum()
                jd-=p.nu*(p.jrows[dst]-p.jrows[src]).sum()
                jd+=.5*(p.jmat[np.ix_(dst,dst)]+p.jmat[np.ix_(src,src)]
                    -p.jmat[np.ix_(dst,src)]-p.jmat[np.ix_(src,dst)]).sum()
                ratio[b]*=np.exp(jd)
        return ratio,finite


def _projected_ratios(f,bmat,targets,bweights,nu,all_occ,all_inv,projection,column_order,filled,
                      roots,target,jmat,jrows,has_jastrow):
    """Ratio-only skew updates, including every density-backflow change."""
    batch,nf=target.shape;width=targets.shape[1]
    ratio=np.ones(batch,np.complex128);finite=np.ones(batch,np.bool_)
    for b in range(batch):
        root=roots[b]
        moved=np.empty(2,np.int64);src=np.empty(2,np.int64);dst=np.empty(2,np.int64);moves=0
        for i in range(nf):
            if all_occ[root,i]!=target[b,i]:
                moved[moves]=i;src[moves]=all_occ[root,i];dst[moves]=target[b,i];moves+=1
        if moves==0:continue
        selected=np.empty(nf,np.int64);rank=0
        for i in range(nf):
            site=all_occ[root,i];changed=False
            for m in range(moves):
                if i==moved[m] or bmat[site,src[m]]!=0 or bmat[site,dst[m]]!=0:changed=True
            if changed:selected[rank]=i;rank+=1
        size=2*moves*width
        support=np.empty(size,np.int64)
        for m in range(moves):
            for q in range(width):
                support[2*m*width+q]=targets[src[m],q]
                support[(2*m+1)*width+q]=targets[dst[m],q]
        coeff=np.zeros((rank,size),np.complex128)
        delta=np.zeros((rank,nf),np.complex128)
        for i in range(rank):
            site=all_occ[root,selected[i]];move=-1
            for m in range(moves):
                if selected[i]==moved[m]:move=m
            if move>=0:
                for q in range(width):
                    old=targets[src[move],q];new=targets[dst[move],q]
                    oldn=1. if filled[root,old] else 0.
                    newn=1. if filled[root,new] else 0.
                    for m in range(moves):
                        newn-=1. if new==src[m] else 0.
                        newn+=1. if new==dst[m] else 0.
                    coeff[i,2*move*width+q]=-bweights[src[move],q]*(oldn-nu)-(1. if q==0 else 0.)
                    coeff[i,(2*move+1)*width+q]=bweights[dst[move],q]*(newn-nu)+(1. if q==0 else 0.)
            else:
                for m in range(moves):
                    coeff[i,2*m*width]=-bmat[site,src[m]]
                    coeff[i,(2*m+1)*width]=bmat[site,dst[m]]
            for q in range(size):
                if coeff[i,q]!=0:
                    for j in range(nf):delta[i,j]+=coeff[i,q]*projection[root,support[q],column_order[root,j]]
        block=np.empty((rank,rank),np.complex128)
        for i in range(rank):
            for j in range(rank):block[i,j]=delta[i,selected[j]]
        for i in range(rank):
            delta[i,selected[i]]=0.
            for j in range(i+1,rank):
                quadratic=0j
                for p in range(size):
                    if coeff[i,p]!=0:
                        for q in range(size):
                            if coeff[j,q]!=0:quadratic+=coeff[i,p]*f[support[p],support[q]]*coeff[j,q]
                v=.5*(block[i,j]-block[j,i]+quadratic)
                delta[i,selected[j]]=v;delta[j,selected[i]]=-v
        dinv=np.zeros((rank,nf),np.complex128)
        for i in range(rank):
            for k in range(nf):
                if delta[i,k]!=0:
                    for j in range(nf):dinv[i,j]+=delta[i,k]*all_inv[root,k,j]
        small=np.zeros((2*rank,2*rank),np.complex128)
        for i in range(rank):
            for j in range(rank):
                small[i,j]=all_inv[root,selected[i],selected[j]]
                cross=dinv[i,selected[j]]+(1. if i==j else 0.)
                small[rank+i,j]=cross;small[j,rank+i]=-cross
                for k in range(nf):small[rank+i,rank+j]+=dinv[i,k]*delta[j,k]
        for i in range(2*rank):
            small[i,i]=0.
            for j in range(i+1,2*rank):
                v=.5*(small[i,j]-small[j,i]);small[i,j]=v;small[j,i]=-v
                if not np.isfinite(v):finite[b]=False
        ratio[b]=(-1.)**(rank*(rank+1)//2)*np.exp(_small_pf(small))
        if has_jastrow:
            jd=0.
            for m in range(moves):
                for j in range(nf):jd+=jmat[dst[m],all_occ[root,j]]-jmat[src[m],all_occ[root,j]]
                jd-=nu*(jrows[dst[m]]-jrows[src[m]])
                for n in range(moves):jd+=.5*(jmat[dst[m],dst[n]]+jmat[src[m],src[n]]-jmat[dst[m],src[n]]-jmat[src[m],dst[n]])
            ratio[b]*=np.exp(jd)
    return ratio,finite
