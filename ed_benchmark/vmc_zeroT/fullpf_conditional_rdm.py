"""Research-only positive conditional RDM estimators for full projected PF.

Draw x~|Phi_N|^2. For one-body remove a uniform occupied site.
For pair RDM remove one uniform occupied bond from the specified basis.
Compute all allowed coherent reinsertion amplitude ratios; the exact
conditional denominator yields positive-semidefinite expectation
estimators without looping over every source bond at each root.
"""
import numpy as np
from fullpf_kernels import jit,_map,parameters,_row_data,_matrix,_pair_products
from fullpf_transitions import incoming,workspace,jastrow_field
from fullpf_projected_sampler import _parts,_pull,_gauge_parity
from fullpf_projected_order import _weighted,_operator_gauge_sign

@jit
def choose_pair_source(x,bonds_flat,u,ns):
    """Uniform occupied basis bond, or -1 if the basis is empty on x."""
    occupied=np.zeros(ns,np.bool_)
    for z in x:occupied[z]=True
    count=0
    for a in range(len(bonds_flat)):
        if occupied[bonds_flat[a,0]] and occupied[bonds_flat[a,1]]:count+=1
    if count==0:return -1
    k=min(count-1,int(u*count))
    for a in range(len(bonds_flat)):
        if occupied[bonds_flat[a,0]] and occupied[bonds_flat[a,1]]:
            if k==0:return a
            k-=1
    return -1


@jit
def _conditional_ratios(s,roots,logs,inverse,coeff,real,constant,bonds_flat,site_u,pair_u,gauge_mask=None):
    """Coherent bra-over-ket ratios and exact reinsertion bond counts.

    z_pair[b] is the existing signed local estimator for P_b^dag P_source;
    the source contributes exactly one. Thus z_pair is the desired
    conjugated conditional amplitude vector up to a common phase/sign.
    """
    m,ns=len(roots),len(s[0]);nb=len(bonds_flat)
    Z1=np.zeros((m,ns),np.complex128);Z2=np.zeros((m,nb),np.complex128)
    M2=np.zeros((m,nb),np.float64);chosen=np.full(m,-1,np.int64)
    reverse=incoming(s);work=workspace(s,reverse)
    pt=np.empty((roots.shape[1],ns),np.complex128)
    idx=np.empty(ns,np.int64);filled=np.empty(ns,np.bool_)
    pair_allowed=np.empty(nb,np.bool_);rho_allowed=np.empty(ns,np.bool_)
    degree=np.empty(ns,np.int64)
    for b,x in enumerate(roots):
        amp,den,scale,_=_parts(logs[b],coeff,real)
        if den==0.:raise ValueError('Conditional RDM starts at projected node')
        s1=x[min(len(x)-1,int(site_u[b]*len(x)))]
        a=choose_pair_source(x,bonds_flat,pair_u[b],ns);chosen[b]=a
        filled[:]=False
        for k in x:filled[k]=True
        for k in range(ns):rho_allowed[k]=not filled[k] or k==s1
        if a>=0:
            ia,ja=bonds_flat[a,0],bonds_flat[a,1]
            filled[ia]=False;filled[ja]=False;degree[:]=0;mx=0
            for e in range(nb):
                i,j=bonds_flat[e,0],bonds_flat[e,1]
                if filled[i]:degree[j]+=1
                if filled[j]:degree[i]+=1
                if filled[i] and filled[j]:mx+=1
                pair_allowed[e]=not filled[i] and not filled[j]
            for e in range(nb):
                if pair_allowed[e]:
                    k,l=bonds_flat[e,0],bonds_flat[e,1]
                    M2[b,e]=mx+degree[k]+degree[l]+1
        else:
            ia=ja=-1;pair_allowed[:]=False
        gp=_gauge_parity(x) if gauge_mask is not None else 1
        for im,p in enumerate(inverse):
            node=not np.isfinite(logs[b,im].real)
            signed=gauge_mask is not None and gauge_mask[im]
            signedcoef=coeff[im]*(-1 if signed and gp<0 else 1)
            w=np.conj((signedcoef if node else amp[im])/den)
            if w==0. and not node:continue
            contact=0j if node else w
            xx=p[x];idx[:]=-1
            for slot,site in enumerate(xx):idx[site]=slot
            r=_row_data(s,xx);mat=_matrix(s,xx,r,pt);inv,safe,gt,h=_pair_products(s,xx,r,mat,pt)
            field=jastrow_field(s,xx)
            i=p[s1]
            for k0 in range(ns):
                if not rho_allowed[k0]:continue
                k=p[k0]
                if k==i:v=contact
                else:v=_weighted(s,reverse,work,idx,xx,r,mat,inv,gt,h,field,safe,i,k,-1,-1,w,node,constant-scale)
                if signed:v*=_operator_gauge_sign(i,k)
                if real:v=complex(v.real,0.)
                Z1[b,k0]+=v
            if a>=0:
                i,j=p[ia],p[ja]
                for e in range(nb):
                    if not pair_allowed[e]:continue
                    k,l=p[bonds_flat[e,0]],p[bonds_flat[e,1]]
                    if i==k and j==l:v=contact
                    else:v=_weighted(s,reverse,work,idx,xx,r,mat,inv,gt,h,field,safe,i,k,j,l,w,node,constant-scale)
                    if signed:v*=_operator_gauge_sign(i,k,j,l)
                    if real:v=complex(v.real,0.)
                    Z2[b,e]+=v
        if abs(Z1[b,s1]-1.)>1.e-8:
            raise FloatingPointError('Conditional one-body source normalization mismatch')
        if a>=0 and abs(Z2[b,a]-1.)>1.e-8:
            raise FloatingPointError('Conditional pair source normalization mismatch')
    return Z1,Z2,M2,chosen


def _normalized_vectors(t,Z1,Z2,M2,chosen):
    """Stable normalization; source anchor guarantees nonzero denominator."""
    m,ns=Z1.shape
    if not np.isfinite(Z1).all() or not np.isfinite(Z2).all():
        raise FloatingPointError('Nonfinite conditional amplitude ratio')
    u=np.empty_like(Z1);v=np.zeros_like(Z2)
    for b in range(m):
        z=Z1[b];scale=np.max(abs(z))
        if scale<=0.:raise FloatingPointError('No conditional one-body reinsertion')
        z=z/scale;norm=np.vdot(z,z).real
        u[b]=z*np.sqrt(t.nf/norm)
        # Frames with no occupied basis bond contribute exactly zero.
        # Keep them in the original sample count; never renormalize on
        # successful removals (that would bias the RDM).
        if chosen[b]>=0:
            z=Z2[b];scale=np.max(abs(z))
            if scale<=0.:raise FloatingPointError('No conditional pair reinsertion')
            z=z/scale
            keep=M2[b]>0
            norm=np.sum(abs(z[keep])**2/M2[b,keep])
            if norm<=0. or not np.isfinite(norm):raise FloatingPointError('Invalid pair conditional density')
            v[b]=z/np.sqrt(norm)
    return u,v


def conditional_rdm(t,theta,sec,x,logs,chains,seed,bonds):
    """Chain means in the existing pair/rho displacement normalization.

    Pair and one-body q-space matrices are PSD by construction. Two
    independent removal choices are drawn per original Markov visit.
    """
    from fullpf_seeds import spectrum
    if len(x)%chains or chains<4:raise ValueError('Need complete independent chain frames')
    prep=t.prepare(theta);s=parameters(prep);rng=np.random.default_rng(seed)
    site_u=rng.random(len(x));pair_u=rng.random(len(x))
    flat=np.ascontiguousarray(bonds.reshape(-1,2),dtype=np.int64)
    sec_inv,coeff=sec.inverse,sec.coeff;mask=getattr(sec,'gauge_mask',None)
    # The conditional m(X+b) formula requires globally unique unordered
    # bonds, with a fixed orientation for the fermionic removal sign.
    unordered=np.sort(flat,axis=1)
    if (flat.min()<0 or flat.max()>=t.g.Ns or np.any(flat[:,0]==flat[:,1]) or
            len(np.unique(unordered,axis=0))!=len(flat)):
        raise ValueError('Need globally unique oriented unordered physical bonds')
    def run(i):
        return _conditional_ratios(s,x[i::chains].copy(),logs[i::chains].copy(),sec_inv,coeff,sec.real,
                     prep.jconstant,flat,site_u[i::chains].copy(),pair_u[i::chains].copy(),mask)
    rows=_map(run,list(range(chains)),t.pf_threads)
    nc,nb=bonds.shape[:2];ns=t.g.Ns
    # Allowed reciprocal momenta in exactly the order used by fullpf_order.
    q,_,_,_=spectrum(t.g)
    phases=np.exp(2j*np.pi*np.asarray(q)@np.asarray(t.g.reps).T)
    pair=np.empty((chains,nc,nb,nb),complex);rho=np.empty((chains,nc,6,6),complex)
    spatial=np.empty((chains,ns,ns),complex);trace=[];success=[]
    pair_sources=np.empty((len(x),1),np.int64)
    for i,(z1,z2,m2,chosen) in enumerate(rows):
        pair_sources[i::chains,0]=chosen
        u,v=_normalized_vectors(t,z1,z2,m2,chosen);n=len(u)
        spatial[i]=(u.T@u.conj())/n
        U=np.einsum('qc,mca->mqa',phases,u.reshape(n,nc,6),optimize=True)/np.sqrt(nc)
        V=np.einsum('qc,mca->mqa',phases,v.reshape(n,nc,nb),optimize=True)/np.sqrt(nc)
        Rq=np.einsum('mqa,mqb->qab',U,U.conj(),optimize=True)/n
        Pq=np.einsum('mqa,mqb->qab',V,V.conj(),optimize=True)/n
        rho[i]=(phases.conj().T@Rq.reshape(nc,-1)).reshape(nc,6,6)/nc
        pair[i]=(phases.conj().T@Pq.reshape(nc,-1)).reshape(nc,nb,nb)/nc
        trace.append(float(np.mean(np.sum(abs(v)**2,axis=1))));success.append(float(np.mean(chosen>=0)))
    rho_sources=x[np.arange(len(x)),np.minimum(x.shape[1]-1,(site_u*x.shape[1]).astype(np.int64))][:,None]
    return pair,rho,spatial,dict(pair_trace=np.asarray(trace),pair_success=np.asarray(success),
                                pair_sources=pair_sources,rho_sources=rho_sources)
