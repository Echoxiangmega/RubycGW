"""Multiple independent conditional removals sharing each image inverse."""
import numpy as np
from fullpf_kernels import jit,_map,parameters,_row_data,_matrix,_pair_products
from fullpf_transitions import incoming,workspace,jastrow_field
from fullpf_projected_sampler import _parts,_gauge_parity
from fullpf_projected_order import _weighted,_operator_gauge_sign
from fullpf_conditional_rdm import choose_pair_source,_normalized_vectors
from fullpf_seeds import spectrum

@jit
def _multi_ratios(s,roots,logs,inverse,coeff,real,constant,bonds_flat,site_u,pair_u,gauge_mask=None):
    m,ns=len(roots),len(s[0]);nb=len(bonds_flat);r1=site_u.shape[1];r2=pair_u.shape[1]
    Z1=np.zeros((m,r1,ns),np.complex128);Z2=np.zeros((m,r2,nb),np.complex128)
    M2=np.zeros((m,r2,nb),np.float64);chosen=np.full((m,r2),-1,np.int64)
    reverse=incoming(s);work=workspace(s,reverse)
    pt=np.empty((roots.shape[1],ns),np.complex128)
    idx=np.empty(ns,np.int64);filled=np.empty(ns,np.bool_)
    pair_allowed=np.empty((r2,nb),np.bool_);rho_allowed=np.empty((r1,ns),np.bool_)
    degree=np.empty(ns,np.int64);site_src=np.empty(r1,np.int64)
    for b,x in enumerate(roots):
        amp,den,scale,_=_parts(logs[b],coeff,real)
        if den==0.:raise ValueError('Conditional RDM starts at projected node')
        filled[:]=False
        for k in x:filled[k]=True
        for t in range(r1):
            site_src[t]=x[min(len(x)-1,int(site_u[b,t]*len(x)))]
            for k in range(ns):rho_allowed[t,k]=not filled[k] or k==site_src[t]
        for t in range(r2):
            a=choose_pair_source(x,bonds_flat,pair_u[b,t],ns);chosen[b,t]=a
            if a<0:
                pair_allowed[t,:]=False;continue
            ia,ja=bonds_flat[a,0],bonds_flat[a,1]
            filled[ia]=False;filled[ja]=False;degree[:]=0;mx=0
            for e in range(nb):
                i,j=bonds_flat[e,0],bonds_flat[e,1]
                if filled[i]:degree[j]+=1
                if filled[j]:degree[i]+=1
                if filled[i] and filled[j]:mx+=1
                pair_allowed[t,e]=not filled[i] and not filled[j]
            for e in range(nb):
                if pair_allowed[t,e]:
                    k,l=bonds_flat[e,0],bonds_flat[e,1]
                    M2[b,t,e]=mx+degree[k]+degree[l]+1
            filled[ia]=True;filled[ja]=True
        gp=_gauge_parity(x) if gauge_mask is not None else 1
        for im,p in enumerate(inverse):
            node=not np.isfinite(logs[b,im].real)
            signed=gauge_mask is not None and gauge_mask[im]
            signedcoef=coeff[im]*(-1 if signed and gp<0 else 1)
            w=np.conj((signedcoef if node else amp[im])/den)
            if w==0.:continue
            contact=0j if node else w
            xx=p[x];idx[:]=-1
            for slot,site in enumerate(xx):idx[site]=slot
            r=_row_data(s,xx);mat=_matrix(s,xx,r,pt);inv,safe,gt,h=_pair_products(s,xx,r,mat,pt)
            field=jastrow_field(s,xx)
            for t in range(r1):
                i=p[site_src[t]]
                for k0 in range(ns):
                    if not rho_allowed[t,k0]:continue
                    k=p[k0]
                    if k==i:v=contact
                    else:v=_weighted(s,reverse,work,idx,xx,r,mat,inv,gt,h,field,safe,i,k,-1,-1,w,node,constant-scale)
                    if signed:v*=_operator_gauge_sign(i,k)
                    if real:v=complex(v.real,0.)
                    Z1[b,t,k0]+=v
            for t in range(r2):
                a=chosen[b,t]
                if a<0:continue
                i,j=p[bonds_flat[a,0]],p[bonds_flat[a,1]]
                for e in range(nb):
                    if not pair_allowed[t,e]:continue
                    k,l=p[bonds_flat[e,0]],p[bonds_flat[e,1]]
                    if i==k and j==l:v=contact
                    else:v=_weighted(s,reverse,work,idx,xx,r,mat,inv,gt,h,field,safe,i,k,j,l,w,node,constant-scale)
                    if signed:v*=_operator_gauge_sign(i,k,j,l)
                    if real:v=complex(v.real,0.)
                    Z2[b,t,e]+=v
        for t in range(r1):
            if abs(Z1[b,t,site_src[t]]-1.)>1.e-8:raise FloatingPointError('One-body source mismatch')
        for t in range(r2):
            a=chosen[b,t]
            if a>=0 and abs(Z2[b,t,a]-1.)>1.e-8:raise FloatingPointError('Pair source mismatch')
    return Z1,Z2,M2,chosen


def conditional_rdm_multi(t,theta,sec,x,logs,chains,seed,bonds,r1=2,r2=2):
    if len(x)%chains or chains<4 or min(r1,r2)<1:raise ValueError('Invalid conditional sample budget')
    prep=t.prepare(theta);s=parameters(prep);nc,nb=bonds.shape[:2];ns=t.g.Ns
    flat=np.ascontiguousarray(bonds.reshape(-1,2),dtype=np.int64)
    unordered=np.sort(flat,axis=1)
    if flat.min()<0 or flat.max()>=ns or np.any(flat[:,0]==flat[:,1]) or len(np.unique(unordered,axis=0))!=len(flat):
        raise ValueError('Need globally unique oriented unordered physical bonds')
    # Independent streams per removal type; increasing removal count
    # preserves earlier source draws.
    su=np.random.default_rng(np.random.SeedSequence([seed,1])).random((r1,len(x))).T.copy()
    pu=np.random.default_rng(np.random.SeedSequence([seed,2])).random((r2,len(x))).T.copy()
    mask=getattr(sec,'gauge_mask',None)
    def run(i):return _multi_ratios(s,x[i::chains].copy(),logs[i::chains].copy(),sec.inverse,sec.coeff,
                   sec.real,prep.jconstant,flat,su[i::chains].copy(),pu[i::chains].copy(),mask)
    rows=_map(run,list(range(chains)),t.pf_threads)
    q,_,_,_=spectrum(t.g);phases=np.exp(2j*np.pi*q@np.asarray(t.g.reps).T)
    pair=np.empty((chains,nc,nb,nb),complex);rho=np.empty((chains,nc,6,6),complex);spatial=np.empty((chains,ns,ns),complex)
    trace=[];success=[];pair_sources=np.empty((len(x),r2),np.int64)
    for i,(z1,z2,m2,chosen) in enumerate(rows):
        pair_sources[i::chains]=chosen
        # Normalize each draw independently. Separate visit counts allow
        # different removal budgets for one-body and pair channels.
        if not np.isfinite(z1).all() or not np.isfinite(z2).all():raise FloatingPointError('Nonfinite conditional ratio')
        u=z1.reshape(-1,ns);zmax=np.max(abs(u),axis=1);u=u/zmax[:,None]
        u*=np.sqrt(t.nf/np.sum(abs(u)**2,axis=1))[:,None]
        v=np.zeros_like(z2).reshape(-1,nc*nb)
        z=z2.reshape(-1,nc*nb);m=m2.reshape(z.shape);ok=chosen.ravel()>=0
        for k in np.flatnonzero(ok):
            w=z[k]/np.max(abs(z[k]));keep=m[k]>0
            den=np.sum(abs(w[keep])**2/m[k,keep])
            if den<=0. or not np.isfinite(den):raise FloatingPointError('Invalid conditional denominator')
            v[k]=w/np.sqrt(den)
        spatial[i]=(u.T@u.conj())/len(u)
        U=np.einsum('qc,mca->mqa',phases,u.reshape(-1,nc,6),optimize=True)/np.sqrt(nc)
        V=np.einsum('qc,mca->mqa',phases,v.reshape(-1,nc,nb),optimize=True)/np.sqrt(nc)
        Rq=np.einsum('mqa,mqb->qab',U,U.conj(),optimize=True)/len(u)
        Pq=np.einsum('mqa,mqb->qab',V,V.conj(),optimize=True)/len(v)
        rho[i]=(phases.conj().T@Rq.reshape(nc,-1)).reshape(nc,6,6)/nc
        pair[i]=(phases.conj().T@Pq.reshape(nc,-1)).reshape(nc,nb,nb)/nc
        trace.append(float(np.mean(np.sum(abs(v)**2,axis=1))));success.append(float(np.mean(ok)))
    rho_sources=np.take_along_axis(x,np.minimum(x.shape[1]-1,(su*x.shape[1]).astype(np.int64)),axis=1)
    return pair,rho,spatial,dict(pair_trace=np.asarray(trace),pair_success=np.asarray(success),
        rho_removals=r1,pair_removals=r2,pair_sources=pair_sources,rho_sources=rho_sources)
