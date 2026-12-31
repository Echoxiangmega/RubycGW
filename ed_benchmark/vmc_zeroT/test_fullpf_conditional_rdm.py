"""Exhaustive conditional-removal unbiasedness and actual Fock-ratio checks."""
import numpy as np
from itertools import combinations
from unrestricted_observables import transition
from fullpf_conditional_rdm import _conditional_ratios,_normalized_vectors
from unrestricted_ansatz import FullSpaceTrial,ExactProblem,primitive_geometry
from fullpf_symmetry import projectors
from fullpf_projected_sampler import image_logs
from fullpf_kernels import parameters
from fullpf_order import layout
from test_fullpf_gauge_symmetry import fock_projector as signed_projector
from validate_fullpf_vap_ed import fock_projector as plain_projector

def exhaustive():
    # Cycle basis, orientation deliberately reversed on alternating bonds.
    # Nonzero-probability alternating configurations have m(x)=0.
    ns,nf=8,4;rng=np.random.default_rng(5219)
    bonds=np.array([(i,(i+1)%ns) if i%2==0 else ((i+1)%ns,i) for i in range(ns)],np.int64)
    occ=np.array(list(combinations(range(ns),nf)),np.int64)
    smaller=[np.array(list(combinations(range(ns),nf-k)),np.int64) for k in (1,2)]
    look=[{tuple(x):i for i,x in enumerate(Y)} for Y in smaller]
    psi=rng.normal(size=len(occ))+1j*rng.normal(size=len(occ));psi[::11]=0.
    psi/=np.linalg.norm(psi);p=abs(psi)**2
    V1=np.zeros((len(smaller[0]),ns),complex);V2=np.zeros((len(smaller[1]),len(bonds)),complex)
    counts=np.zeros(len(occ),int);Y2={}
    for k,x in enumerate(occ):
        for i in x:
            y,sg,ok=transition(x[None],[('-',int(i))]);assert ok[0]
            V1[look[0][tuple(y[0])],i]=sg[0]*psi[k]
        for b,(i,j) in enumerate(bonds):
            if i not in x or j not in x:continue
            y,sg,ok=transition(x[None],[('-',int(i)),('-',int(j))]);assert ok[0]
            row=look[1][tuple(y[0])];V2[row,b]=sg[0]*psi[k];counts[k]+=1;Y2[row,b]=k
    R=V1.conj().T@V1;G=V2.conj().T@V2
    r=np.zeros_like(R);g=np.zeros_like(G);zero_mass=0.
    # Fixed weak/strong modes. The conditional estimator is the
    # Rao-Blackwellization of a single randomly selected occupied row.
    vecs=np.linalg.eigh(G)[1][:,[0,-1]]
    psd1=np.zeros(2);psd2=np.zeros(2);row1=np.zeros(2);row2=np.zeros(2)
    for k,x in enumerate(occ):
        if p[k]==0.:continue
        for i in x:
            y,sg,_=transition(x[None],[('-',int(i))]);row=look[0][tuple(y[0])]
            z=V1[row].conj()/psi[k].conj()
            r+=p[k]/nf*(nf*np.outer(z,z.conj())/np.vdot(z,z).real)
        if counts[k]==0:
            zero_mass+=p[k];continue # exactly zero contribution, NOT renormalized
        for a,(i,j) in enumerate(bonds):
            if i not in x or j not in x:continue
            y,sg,_=transition(x[None],[('-',int(i)),('-',int(j))]);row=look[1][tuple(y[0])]
            z=V2[row].conj()/psi[k].conj()
            den=0.
            for b,w in enumerate(z):
                if w!=0.:den+=abs(w)**2/counts[Y2[row,b]]
            g+=p[k]/counts[k]*np.outer(z,z.conj())/den
            lpsd=abs(vecs.conj().T@z)**2/den
            lr=counts[k]*np.real(vecs[a].conj()*((z/z[a]).conj()@vecs))
            pr=p[k]/counts[k]
            psd1+=pr*lpsd;psd2+=pr*lpsd*lpsd
            row1+=pr*lr;row2+=pr*lr*lr
    np.testing.assert_allclose(r,R,atol=2.e-14,rtol=1.e-13)
    np.testing.assert_allclose(g,G,atol=2.e-14,rtol=1.e-13)
    assert zero_mass>0.
    values=np.einsum('ia,ij,ja->a',vecs.conj(),G,vecs).real
    np.testing.assert_allclose(psd1,values,atol=1.e-14)
    np.testing.assert_allclose(row1,values,atol=1.e-14)
    vp=psd2-psd1**2;vr=row2-row1**2
    assert np.all(vp<=vr+1.e-13)
    print('Rao-Blackwell exact weak/strong modes',values,'conditional variance',vp,
          'single local row variance',vr,'reduction',vr/vp,flush=True)
    print('exhaustive m=0 probability',zero_mass,'rho error',np.max(abs(r-R)),
          'pair error',np.max(abs(g-G)),'trace',np.trace(g).real,flush=True)

def actual():
    g=primitive_geometry(2,2,1.,-.5,.5);nf=2;g._vmc_particle_number=nf
    problem=ExactProblem(g,nf,4.);occ=problem.occ;lookup={tuple(x):i for i,x in enumerate(occ)}
    t=FullSpaceTrial(g,nf,backflow=True,kernel_backend='numba');t.fused_pf=True;t.pf_threads=1
    bonds,_,_=layout(g,'ab');flat=bonds.reshape(-1,2)
    for point,tr,sparse in [('lg_A1',False,False),('sg_A1',False,False),('sg_A1',True,False),('sg_A1',True,True)]:
        theta=t.initialize('random_pair',rng_seed=614)
        if sparse:
            F=np.zeros((g.Ns,g.Ns),complex)
            for i,j,z in ((0,3,1.),(0,1,.7j),(2,5,.4),(3,7,.2j)):F[i,j]=z;F[j,i]=-z
            theta=t.pack(F,eta=np.full(t.nb,.03+.01j))
        sec=projectors(g,'gamma',point,tr,.37 if tr else 0.,nf=nf)
        raw=np.exp(t.logpsi(occ,theta))
        if getattr(sec,'gauge_mask',None) is not None:
            phi=signed_projector(sec,occ,lookup)@raw
            if sec.real:phi=phi.real
        else:phi=plain_projector(g,problem,sec)(raw)
        if np.linalg.norm(phi)<1.e-10:continue
        ids=np.flatnonzero(abs(phi)>1.e-10*np.max(abs(phi)))
        rng=np.random.default_rng(997);selected=[]
        counts=[sum(i in x and j in x for i,j in flat) for x in occ[ids]]
        for nonzero in (False,True):
            valid=ids[(np.asarray(counts)>0)==nonzero]
            if len(valid):selected.extend(rng.choice(valid,min(12,len(valid)),replace=False).tolist())
        selected=np.asarray(selected,np.int64);x=occ[selected];prep=t.prepare(theta);logs=image_logs(prep,sec,x)
        su=rng.random(len(x));pu=rng.random(len(x))
        Z1,Z2,M2,chosen=_conditional_ratios(parameters(prep),x,logs,sec.inverse,sec.coeff,sec.real,
                       prep.jconstant,flat,su,pu,getattr(sec,'gauge_mask',None))
        a=np.zeros_like(Z1);b=np.zeros_like(Z2);m=np.zeros_like(M2)
        for q,root in enumerate(x):
            site=root[min(len(root)-1,int(su[q]*len(root)))]
            for k in range(g.Ns):
                y,sg,ok=transition(root[None],[('+',k),('-',int(site))])
                if ok[0]:a[q,k]=sg[0]*np.conj(phi[lookup[tuple(y[0])]]/phi[selected[q]])
            occupied=[e for e,(i,j) in enumerate(flat) if i in root and j in root]
            if not occupied:
                assert chosen[q]==-1;continue
            source=occupied[min(len(occupied)-1,int(pu[q]*len(occupied)))]
            assert chosen[q]==source
            i,j=flat[source]
            for e,(k,l) in enumerate(flat):
                y,sg,ok=transition(root[None],[('+',int(l)),('+',int(k)),('-',int(i)),('-',int(j))])
                if ok[0]:
                    b[q,e]=sg[0]*np.conj(phi[lookup[tuple(y[0])]]/phi[selected[q]])
                    m[q,e]=sum(a1 in y[0] and b1 in y[0] for a1,b1 in flat)
        np.testing.assert_allclose(Z1,a,rtol=1.e-8,atol=1.e-9)
        np.testing.assert_allclose(Z2,b,rtol=1.e-8,atol=1.e-9)
        np.testing.assert_array_equal(M2,m)
        u,v=_normalized_vectors(t,Z1,Z2,M2,chosen)
        np.testing.assert_allclose(np.sum(abs(u)**2,axis=1),nf,rtol=1.e-12)
        assert np.all(v[chosen<0]==0.)
        for k in np.flatnonzero(chosen>=0):
            trace=np.vdot(v[k],v[k]).real
            valid=M2[k]>0
            assert M2[k,valid].min()-1.e-10 <= trace <= M2[k,valid].max()+1.e-10
        print(point,tr,sparse,'roots',len(x),'m0',np.sum(chosen<0),'intrinsic nodes',np.sum(~np.isfinite(logs.real)),
              'rho ratio error',np.max(abs(Z1-a)),'pair ratio error',np.max(abs(Z2-b)),flush=True)
def fourier():
    from fullpf_seeds import spectrum
    g=primitive_geometry(2,2,1.,-.5,.5);bonds,dr,_=layout(g,'ab')
    nc,nb=bonds.shape[:2];q,_,_,_=spectrum(g)
    phases=np.exp(2j*np.pi*q@np.asarray(g.reps).T)
    rng=np.random.default_rng(7129);z=rng.normal(size=(nc,nb))+1j*rng.normal(size=(nc,nb))
    pair=np.zeros((nc,nb,nb),complex)
    for c in range(nc):
        for t in range(nc):pair[dr[c,t]]+=np.outer(z[c],z[t].conj())/nc
    direct=(phases@pair.reshape(nc,-1)).reshape(nc,nb,nb)
    Z=phases@z/np.sqrt(nc);outer=np.einsum('qa,qb->qab',Z,Z.conj())
    np.testing.assert_allclose(outer,direct,rtol=1.e-13,atol=1.e-13)
    inverse=(phases.conj().T@outer.reshape(nc,-1)).reshape(nc,nb,nb)/nc
    np.testing.assert_allclose(inverse,pair,rtol=1.e-13,atol=1.e-13)
    print('direct displacement vs global Fourier rank-one PSD max',np.max(abs(outer-direct)),flush=True)

if __name__=='__main__':exhaustive();actual();fourier()
