"""Signed-coherent sampler/energy/gradient/LC on exact small Fock space."""
import numpy as np
from unrestricted_ansatz import FullSpaceTrial,ExactProblem,primitive_geometry
from slater_correlations import embedded
from fullpf_gauge_symmetry import gauge_sectors,gauge_projectors
from test_fullpf_gauge_symmetry import fock_projector,hamiltonian
from fullpf_projected_sampler import coherent_logs,ProjectedSampler
from fullpf_projected_correlations import plans,expand_gram,_corr_kernel
from slater_correlations_native import _corr
from unrestricted_observables import OrderAccumulator
from fullpf_kernels import parameters
from observables import op_sum

def check(sparse=False,tr=False):
    nf=2;g=primitive_geometry(2,2,1.,-.5,.5);g._vmc_particle_number=nf
    problem=ExactProblem(g,nf,4.);occ=problem.occ;lookup={tuple(x):i for i,x in enumerate(occ)}
    H=hamiltonian(g,occ,lookup,4.)
    t=FullSpaceTrial(g,nf,'slater',True,2);t.slater_shells=2;t.pf_threads=1
    u=t.initialize('normal',.09,.2,24)
    if sparse:
        Q=np.zeros((g.Ns,nf),complex);Q[0,0]=1;Q[3,1]=1;u=t.pack(Q)
    else:
        u[2*t.norb:]+=np.random.default_rng(18).normal(size=t.nparam-2*t.norb)*.02
    raw=np.exp(t.logpsi(occ,u))
    rows=[x for x in gauge_sectors(g,nf) if x['momentum']=='0,0' and x['point'].startswith('sg_')]
    assert rows,'Expected gauge-compensated Γ little group'
    sec=None
    for row in rows:
        ss=gauge_projectors(g,'gamma',row['point'],nf,tr,.37 if tr else 0.)
        P=fock_projector(ss,occ,lookup);p=P@raw
        if tr:p=p.real.astype(complex)
        if np.linalg.norm(p)>1e-7:
            sec=ss;break
    assert sec is not None
    pf,v=embedded(t,u);pf.pf_threads=1
    for kind,model,theta in [('slater',t,u),('pfaffian',pf,v)]:
        if kind=='slater':
            from slater_projected import image_logs,evaluate,SlaterSampler
        else:
            from fullpf_projected_sampler import image_logs
            from fullpf_projected import evaluate
        raw=np.exp(model.logpsi(occ,theta));p=P@raw
        if tr:p=p.real.astype(complex)
        ids=np.flatnonzero(abs(p)>1e-11*np.max(abs(p)));x=occ[ids]
        prep=model.prepare(theta);logs=image_logs(prep,sec,x);amp=np.exp(coherent_logs(logs,sec))
        np.testing.assert_allclose(amp,p[ids],rtol=1e-8,atol=1e-11)
        el,z,j=evaluate(model,theta,sec,x[:min(len(x),16)],logs[:min(len(x),16)],4.,True)
        np.testing.assert_allclose(el,(H@p)[ids[:len(el)]]/p[ids[:len(el)]],rtol=1e-7,atol=1e-8)
        deriv=np.concatenate([z[:,:model.norb],1j*z[:,:model.norb],j,z[:,model.norb:],1j*z[:,model.norb:]],axis=1)
        if tr:deriv=deriv.real
        for k in (0,model.norb,2*model.norb,model.nparam-1):
            aa=theta.copy();bb=theta.copy();aa[k]+=1e-6;bb[k]-=1e-6
            pa=P@np.exp(model.logpsi(occ,aa));pb=P@np.exp(model.logpsi(occ,bb))
            if tr:pa=pa.real;pb=pb.real
            fd=(pa-pb)[ids[:len(el)]]/(2e-6*p[ids[:len(el)]])
            np.testing.assert_allclose(deriv[:,k],fd,rtol=3e-5,atol=5e-6)
        # Exact LC/LC expectation including intrinsic and projected nodes.
        phi=p/np.linalg.norm(p);weights=abs(phi[ids])**2
        acc=OrderAccumulator(model,weights);sites,op,anchors,perms=plans(model,acc,True)
        edges=np.empty((0,2),np.int64)
        if kind=='slater':local,_,gram,js=_corr(parameters(prep),x,logs,sec.inverse,sec.coeff,sec.real,
             prep.jconstant,sites,op,anchors,edges,weights,True,sec.gauge_mask)
        else:local,_,gram,js=_corr_kernel(parameters(prep),x,logs,sec.inverse,sec.coeff,sec.real,
             prep.jconstant,sites,op,anchors,edges,weights,0,np.zeros(len(x)),None,None,True,sec.gauge_mask)
        gram=expand_gram(gram,anchors,perms,len(sites))[:,0,:,0]
        vec=[]
        for ti,lp in enumerate(sites):
            terms=[(op[ti,i,j,0],[('+',int(lp[i])),('-',int(lp[j]))]) for i in range(3) for j in range(3)]
            vec.append(op_sum(phi,problem.H.states,g.Ns,terms))
        vop=np.column_stack(vec);eg=vop.conj().T@vop
        np.testing.assert_allclose(weights@local[:,:,0],phi.conj()@vop,atol=2e-8)
        np.testing.assert_allclose(gram,eg,atol=2e-8)
        sign=np.array([1. if lp[0]%6<3 else -1. for lp in sites])/len(sites)
        np.testing.assert_allclose(weights@js[:,0],eg.sum()/len(sites)**2,atol=2e-8)
        np.testing.assert_allclose(weights@js[:,1],sign@eg@sign,atol=2e-8)
        # Actual signed outer MH sampler and signed candidate energy logs.
        if kind=='slater':chain=SlaterSampler(model,sec,2026,4,8)
        else:chain=ProjectedSampler(model,sec,2026,4,8)
        xx,ll,_=chain.draw(theta,16,2,1)
        fresh=image_logs(prep,sec,xx)
        np.testing.assert_allclose(np.exp(ll),np.exp(fresh),atol=1e-10,rtol=1e-8)
        print(kind,sec.point,'TR',tr,'sparse',sparse,'image nodes',np.sum(~np.isfinite(logs.real)),'PASS',flush=True)
if __name__=='__main__':
    check(False,False);check(False,True);check(True,False)
