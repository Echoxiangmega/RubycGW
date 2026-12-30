"""Exact signed-Fock comparison including projected nodes and shared-site products."""
import numpy as np
from unrestricted_ansatz import FullSpaceTrial, ExactProblem
from geometry import make_ring3_supercell
from fullpf_symmetry import projectors
from fullpf_kernels import parameters
from fullpf_projected_sampler import image_logs, coherent_logs
from fullpf_projected_correlations import plans, _corr_kernel, expand_gram
from unrestricted_observables import OrderAccumulator
from validate_fullpf_vap_ed import fock_projector
from observables import op_sum


def check(momentum,point,tr,backflow,nf=2,seed=61,sparse=False):
    g=make_ring3_supercell(1,1,1.,-.5,.5)
    problem=ExactProblem(g,nf,4.)
    t=FullSpaceTrial(g,nf,backflow=backflow,kernel_backend='numba')
    t.fused_pf=True
    theta=t.initialize('random_pair',rng_seed=seed)
    if sparse:
        matrix=np.zeros((g.Ns,g.Ns),complex)
        for i,j,z in ((0,1,1.),(0,4,1j),(2,5,.7),(3,7,.4j)):
            matrix[i,j]=z; matrix[j,i]=-z
        theta=t.pack(matrix)
    sec=projectors(g,momentum,point,tr)
    raw=np.exp(t.logpsi(problem.occ,theta))
    phi=fock_projector(g,problem,sec)(raw)
    phi=phi/np.linalg.norm(phi)
    p=abs(phi)**2
    # Keep only nonzero roots exactly as a Markov chain would; O|phi> can
    # still have support at excluded configurations.
    ids=np.flatnonzero(p>1e-25)
    x=problem.occ[ids]
    prep=t.prepare(theta)
    logs=image_logs(prep,sec,x)
    acc=OrderAccumulator(t,p[ids])
    sites,op,anchors,perms=plans(t,acc,sec.q is not None)
    edges=np.array([(e.i,e.j) for e in g.edges],np.int64)
    local,rho,gram,js=_corr_kernel(parameters(prep),x,logs,sec.inverse,sec.coeff,
                   sec.real,prep.jconstant,sites,op,anchors,edges,p[ids],0,np.zeros(len(x)))
    gram=expand_gram(gram,anchors,perms,len(sites))
    l0,_,g0,j0=_corr_kernel(parameters(prep),x,logs,sec.inverse,sec.coeff,
                   sec.real,prep.jconstant,sites,op,anchors,np.empty((0,2),np.int64),p[ids],0,np.zeros(len(x)),None,None,True)
    np.testing.assert_allclose(l0[:,:,0],local[:,:,0],rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(expand_gram(g0,anchors,perms,len(sites))[:,0,:,0],gram[:,0,:,0],rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(j0,js,rtol=1e-10,atol=1e-10)
    vec=[]
    for k,lp in enumerate(sites):
        for a in range(4):
            terms=[(op[k,i,j,a],[('+',int(lp[i])),('-',int(lp[j]))])
                   for i in range(3) for j in range(3)]
            vec.append(op_sum(phi,problem.H.states,g.Ns,terms))
    v=np.column_stack(vec)
    em=phi.conj()@v
    eg=v.conj().T@v
    got=np.einsum('i,ijk->jk',p[ids],local).ravel()
    errors=[np.max(abs(em-got)),np.max(abs(eg-gram.reshape(eg.shape)))]
    for e,(i,j) in enumerate(edges):
        for d,(a,b) in enumerate(((i,j),(j,i))):
            true=np.vdot(phi,op_sum(phi,problem.H.states,g.Ns,[(1.,[('+',a),('-',b)])]))
            errors.append(abs(true-rho[e,d]))
    sign=np.array([1. if lp[0]%6<3 else -1. for lp in sites])/len(sites)
    j=eg[::4,::4]
    errors.extend([abs(p[ids]@js[:,0]-j.sum()/len(sites)**2),
                   abs(p[ids]@js[:,1]-sign@j@sign),
                   abs(p[ids]@js[:,2]-np.trace(j)/len(sites)**2)])
    print(momentum,point,tr,backflow,'nodes',len(p)-len(ids),'image nodes',np.sum(~np.isfinite(logs.real)), 'max error',max(errors),flush=True)
    assert max(errors)<3e-9,errors
    from fullpf_quantum_numbers import diagnose
    chosen=np.random.default_rng(seed).choice(len(x),size=64,p=p[ids]/p[ids].sum())
    quantum=diagnose(t,theta,sec,x[chosen],logs[chosen],4)
    for info in quantum['unitary_checks'].values():
        if 'target_real' in info:
            assert info['sampled_residual_rms']<1e-9,info
    if tr:
        assert quantum['time_reversal']['real_gauge_residual_rms']<1e-9


if __name__=='__main__':
    for args in [('gamma','c3',True,True),('K','c3+',False,True),
                 ('off','none',False,False),('gamma','A2',False,False),('gamma','A1',True,True)]:
        check(*args)
    check('gamma','none',False,False,sparse=True)
