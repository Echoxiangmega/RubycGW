"""Multi-removal sharing must match independent single-removal ratios."""
import numpy as np
from unrestricted_ansatz import FullSpaceTrial,ExactProblem,primitive_geometry
from fullpf_symmetry import projectors
from fullpf_projected_sampler import image_logs
from fullpf_kernels import parameters
from fullpf_order import layout
from fullpf_conditional_rdm import _conditional_ratios,conditional_rdm
from fullpf_conditional_rdm_multi import _multi_ratios,conditional_rdm_multi
from test_fullpf_gauge_symmetry import fock_projector

def test():
    g=primitive_geometry(2,2,1.,-.5,.5);nf=2;g._vmc_particle_number=nf
    problem=ExactProblem(g,nf,4.);occ=problem.occ;lookup={tuple(x):i for i,x in enumerate(occ)}
    t=FullSpaceTrial(g,nf,backflow=True,kernel_backend='numba');t.fused_pf=True;t.pf_threads=1
    bonds,_,_=layout(g,'ab');flat=bonds.reshape(-1,2)
    sec=projectors(g,'gamma','sg_A1',True,.37,nf=nf)
    for sparse in (False,True):
        theta=t.initialize('random_pair',rng_seed=354)
        if sparse:
            F=np.zeros((g.Ns,g.Ns),complex)
            for i,j,z in ((0,3,1.),(0,1,.7j),(2,5,.4),(3,7,.2j)):F[i,j]=z;F[j,i]=-z
            theta=t.pack(F,eta=np.full(t.nb,.03+.01j))
        phi=(fock_projector(sec,occ,lookup)@np.exp(t.logpsi(occ,theta))).real
        ids=np.flatnonzero(abs(phi)>1.e-10*np.max(abs(phi)));rng=np.random.default_rng(996)
        x=occ[rng.choice(ids,min(8,len(ids)),replace=False)];prep=t.prepare(theta);logs=image_logs(prep,sec,x)
        su=rng.random((len(x),2));pu=rng.random((len(x),2));s=parameters(prep)
        multi=_multi_ratios(s,x,logs,sec.inverse,sec.coeff,sec.real,prep.jconstant,flat,su,pu,sec.gauge_mask)
        for k in range(2):
            old=_conditional_ratios(s,x,logs,sec.inverse,sec.coeff,sec.real,prep.jconstant,
                                  flat,su[:,k].copy(),pu[:,k].copy(),sec.gauge_mask)
            for a,b in zip(old,multi):np.testing.assert_allclose(a,b[:,k],rtol=1.e-10,atol=1.e-10)
        # Chain order must be frame-major for checkpoint/shard recording.
        one=conditional_rdm(t,theta,sec,x,logs,4,729,bonds)[3]
        m1=conditional_rdm_multi(t,theta,sec,x,logs,4,983,bonds,r1=1,r2=1)[3]
        m2=conditional_rdm_multi(t,theta,sec,x,logs,4,983,bonds,r1=2,r2=2)[3]
        np.testing.assert_array_equal(m1['pair_sources'],m2['pair_sources'][:,:1])
        np.testing.assert_array_equal(m1['rho_sources'],m2['rho_sources'][:,:1])
        for d in (one,m1,m2):
            for k,root in enumerate(x):
                for i in d['rho_sources'][k]:assert i in root
                valid=[e for e,(i,j) in enumerate(flat) if i in root and j in root]
                for a in d['pair_sources'][k]:assert a in (valid if valid else [-1])
        print('frame-major source recording exact',sparse,flush=True)
        print('multi independent ratios exact',sparse,'nodes',np.sum(~np.isfinite(logs.real)),flush=True)
if __name__=='__main__':test()
