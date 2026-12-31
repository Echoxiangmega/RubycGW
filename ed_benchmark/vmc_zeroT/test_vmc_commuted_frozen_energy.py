"""Complete finite-Fock energy identities for Slater/PF, including nodes."""
import itertools,numpy as np
from test_slater_symmetry import setup
from fullpf_symmetry import projectors
from fullpf_projected_sampler import coherent_logs
from slater_projected import image_logs,evaluate

from vmc_commuted_energy import partial_projector,commuted_energy,subgroup_pilot

def test():
    t,theta,_=setup(2);t.g._vmc_particle_number=2
    x=np.array(list(itertools.combinations(range(t.g.Ns),2)),np.int64)
    for P in (projectors(t.g,'gamma','lg_A1'),projectors(t.g,'gamma','sg_A1',True,.37),
              projectors(t.g,'1/2,0','none')):
        ll=image_logs(t.prepare(theta),P,x);lp=coherent_logs(ll,P);keep=np.isfinite(lp.real)
        w=np.exp(2*(lp[keep].real-lp[keep].real.max()));w/=w.sum()
        y=x[keep];logs=ll[keep]
        e=evaluate(t,theta,P,y,logs,4.)[0]
        Eref=float((w@e).real)
        for mode in ('identity','point','translation','union','full'):
            Q=partial_projector(t,P,mode)
            el=commuted_energy(t,theta,P,y,logs,4.,Eref,Q)
            assert abs((w@el).real-Eref)<1e-10
            if mode=='full':np.testing.assert_allclose(el,e,atol=1e-10,rtol=1e-9)
        groups=subgroup_pilot(t,theta,P,P,y,logs,w)
        assert groups
        for row in groups:
            q=row['projector'];el=commuted_energy(t,theta,P,y,logs,4.,Eref,q)
            assert abs((w@el).real-Eref)<1e-10
        assert groups[-1]['leakage']<1e-20
        print('PASS complete Fock energy identity',P.description(),'nonzero support',len(y),'subgroups',len(groups))

    # Intrinsic raw image nodes exercise absolute Hpsi fallback.
    q=np.zeros((t.g.Ns,2),complex);q[0,0]=1;q[1,1]=1;theta=t.pack(q)
    P=projectors(t.g,'gamma','none');y=np.array([[0,1]])
    ll=image_logs(t.prepare(theta),P,y)
    e=evaluate(t,theta,P,y,ll,4.)[0]
    el=commuted_energy(t,theta,P,y,ll,4.,float(e[0].real),P)
    np.testing.assert_allclose(el,e,atol=1e-12,rtol=1e-12)
    print('PASS intrinsic image-node absolute Hpsi fallback')

def test_pf():
    from unrestricted_ansatz import FullSpaceTrial,ExactProblem
    from geometry import make_ring3_supercell
    from fullpf_projected_sampler import image_logs as pf_logs
    from fullpf_projected import evaluate as pf_eval
    for sparse in (False,True):
        g=make_ring3_supercell(1,1,1.,-.5,.5);nf=2;g._vmc_particle_number=nf
        problem=ExactProblem(g,nf,4.);t=FullSpaceTrial(g,nf,backflow=True,kernel_backend='numba')
        t.fused_pf=True;t.pf_threads=1;theta=t.initialize('random_pair',rng_seed=61)
        if sparse:
            f=np.zeros((g.Ns,g.Ns),complex)
            for i,j,z in ((0,1,1.),(0,4,1j),(2,5,.7),(3,7,.4j)):
                f[i,j]=z;f[j,i]=-z
            theta=t.pack(f)
        for P in (projectors(g,'K','c3+'),projectors(g,'gamma','sg_A1',True,.37),projectors(g,'gamma','none')):
            x=problem.occ;ll=pf_logs(t.prepare(theta),P,x)
            lp=coherent_logs(ll,P);ok=np.isfinite(lp.real)
            w=np.exp(2*(lp[ok].real-lp[ok].real.max()));w/=w.sum();x=x[ok];ll=ll[ok]
            e=pf_eval(t,theta,P,x,ll,4.,batch=16)[0];Eref=float((w@e).real)
            for row in subgroup_pilot(t,theta,P,P,x,ll,w):
                el=commuted_energy(t,theta,P,x,ll,4.,Eref,row['projector'],batch=16)
                np.testing.assert_allclose((w@el).real,Eref,atol=1e-9,rtol=1e-9)
            el=commuted_energy(t,theta,P,x,ll,4.,Eref,P,batch=16)
            np.testing.assert_allclose(el,e,atol=1e-9,rtol=1e-9)
            print('PASS PF finite Fock and exact raw image nodes',sparse,P.description(),len(x))
if __name__=='__main__':test();test_pf()
