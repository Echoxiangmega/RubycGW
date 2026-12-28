"""Exact periodic subgroup, direct tied kernel, and release checks."""
import numpy as np
import run_unrestricted_vmc as runner
from fullpf_periodic_projection import periodic_trial, lift, restrict, quotient, release_perturbation, supercell_maps
from fullpf_symmetry import projectors
from fullpf_projected_sampler import image_logs,coherent_logs
from fullpf_projected import evaluate
from fullpf_projected_correlations import plans
from unrestricted_observables import OrderAccumulator

def test_restricted():
    cfg=dict(geometry='fullpf72',L1=2,L2=2,t=1.,t1=-.5,t2=.5,nf=4,filling='11/36',
             ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',
             pf_engine='fused',kernel_backend='numba',pf_threads=1,random_kind='mixed')
    g,nf=runner.geometry(cfg)
    t=runner.make_trial(g,nf,cfg);p=periodic_trial(t,cfg)
    rng=np.random.default_rng(72)
    tp=rng.normal(size=p.nparam)*.03
    theta=lift(t,p,tp)
    np.testing.assert_allclose(restrict(t,p,theta),tp,atol=1e-15)
    # Nontrivial supercell translation character must not be summed away.
    q=np.linalg.solve(g.M.T,np.array([1,0]))%1.
    try:
        quotient(p,projectors(g,','.join(map(str,q)),'none',False))
    except ValueError:
        pass
    else:
        raise AssertionError('A nontrivial H character must be rejected')
    x=np.array([np.sort(rng.choice(g.Ns,nf,replace=False)) for _ in range(4)])
    sec=projectors(g,'gamma','c3',True)
    short=quotient(p,sec)
    assert len(sec.coeff)==144 and len(short.coeff)==36
    prep=t.prepare(theta)
    logs=image_logs(prep,sec,x);small=image_logs(prep,short,x)
    np.testing.assert_allclose(np.exp(coherent_logs(small,short)-coherent_logs(logs,sec)),1,atol=1e-9)
    e,z,j=evaluate(t,theta,sec,x,logs,4.,True,batch=64)
    r,zz,jj=evaluate(t,theta,short,x,small,4.,True,batch=64,restriction=p)
    ref=np.column_stack(((p.expand.T@z[:,:t.norb].T).T,z[:,t.norb:]))
    def relative(a,b):return np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30)
    err=[relative(e,r),relative(ref,zz),relative(j,jj)]
    print('exact full vs quotient/tied energy, derivative, J',err,flush=True)
    assert max(err)<1e-8
    # Identity (raw) and non-backflow cases exercise the same direct orbit map.
    raw=projectors(g,'off','none')
    l=image_logs(prep,raw,x)
    e,z,j=evaluate(t,theta,raw,x,l,4.,True)
    ee,zz,jj=evaluate(t,theta,raw,x,l,4.,True,restriction=p)
    ref=np.column_stack(((p.expand.T@z[:,:t.norb].T).T,z[:,t.norb:]))
    assert max(relative(e,ee),relative(ref,zz),relative(j,jj))<1e-8
    # A vanishing backflow parameter uses the one-site row path while
    # retaining derivatives with respect to its inactive channels.
    tp0=tp.copy();tp0[-2*p.nb:]=0.
    theta0=lift(t,p,tp0)
    l0=image_logs(t.prepare(theta0),raw,x)
    e0,z0,j0=evaluate(t,theta0,raw,x,l0,4.,True)
    ee0,zz0,jj0=evaluate(t,theta0,raw,x,l0,4.,True,restriction=p)
    ref0=np.column_stack(((p.expand.T@z0[:,:t.norb].T).T,z0[:,t.norb:]))
    assert max(relative(e0,ee0),relative(ref0,zz0),relative(j0,jj0))<1.e-8
    # Symmetry-restricted raw correlation reconstruction covers all triangles.
    acc=OrderAccumulator(t,np.ones(len(x))/len(x))
    sites,_,refs,perms=plans(t,acc,False,supercell_maps(p))
    assert len(refs)==24 and len(perms)==4
    released,amp=release_perturbation(t,p,theta,.005,55)
    assert abs(amp-.005)<1e-12
    diff=t.unpack(released)[0][t.upper]-t.unpack(theta)[0][t.upper]
    assert np.linalg.norm(p.expand.T@diff)/np.linalg.norm(diff)<1e-10
    try:
        restrict(t,p,released)
    except ValueError:
        pass
    else:
        raise AssertionError('Released state must not be accepted by tied projector')
    print('PASS: direct tied derivative, exact quotient and verified nonperiodic release')

def test_individual_image_nodes():
    # A sparse periodic pair has many exactly zero individual group images,
    # even though the projected configuration has nonzero amplitude.
    cfg=dict(geometry='fullpf72',L1=2,L2=1,t=1.,t1=-.5,t2=.5,nf=2,filling='1/72',
             ansatz='pfaffian',backflow='none',jastrow_shells=4,trial_kind='fullpf_only',
             pf_engine='fused',kernel_backend='numba',pf_threads=1,random_kind='mixed')
    g,nf=runner.geometry(cfg)
    t=runner.make_trial(g,nf,cfg);p=periodic_trial(t,cfg)
    sec=projectors(g,'gamma','none',True);short=quotient(p,sec)
    theta=None
    for i in range(8):
        tp=np.zeros(p.nparam);tp[i]=1.
        th=lift(t,p,tp)
        f=t.unpack(th)[0]
        roots=np.array(np.where(np.triu(abs(f)>0,1))).T.astype(np.int64)
        images=image_logs(t.prepare(th),sec,roots)
        keep=np.isfinite(coherent_logs(images,sec).real)
        if np.any(keep):
            x=roots[keep][:1];a=images[keep][:1];theta=th
            break
    assert theta is not None and np.any(~np.isfinite(a.real))
    b=image_logs(t.prepare(theta),short,x)
    e,z,j=evaluate(t,theta,sec,x,a,4.,True,batch=16)
    ee,zz,jj=evaluate(t,theta,short,x,b,4.,True,batch=16,restriction=p)
    ref=np.column_stack(((p.expand.T@z[:,:t.norb].T).T,z[:,t.norb:]))
    np.testing.assert_allclose(e,ee,atol=1.e-10,rtol=1.e-9)
    np.testing.assert_allclose(ref,zz,atol=1.e-10,rtol=1.e-9)
    np.testing.assert_allclose(j,jj,atol=1.e-10,rtol=1.e-9)
    print('PASS: exact cofactor fallback on individually zero images')


if __name__=='__main__':
    test_restricted()
    test_individual_image_nodes()
