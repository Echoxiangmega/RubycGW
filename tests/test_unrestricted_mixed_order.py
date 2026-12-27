"""Coherent superpositions of different center-of-mass momenta."""
import csv
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import FullSpaceTrial,primitive_geometry
from geometry import make_ring3_supercell
from fullpf_mixed import discover,curve,MixedOrder,momenta
from fullpf_order import layout,measure,distances
from fullpf_vertex import vertex


def test_modulated_dimer_condensate_resolves_coherent_momenta():
    """m fixed-N dimers shared among n disjoint bonds. Phase winds with parity."""
    g = primitive_geometry(6,6)
    n = g.num_cells
    m = n//2
    signs = (-1.)**np.asarray(g.reps)[:,0]
    u = (1.+1j*signs)/np.sqrt(2.)
    rho = m*(n-m)/(n*(n-1))
    corr = rho*np.outer(u,u.conj())+(m/n-rho)*np.eye(n)
    raw = corr.reshape(n,1,n,1)/n
    _,dr,_ = layout(g)
    for names in (['gamma','m1'],['all'],['gamma'],['m1']):
        q = momenta(g,names)
        phase = np.exp(2j*np.pi*q@np.asarray(g.reps).T)
        value,coef,profile = discover(raw,phase)
        expected = m/n-rho+rho*n*(.5 if len(q)==1 else 1.)
        np.testing.assert_allclose(value,expected,atol=1.e-12)
        y = curve(raw,profile,dr)
        np.testing.assert_allclose(y.sum(),expected,atol=1.e-12)
        if len(q)>=2:
            np.testing.assert_allclose(np.sort(abs(coef[:,0])**2)[-2:],[.5,.5],atol=1.e-12)
            np.testing.assert_allclose(abs(np.vdot(u,profile[:,0]))/n,1.,atol=1.e-12)
            np.testing.assert_allclose(y[np.arange(n)!=g.reduce((0,0))[0]],rho,atol=1.e-12)


def test_mixed_fourier_projection_and_direct_wick_contraction():
    g = make_ring3_supercell(2,2)
    bonds,dr,_ = layout(g)
    n,b = bonds.shape[:2]
    rng = np.random.default_rng(325)
    f = rng.normal(size=(n*b,9))+1j*rng.normal(size=(n*b,9))
    raw = (f@f.conj().T).reshape(n,b,n,b)/n
    phase = np.exp(2j*np.pi*momenta(g,['gamma','k','kprime'])@np.asarray(g.reps).T)
    val,coeff,profile = discover(raw,phase)
    p = np.kron(phase,np.eye(b))
    hg = p@raw.reshape(n*b,n*b)@p.conj().T
    np.testing.assert_allclose(hg@coeff.ravel(),val*coeff.ravel(),atol=2.e-11)
    np.testing.assert_allclose(curve(raw,profile,dr).sum(),val,atol=2.e-11)
    gs = rng.normal(size=(3,g.Ns,g.Ns))+1j*rng.normal(size=(3,g.Ns,g.Ns))
    gs = .5*(gs+gs.conj().swapaxes(1,2))
    # Compute both normal contractions explicitly, with distinct chains.
    ia,ja = bonds.reshape(n*b,2).T
    direct = np.zeros((n*b,n*b),complex)
    for i,a in enumerate(gs):
        for j,c in enumerate(gs):
            if i==j:
                continue
            direct += (a[np.ix_(ia,ia)]*c[np.ix_(ja,ja)]-a[np.ix_(ia,ja)]*c[np.ix_(ja,ia)])/6
    expected = curve(direct.reshape(n,b,n,b)/n,profile,dr)
    _,normal,connected = vertex(gs,bonds,dr,profile,np.ones(n),np.zeros((3,n)),distances(g,bonds)[1])
    np.testing.assert_allclose(normal,expected.real,atol=1.e-11)
    np.testing.assert_allclose(connected,-normal,atol=1.e-11)


def test_mixed_holdout_and_momentum_guards(tmp_path):
    pytest.importorskip('numba')
    g = make_ring3_supercell(2,2)
    bonds,dr,labels = layout(g)
    n,b = bonds.shape[:2]
    options = dict(momenta=['gamma','k'],signature=[1.,-.5,.5,4.,11/36],sampling_seed=551)
    model = MixedOrder(g,bonds,dr,labels,6,2,options)
    def run(i,raw):
        if raw is not None:
            raw[:,0,:,0] = (1 if i<3 else 0.5)/n
            if i>=3:
                raw[:,1,:,1] = 500/n
        return i
    assert model.accumulate(run,6)==list(range(6))
    green = np.zeros((6,g.Ns,g.Ns),complex)
    report = model.write(tmp_path,green)
    assert report['sc_mixed_m2_cv']==pytest.approx(.5)
    assert report['sc_mixed_lambda_train']==pytest.approx(n)
    frozen = dict(options,reference=str(tmp_path/'mixed_pair_mode.npz'))
    check = MixedOrder(g,bonds,dr,labels,6,1,frozen)
    check.accumulate(run,6)
    assert check.write(tmp_path,green)['sc_mixed_mode_sha256']==report['sc_mixed_mode_sha256']
    with pytest.raises(ValueError,match='distinct'):
        MixedOrder(g,bonds,dr,labels,6,1,dict(frozen,independent=True))
    fresh = MixedOrder(g,bonds,dr,labels,6,2,dict(frozen,independent=True,sampling_seed=552))
    assert fresh.accumulate(run,6)==list(range(6))
    full = fresh.write(tmp_path,green)
    assert full['sc_mixed_heldout_chains']==6
    assert full['sc_mixed_m2_cv']==pytest.approx(.75)
    assert int(full['sc_mixed_discovery_seed'])==551
    with pytest.raises(ValueError,match='physical'):
        MixedOrder(g,bonds,dr,labels,6,1,dict(frozen,signature=[1.,-.5,.5,4.,13/36]))
    with pytest.raises(MemoryError):
        MixedOrder(g,bonds,dr,labels,6,1,dict(options,max_mib=.001))
    for bad in [['1/7,1/7'],['k','1/3,1/3'],['gamma','all'],[]]:
        with pytest.raises(ValueError):
            momenta(g,bad)


def test_single_mixed_q_reproduces_original_validation(tmp_path):
    pytest.importorskip('numba')
    g=primitive_geometry(2,2)
    t=FullSpaceTrial(g,8,backflow=True,kernel_backend='numba')
    t.pf_threads=2
    rng=np.random.default_rng(709)
    theta=rng.normal(size=t.nparam)*.09
    samples=np.stack([np.sort(rng.choice(g.Ns,t.nf,replace=False)) for _ in range(72)])
    settings=dict(momenta=['m2'],signature=[1.,-.5,.5,4.,1/3])
    summary=measure(t,theta,samples,tmp_path,6,2,712,'ab',mixed=settings)
    with (tmp_path/'pair_spectrum.csv').open() as f:
        rows=list(csv.DictReader(f))
    row=next(r for r in rows if abs(float(r['q1']))<1e-9 and abs(float(r['q2'])-.5)<1e-9)
    assert summary['sc_mixed_dimension']==27
    np.testing.assert_allclose(summary['sc_mixed_lambda_cv'],float(row['heldout']),atol=1.e-10)
    np.testing.assert_allclose(summary['sc_mixed_lambda_cv_error'],float(row['heldout_error']),atol=1.e-10)

def test_screen_compares_identical_frozen_profiles_only(tmp_path):
    from analyze_fullpf_order import frozen_mixed
    from fullpf_mixed import mode_digest
    import json
    points=[]
    q=np.array([[0.,0.],[1/3,1/3]])
    sig=np.array([1.,-.5,.5,4.,11/36])
    labels=np.array([[0,3,0,0]])
    coeff=np.array([[1.],[1j]])/np.sqrt(2.)
    for n in (72,216,288):
        root=tmp_path/str(n)
        root.mkdir()
        np.savez(root/'mixed_pair_mode.npz',q=q,coeff=coeff,labels=labels,signature=sig)
        digest=mode_digest(sig,q,coeff,labels)
        (root/'summary.json').write_text(json.dumps(dict(sc_mixed_status='finite_size_only',
            sc_mixed_mode_sha256=digest,sc_mixed_lambda_cv=n/60,sc_mixed_lambda_cv_error=.01,
            sc_mixed_m2_cv=.1,sc_mixed_m2_cv_error=.001,sc_mixed_far_cv=.1,sc_mixed_far_cv_error=.001)))
        points.append(dict(ns=n,model=['same'],shape=np.eye(2),filling='11/36',basis='ab',path=str(root)))
    assert frozen_mixed(points)['status']=='positive_pair_order_trend'
    np.savez(root/'mixed_pair_mode.npz',q=q,coeff=coeff[::-1],labels=labels,signature=sig)
    with pytest.raises(ValueError,match='coefficients'):
        frozen_mixed(points)
    summary=json.loads((root/'summary.json').read_text())
    summary['sc_mixed_mode_sha256']=mode_digest(sig,q,coeff[::-1],labels)
    (root/'summary.json').write_text(json.dumps(summary))
    with pytest.raises(ValueError,match='reference'):
        frozen_mixed(points)


@pytest.mark.parametrize('initial',[False,True])
def test_remeasurement_rejects_silent_state_substitution(tmp_path,initial):
    from measure_fullpf_order import read_parameters
    import hashlib
    import json
    theta=np.arange(19,dtype=float)
    tag='initial' if initial else 'final'
    source=tag+'_params.npz'
    np.savez(tmp_path/source,theta=theta)
    digest=hashlib.sha256(theta.tobytes()).hexdigest()
    (tmp_path/'summary.json').write_text(json.dumps({tag+'_parameter_sha256':digest}))
    name,actual,code=read_parameters(tmp_path,initial)
    assert name==source and code==digest
    np.testing.assert_array_equal(actual,theta)
    np.savez(tmp_path/source,theta=theta+1.)
    with pytest.raises(ValueError,match='hash'):
        read_parameters(tmp_path,initial)


def test_standalone_mixed_and_fermi_imports_do_not_require_training_driver(tmp_path):
    import os
    import subprocess
    directory=Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'
    env=dict(os.environ)
    env.pop('PYTHONPATH',None)
    source=(f'import sys; sys.path.insert(0,{str(directory)!r}); '
            'from fullpf_mixed import mode_digest; from fullpf_fermi import characterize; '
            'from fullpf_seeds import spectrum')
    subprocess.run([sys.executable,'-I','-c',source],cwd=tmp_path,env=env,check=True)
