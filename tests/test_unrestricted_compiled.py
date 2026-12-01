"""Compiled kernels checked against the independent NumPy implementation."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import FullSpaceTrial,Metropolis,primitive_geometry,logpf_batch
from unrestricted_compiled import resolve_backend


def test_optional_backend_without_numba(monkeypatch):
    import unrestricted_compiled as compiled
    monkeypatch.setattr(compiled.importlib.util,'find_spec',lambda name:None)
    assert resolve_backend('auto')=='numpy'
    assert resolve_backend('numpy')=='numpy'
    with pytest.raises(ImportError,match='install'):
        resolve_backend('numba')


def test_compiled_pfaffian_pivots_nodes_and_dynamic_range():
    pytest.importorskip('numba')
    from unrestricted_compiled import kernels
    rng = np.random.default_rng(88)
    for n in (0,2,6,14,72):
        a = rng.normal(size=(4,n,n))+1j*rng.normal(size=(4,n,n))
        a = a-a.swapaxes(1,2)
        for scale in (1e-80,1.,1e80):
            want = logpf_batch(a*scale); got = kernels()[0](a*scale)
            np.testing.assert_allclose(got.real,want.real,atol=2e-10)
            np.testing.assert_allclose(np.exp(1j*(got.imag-want.imag)),1.,atol=2e-11)
    nodes = np.zeros((2,8,8),complex)
    assert np.all(np.isneginf(kernels()[0](nodes).real))


def test_compiled_chain_energies_and_derivatives_against_numpy():
    pytest.importorskip('numba')
    rng = np.random.default_rng(644)
    g = primitive_geometry(2,2)
    slow = FullSpaceTrial(g,12,kernel_backend='numpy')
    fast = FullSpaceTrial(g,12,kernel_backend='numba')
    f,_,_ = slow.unpack(slow.initialize('random_pair',jitter=.08))
    theta = slow.pack(f,rng.normal(size=slow.nj)*.03,
                      (rng.normal(size=slow.nb)+1j*rng.normal(size=slow.nb))*.04)
    left = Metropolis(slow,theta,81,chains=4,sweep_size=5)
    right = Metropolis(fast,theta,81,chains=4,sweep_size=5)
    for iteration in range(3):
        x,acc = left.draw(theta,32,burn=2,thin=2)
        y,bcc = right.draw(theta,32,burn=2,thin=2)
        np.testing.assert_array_equal(x,y)
        assert acc==bcc and left.rng.bit_generator.state==right.rng.bit_generator.state
        np.testing.assert_allclose(fast.local_energies(x,theta,1.5,8),slow.local_energies(x,theta,1.5,8),rtol=2e-9,atol=2e-9)
        np.testing.assert_allclose(fast.logderivatives(x[:4],theta),slow.logderivatives(x[:4],theta),rtol=2e-10,atol=2e-10)
        theta += rng.normal(size=len(theta))*.0001


def test_periodic_tied_derivatives_use_all_sparse_backflow_terms():
    pytest.importorskip('numba')
    from run_unrestricted_vmc import geometry,make_trial
    cfg=dict(geometry='periodic72',L1=2,L2=1,t=1.,t1=-.5,t2=.5,
             filling='1/4',nf=12,ansatz='pfaffian',backflow='bond',jastrow_shells=4)
    g,nf = geometry(cfg)
    slow=make_trial(g,nf,dict(cfg,kernel_backend='numpy'))
    fast=make_trial(g,nf,dict(cfg,kernel_backend='numba'))
    theta=slow.initialize('random_pair',jitter=.05)
    theta[-8:] += np.linspace(-.03,.04,8)
    rng=np.random.default_rng(451)
    occ=np.array([np.sort(rng.choice(g.Ns,nf,replace=False)) for _ in range(5)])
    np.testing.assert_allclose(fast.logderivatives(occ,theta),slow.logderivatives(occ,theta),rtol=2e-9,atol=2e-9)
