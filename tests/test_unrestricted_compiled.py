"""Compiled kernels checked against the independent NumPy implementation."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import FullSpaceTrial,Metropolis,primitive_geometry,logpf_batch
from unrestricted_compiled import resolve_backend


@pytest.mark.parametrize('backflow',[False,True])
@pytest.mark.parametrize('strength',[0.,.04])
def test_full_sparse_pf_derivatives_match_dense_and_finite_differences(backflow,strength):
    pytest.importorskip('numba')
    trial = FullSpaceTrial(primitive_geometry(2,2),6,backflow=backflow,kernel_backend='numba')
    rng = np.random.default_rng(146)
    matrix,_,_ = trial.unpack(trial.initialize('random_pair',jitter=.07))
    theta = trial.pack(matrix,rng.normal(size=trial.nj)*.03,
        (rng.normal(size=trial.nb)+1j*rng.normal(size=trial.nb))*strength)
    occ = np.array([np.sort(rng.choice(trial.g.Ns,trial.nf,False)) for _ in range(12)])
    sparse = trial.logderivatives(occ,theta)
    dense = trial.dense_logderivatives(occ,theta)
    np.testing.assert_allclose(sparse,dense,rtol=3e-10,atol=3e-10)
    direction = rng.normal(size=trial.nparam);direction /= np.linalg.norm(direction)
    eps = 1e-6
    numeric = (trial.logpsi(occ,theta+eps*direction)-trial.logpsi(occ,theta-eps*direction))/(2*eps)
    np.testing.assert_allclose(sparse@direction,numeric,rtol=2e-6,atol=2e-6)
    # The two universal F scale/phase directions are constants before
    # centering, including at nonzero Jastrow and complex backflow.
    for factor in (1.,1j):
        gauge = trial.pack(factor*matrix)
        np.testing.assert_allclose(sparse@gauge,factor*trial.nf/2,atol=2e-10)
    trial.derivative_kernel = 'dense'
    np.testing.assert_array_equal(trial.logderivatives(occ,theta),dense)


def test_sparse_derivative_near_node_uses_dense_accuracy_guard():
    pytest.importorskip('numba')
    trial = FullSpaceTrial(primitive_geometry(2,2),4,kernel_backend='numba')
    rng = np.random.default_rng(147)
    f = rng.normal(size=(24,24))+1j*rng.normal(size=(24,24));f-=f.T.copy()
    f[:4,:4]=0.
    f[0,1]=1.;f[1,0]=-1.;f[2,3]=1e-12;f[3,2]=-1e-12
    theta=trial.pack(f)
    occ=np.array([[0,1,2,3],[5,8,9,13]])
    dense=trial.dense_logderivatives(occ,theta)
    got=trial.logderivatives(occ,theta)
    assert trial.derivative_fallbacks==1
    np.testing.assert_array_equal(got[0,:2*trial.norb],dense[0,:2*trial.norb])
    # The fallback evaluates a one-root batch; einsum may sum the small
    # Jastrow features in a different order than the two-root reference.
    np.testing.assert_allclose(got[0],dense[0],rtol=3e-15,atol=3e-13)
    np.testing.assert_allclose(got[1],dense[1],rtol=1e-12,atol=1e-12)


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
