"""Real SR and sample-space Woodbury must solve the same full metric."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import (FullSpaceTrial,primitive_geometry,ExactProblem,
    energy_gradient,sr_direction,mc_evaluation)
from unrestricted_sr import woodbury_direction,sample_cg_direction


@pytest.mark.parametrize('solver',['cg','woodbury'])
def test_diagonal_scaled_sr_solves_original_metric_without_deleting_coordinates(solver):
    from unrestricted_sr import diagonal_scaled_direction
    rng = np.random.default_rng(241)
    r = rng.normal(size=(24,80))*np.geomspace(.01,10,80)
    original = r.copy();force = rng.normal(size=len(r));g = r.T@force
    diagonal = np.einsum('ij,ij->j',r,r)
    damping = np.maximum(diagonal,diagonal.max()*1e-6)
    expected = np.linalg.solve(r.T@r+.05*np.diag(damping),g)
    got,info = diagonal_scaled_direction(r,g,.05,tol=1e-8,maxiter=300,
        solver=solver,sample_force=force)
    np.testing.assert_allclose(r,original,rtol=2e-15,atol=1e-14)
    np.testing.assert_allclose(got,expected,rtol=2e-5,atol=2e-7)
    assert info['sr_regularization']=='diagonal' and info['cg_relative_residual']<1e-8
    assert info['sr_regularization_retries']==0


def test_diagonal_sr_restores_input_on_solver_failure(monkeypatch):
    import unrestricted_ansatz
    from unrestricted_sr import diagonal_scaled_direction
    r = np.arange(40,dtype=float).reshape(5,8)/7;original = r.copy()
    def fail(*args,**kwargs):raise RuntimeError('forced diagonal failure')
    monkeypatch.setattr(unrestricted_ansatz,'sr_direction',fail)
    with pytest.raises(RuntimeError,match='forced diagonal failure'):
        diagonal_scaled_direction(r,np.ones(8),.05)
    np.testing.assert_allclose(r,original,rtol=2e-15,atol=1e-14)


def test_diagonal_sr_is_covariant_under_coordinate_rescaling():
    from unrestricted_sr import diagonal_scaled_direction
    rng = np.random.default_rng(242)
    r = rng.normal(size=(20,50));f = rng.normal(size=20);g = r.T@f
    factors = np.geomspace(.2,5,50)
    x,_ = diagonal_scaled_direction(r.copy(),g,.1,tol=1e-8,solver='woodbury',sample_force=f)
    y,_ = diagonal_scaled_direction(r*factors,g*factors,.1,tol=1e-8,solver='woodbury',sample_force=f)
    np.testing.assert_allclose(x,y*factors,rtol=1e-8,atol=1e-9)


def test_sample_block_preconditioner_preserves_requested_ridge_system():
    rng = np.random.default_rng(127)
    r = rng.normal(size=(160,240))*.03
    # Stiff collective columns and a rare, high-derivative configuration.
    r[:,:8] *= 1e4
    r[7,8:] *= 30
    f = rng.normal(size=len(r));g = r.T@f
    expected = np.linalg.solve(r.T@r+.05*np.eye(r.shape[1]),g)
    x,info = sample_cg_direction(r,g,f,.05,tol=1e-8,maxiter=100,rank=16)
    np.testing.assert_allclose(x,expected,rtol=2e-5,atol=2e-6)
    assert np.linalg.norm((r.T@r+.05*np.eye(r.shape[1]))@x-g)/np.linalg.norm(g)<1e-8
    assert info['sr_regularization_retries']==0 and info['sr_shift_effective']==.05
    assert info['sr_relative_shift']==0 and info['sr_cg_space']=='sample'
    dispatched,meta = sr_direction(r,g,.05,1e-8,100,solver='cg',sample_force=f,
        preconditioner='sample-lowrank',precondition_rank=16)
    np.testing.assert_array_equal(dispatched,x)
    assert meta['sr_cg_space']=='sample'


def test_sample_cg_never_discards_an_arbitrary_gradient_component():
    rng = np.random.default_rng(128)
    r = rng.normal(size=(20,60));f = rng.normal(size=20)
    g = r.T@f+rng.normal(size=60)*.01
    with pytest.raises(ValueError,match='full SR gradient'):
        sample_cg_direction(r,g,f,.1)
    x,info = sr_direction(r,g,.1,1e-9,200,solver='cg',sample_force=f,
        preconditioner='sample-lowrank')
    np.testing.assert_allclose((r.T@r+.1*np.eye(60))@x,g,atol=1e-8)
    assert info['sr_cg_space']=='parameter' and info['sr_sample_fallback']


def test_sample_cg_rejects_an_inaccurate_original_system_solution():
    rng = np.random.default_rng(129)
    r = rng.normal(size=(80,130));f = rng.normal(size=80)
    with pytest.raises(np.linalg.LinAlgError,match='parameter residual'):
        sample_cg_direction(r,r.T@f,f,.05,tol=1e-12,maxiter=1,rank=1)


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
def test_real_stacked_derivatives_preserve_gradient_metric_and_memory(ansatz):
    t = FullSpaceTrial(primitive_geometry(2,2),2,ansatz)
    theta = t.initialize(jitter=.05)
    ev = ExactProblem(t.g,2,1.5).evaluate(t,theta)
    g,j,alloc = energy_gradient(t,theta,ev,17,store_jacobian=True)
    gr,r,real_alloc = energy_gradient(t,theta,ev,17,store_jacobian=True,real_jacobian=True)
    np.testing.assert_array_equal(gr,g)
    np.testing.assert_allclose(r,np.concatenate([j.real,j.imag]),atol=1e-14)
    assert r.nbytes==j.nbytes==alloc['jacobian_bytes']==real_alloc['jacobian_bytes']
    rng = np.random.default_rng(116)
    v = rng.normal(size=t.nparam)
    np.testing.assert_allclose(r.T@(r@v),np.real(j.conj().T@(j@v)),atol=1e-12)


@pytest.mark.parametrize('complex_input',[False,True])
def test_woodbury_matches_dense_for_arbitrary_force_including_null_space(complex_input):
    rng = np.random.default_rng(117)
    j = rng.normal(size=(12,100))+1j*rng.normal(size=(12,100))
    r = np.concatenate([j.real,j.imag])
    g = rng.normal(size=100)
    expected = np.linalg.solve(r.T@r+.13*np.eye(100),g)
    x,info = sr_direction(j if complex_input else r,g,.13,1e-10,solver='woodbury')
    np.testing.assert_allclose(x,expected,rtol=1e-10,atol=1e-10)
    assert info['sr_solver_used']=='woodbury' and info['cg_relative_residual']<1e-10


def test_woodbury_residual_guard_falls_back_without_loosening_tolerance(monkeypatch):
    import unrestricted_sr
    rng = np.random.default_rng(118)
    r = rng.normal(size=(8,80));g = rng.normal(size=80)
    def fail(*args,**kwargs):raise np.linalg.LinAlgError('forced cancellation guard')
    monkeypatch.setattr(unrestricted_sr,'woodbury_direction',fail)
    x,info = sr_direction(r,g,.2,1e-9,maxiter=200,solver='woodbury')
    np.testing.assert_allclose((r.T@r+.2*np.eye(80))@x,g,rtol=1e-8,atol=1e-8)
    assert info['sr_solver_used']=='cg' and info['sr_woodbury_fallback']
    assert info['cg_relative_residual']<1e-9


def test_auto_solver_respects_sample_space_limit():
    rng = np.random.default_rng(119)
    r = rng.normal(size=(8,80));g = rng.normal(size=80)
    assert sr_direction(r,g,solver='auto')[1]['sr_solver_used']=='woodbury'
    assert sr_direction(r,g,solver='auto',dual_max_rows=4)[1]['sr_solver_used']=='cg'


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
def test_complex_mc_force_is_globally_phase_invariant_and_in_centered_metric_range(ansatz):
    rng = np.random.default_rng(120)
    t = FullSpaceTrial(primitive_geometry(2,2),6,ansatz)
    theta = t.initialize(jitter=.1)
    occ = np.array([np.sort(rng.choice(24,6,False)) for _ in range(32)])
    ev = mc_evaluation(t,theta,occ,1.5,8)
    assert abs(np.mean(ev.local).imag)>1e-5  # Exercises finite-pool imaginary noise.
    g,r,_ = energy_gradient(t,theta,ev,8,store_jacobian=True,real_jacobian=True)
    m,v,eta = t.unpack(theta)
    phase_direction = t.pack(1j*m,np.zeros_like(v),np.zeros_like(eta))
    np.testing.assert_allclose(g@phase_direction,0.,atol=1e-10)
    residual = np.sqrt(ev.weights)*(ev.local-ev.weights@ev.local)
    force = 2*np.r_[residual.real,residual.imag]
    np.testing.assert_allclose(r.T@force,g,rtol=1e-11,atol=1e-11)
    direction,info = sr_direction(r,g,shift=.1,solver='woodbury',sample_force=force)
    assert info['sr_woodbury_sample_force']
    np.testing.assert_allclose((r.T@r+.1*np.eye(t.nparam))@direction,g,rtol=1e-6,atol=1e-6)
    # A supplied sample force must never discard an extra arbitrary/null RHS.
    other = g+rng.normal(size=len(g))*.01
    _,info = sr_direction(r,other,shift=.1,solver='woodbury',sample_force=force)
    assert not info['sr_woodbury_sample_force']
