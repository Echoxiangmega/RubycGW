"""Physical/algorithmic checks for full-space primitive-cell VMC."""
import sys
from pathlib import Path
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import (FullSpaceTrial, primitive_geometry, particle_number,
    ExactProblem, logpf_batch, energy_gradient, sr_direction, FiniteDepthBFGS, Metropolis)


def test_geometry_and_parameter_count():
    g = primitive_geometry(2,2)
    assert g.Ns == 24 and g.num_cells == 4
    assert particle_number(g) == 6
    assert FullSpaceTrial(g,6,'slater').nparam == 2*24*6+7+8
    assert FullSpaceTrial(g,6,'pfaffian').nparam == 24*23+7+8
    assert primitive_geometry(2,3).Ns == 36
    with pytest.raises(ValueError):
        particle_number(primitive_geometry(3,3))
    with pytest.raises(ValueError):
        FullSpaceTrial(g,5,'pfaffian')


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
def test_complex_log_derivatives_and_local_energy(ansatz):
    rng = np.random.default_rng(18)
    g = primitive_geometry(2,2)
    trial = FullSpaceTrial(g,2,ansatz)
    theta = trial.initialize(jitter=.08)
    # Check nonzero Jastrow AND complex backflow, not just their zero limit.
    theta += rng.normal(size=theta.shape)*.015
    occ = np.array([[0,7],[3,19],[11,21]])
    analytic = trial.logderivatives(occ,theta)
    for _ in range(8):
        d = rng.normal(size=len(theta)); d /= np.linalg.norm(d)
        eps = 1e-6
        numeric = (np.exp(trial.logpsi(occ,theta+eps*d)-trial.logpsi(occ,theta))-
                   np.exp(trial.logpsi(occ,theta-eps*d)-trial.logpsi(occ,theta)))/(2*eps)
        np.testing.assert_allclose(analytic@d,numeric,rtol=2e-6,atol=1e-7)
    problem = ExactProblem(g,2,1.5)
    ev = problem.evaluate(trial,theta)
    local = trial.local_energies(problem.occ,theta,1.5,chunk=32)
    np.testing.assert_allclose(local,ev.local,rtol=2e-9,atol=2e-9)
    gradient,jac,_ = energy_gradient(trial,theta,ev,chunk=19,store_jacobian=True)
    streamed,none,alloc = energy_gradient(trial,theta,ev,chunk=7)
    assert none is None and alloc['jacobian_bytes'] == 0
    np.testing.assert_allclose(gradient,streamed,atol=2e-12)
    for _ in range(5):
        d = rng.normal(size=len(theta)); d /= np.linalg.norm(d)
        eps = 1e-6
        numeric = (problem.evaluate(trial,theta+eps*d).energy-
                   problem.evaluate(trial,theta-eps*d).energy)/(2*eps)
        np.testing.assert_allclose(gradient@d,numeric,rtol=2e-5,atol=2e-7)
    direction,info = sr_direction(jac,gradient,shift=.1,tol=1e-10,maxiter=1000)
    dense = np.real(jac.conj().T@jac)+.1*np.eye(trial.nparam)
    np.testing.assert_allclose(direction,np.linalg.solve(dense,gradient),rtol=1e-7,atol=1e-8)
    assert info['cg_relative_residual'] < 1e-8


def test_slater_embedded_in_pfaffian_and_node_derivative():
    rng = np.random.default_rng(19)
    g = primitive_geometry(2,2)
    det = FullSpaceTrial(g,6,'slater')
    pf = FullSpaceTrial(g,6,'pfaffian')
    q = np.linalg.qr(rng.normal(size=(24,6))+1j*rng.normal(size=(24,6)))[0]
    j = np.kron(np.eye(3),np.array([[0,1],[-1,0]]))
    v = rng.normal(size=7)*.03
    eta = (rng.normal(size=4)+1j*rng.normal(size=4))*.02
    td,tp = det.pack(q,v,eta),pf.pack(q@j@q.T,v,eta)
    occ = np.array([np.sort(rng.choice(24,6,replace=False)) for _ in range(20)])
    np.testing.assert_allclose(np.exp(det.logpsi(occ,td)-pf.logpsi(occ,tp)),1.,atol=1e-10)
    # Six-particle Pfaffian: test elimination/chain rules beyond the trivial
    # 2-by-2 Pfaffian, including nonzero complex backflow.
    tp = pf.initialize(jitter=.05)+rng.normal(size=pf.nparam)*.01
    derivative = pf.logderivatives(occ[:3],tp)
    for _ in range(4):
        d = rng.normal(size=pf.nparam); d /= np.linalg.norm(d)
        eps = 1e-6
        numeric = (np.exp(pf.logpsi(occ[:3],tp+eps*d)-pf.logpsi(occ[:3],tp))-
                   np.exp(pf.logpsi(occ[:3],tp-eps*d)-pf.logpsi(occ[:3],tp)))/(2*eps)
        np.testing.assert_allclose(derivative@d,numeric,rtol=1e-5,atol=1e-7)
    # Exact zeros must retain derivatives: psi*grad(log psi) alone loses them.
    p2 = FullSpaceTrial(g,2,'pfaffian',backflow=False)
    f = np.zeros((24,24),complex); f[0,1]=1.; f[1,0]=-1.
    th = p2.pack(f)
    problem = ExactProblem(g,2,1.5)
    ev = problem.evaluate(p2,th)
    grad,_,_ = energy_gradient(p2,th,ev,chunk=32)
    for k in np.flatnonzero(abs(grad)>1e-10)[:5]:
        eps = 1e-6; d = np.eye(1,len(th),k).ravel()*eps
        numeric = (problem.evaluate(p2,th+d).energy-problem.evaluate(p2,th-d).energy)/(2*eps)
        np.testing.assert_allclose(grad[k],numeric,atol=1e-6)


def test_bfgs_recursion_matches_dense_and_restarts():
    rng = np.random.default_rng(20)
    p,depth = 9,3
    opt = FiniteDepthBFGS(depth)
    b = np.eye(p)
    h = rng.normal(size=(p,p)); h = h.T@h+np.eye(p)
    for k in range(6):
        g = rng.normal(size=p)
        np.testing.assert_allclose(opt.direction(g),b@g,rtol=1e-10,atol=1e-10)
        s = rng.normal(size=p); y=h@s
        info = opt.update(s,y)
        rho = 1/(s@y)
        left = np.eye(p)-rho*np.outer(s,y)
        b = left@b@left.T+rho*np.outer(s,s)
        if (k+1)%depth == 0:
            assert info['bfgs_reset'] and opt.nbytes == 0
            b = np.eye(p)
    assert not opt.update(np.ones(p),-np.ones(p))['bfgs_secant_accepted']


def test_sr_retry_and_explicit_memory_guard():
    rng = np.random.default_rng(88)
    jac = rng.normal(size=(20,9))+1j*rng.normal(size=(20,9))
    gradient = rng.normal(size=9)
    direction,info = sr_direction(jac,gradient,shift=.1,tol=1e-10,maxiter=3)
    assert info['cg_retried'] and info['cg_info'] == 0
    np.testing.assert_allclose((np.real(jac.conj().T@jac)+.1*np.eye(9))@direction,gradient,atol=1e-9)
    with pytest.raises(RuntimeError,match='SR CG failed'):
        sr_direction(jac,gradient,shift=.1,tol=1e-12,maxiter=1,adaptive=False)
    g = primitive_geometry(2,2)
    trial = FullSpaceTrial(g,2,'slater')
    theta = trial.initialize()
    ev = ExactProblem(g,2,1.).evaluate(trial,theta)
    with pytest.raises(MemoryError,match='SR Jacobian needs'):
        energy_gradient(trial,theta,ev,store_jacobian=True,max_jacobian_mib=.001)


def test_adaptive_sr_reports_and_solves_regularized_metric():
    rng = np.random.default_rng(186)
    jac = (rng.normal(size=(50,24))+1j*rng.normal(size=(50,24)))*np.logspace(-5,5,24)
    force = rng.normal(size=24)
    with pytest.raises(RuntimeError,match='SR CG failed'):
        sr_direction(jac,force,tol=1e-6,maxiter=1,adaptive=False)
    direction,info = sr_direction(jac,force,tol=1e-6,maxiter=1)
    assert info['sr_regularization_retries'] > 0 and info['sr_relative_shift'] > 0
    metric = np.real(jac.conj().T@jac)
    regularized = metric+np.diag(info['sr_shift_effective']+info['sr_relative_shift']*np.diag(metric))
    residual = np.linalg.norm(regularized@direction-force)/np.linalg.norm(force)
    assert residual < 1.01e-6
    with pytest.raises(FloatingPointError,match='Nonfinite SR'):
        sr_direction(np.full((2,2),np.nan),np.ones(2))


def test_metropolis_recovers_exact_energy():
    g = primitive_geometry(2,2)
    trial = FullSpaceTrial(g,2,'pfaffian',backflow=False)
    theta = trial.initialize(jitter=.05)
    ev = ExactProblem(g,2,1.).evaluate(trial,theta)
    sampler = Metropolis(trial,theta,chains=16,rng_seed=11)
    occ,acceptance = sampler.draw(theta,4096,burn=64,thin=2)
    eloc = trial.local_energies(occ,theta,1.,chunk=64)
    assert 0 < acceptance < 1
    assert abs(eloc.real.mean()-ev.energy) < .08


def test_custom_sweep_size_preserves_default_and_target_distribution():
    g = primitive_geometry(2,2)
    trial = FullSpaceTrial(g,2,'pfaffian',backflow=False)
    theta = trial.initialize(jitter=.05)
    default = Metropolis(trial,theta,rng_seed=11,chains=16)
    explicit = Metropolis(trial,theta,rng_seed=11,chains=16,sweep_size=2)
    a,aa = default.draw(theta,64,burn=4,thin=2)
    b,bb = explicit.draw(theta,64,burn=4,thin=2)
    np.testing.assert_array_equal(a,b)
    assert aa == bb and default.sweep_size == 2
    short = Metropolis(trial,theta,rng_seed=11,chains=16,sweep_size=1)
    occ,acceptance = short.draw(theta,4096,burn=64,thin=2)
    exact = ExactProblem(g,2,1.).evaluate(trial,theta)
    energy = trial.local_energies(occ,theta,1.,chunk=64).real.mean()
    assert abs(energy-exact.energy) < .1 and 0 < acceptance < 1
    assert occ.shape == (4096,2)
    for size in (0,-1,1.5):
        with pytest.raises(ValueError,match='sweep_size'):
            Metropolis(trial,theta,sweep_size=size)


def test_windows_memory_accounting_without_resource(monkeypatch):
    from types import SimpleNamespace
    import run_unrestricted_vmc as runner
    monkeypatch.setattr(runner,'_resource',None)
    monkeypatch.setattr(runner.sys,'platform','win32')
    memory = SimpleNamespace(rss=123456,peak_wset=234567)
    process = SimpleNamespace(memory_info=lambda:memory)
    monkeypatch.setattr(runner,'_psutil',SimpleNamespace(Process=lambda:process))
    assert runner.rss_bytes() == 123456
    assert runner.peak_rss_bytes() == 234567
    monkeypatch.setattr(runner,'_psutil',None)
    with pytest.raises(RuntimeError,match='pip install psutil'):
        runner.rss_bytes()
