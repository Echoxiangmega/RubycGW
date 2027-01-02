"""The single-precision warm start is never an accepted SR equation."""
import numpy as np
from fullpf_sr import PfDesign,RealTRDesign
from unrestricted_sr import parameter_row_cg_direction
from unrestricted_ansatz import sr_direction

def test_row_warm_start():
    rng=np.random.default_rng(433)
    z=rng.normal(size=(128,32))+1j*rng.normal(size=(128,32))
    j=rng.normal(size=(128,4))
    for d in (PfDesign(z.copy(),j,25),RealTRDesign(z.copy(),j,25)):
        D=np.column_stack([d@u for u in np.eye(d.shape[1])])
        g=rng.normal(size=d.shape[1]); shift=.03
        truth=np.linalg.solve(D.T@D+shift*np.eye(len(g)),g)
        for warm in (1,40,200):
            u,info=sr_direction(d,g,shift,tol=1e-9,maxiter=100,solver='cg',
                parameter_row_rank=16,mixed_until=warm,mixed_max_mib=64)
            assert info['sr_mixed_iterations_used']>0
            assert info['sr_mixed_warm_residual'] is not None
            assert info['sr_shift_effective']==shift
            assert info['sr_fixed_shift_relative_residual']<=1.002e-9
            np.testing.assert_allclose(u,truth,rtol=1e-6,atol=1e-9)
        # With enough memory for the old preconditioner but not the
        # conservative mixed setup, the exact solver still succeeds.
        u0,i0=parameter_row_cg_direction(d,g,shift,1e-9,100,16,64)
        work=8*(6*16*len(g)+4*16*16+16*(len(d)+len(g)))
        budget=(1.25*d.nbytes+work)/2**20
        u,i=parameter_row_cg_direction(d,g,shift,1e-9,100,16,budget,mixed_until=100)
        assert i['sr_mixed_skip_reason']=='memory_limit'
        np.testing.assert_array_equal(u,u0)
    # Generic real matrices continue through the existing exact path.
    d=rng.normal(size=(128,68));g=rng.normal(size=68)
    u,i=parameter_row_cg_direction(d,g,.03,1e-9,100,16,64,mixed_until=100)
    assert i['sr_mixed_skip_reason']=='unsupported_design'
    assert i['sr_fixed_shift_relative_residual']<=1.002e-9


def test_bad_warm_trajectory_retries_exact(monkeypatch):
    import scipy.sparse.linalg as sla
    rng=np.random.default_rng(99)
    z=rng.normal(size=(128,32))+1j*rng.normal(size=(128,32))
    d=PfDesign(z,rng.normal(size=(128,4)),25)
    g=rng.normal(size=d.shape[1])
    true_cg=sla.cg;calls=[];exact_rhs=[]
    def cg(*a,**kw):
        calls.append(kw.get('x0'))
        if np.array_equal(a[1],g):
            exact_rhs.append(kw.get('x0'))
            if len(exact_rhs)==2:
                # Simulate failure after a good warm start. An optional
                # mixed residual correction receives a different RHS.
                return np.zeros_like(g),1
        return true_cg(*a,**kw)
    monkeypatch.setattr(sla,'cg',cg)
    u,i=parameter_row_cg_direction(d,g,.03,1e-9,100,16,64,mixed_until=40)
    assert i['sr_mixed_warm_accepted'] and i['sr_mixed_exact_retry']
    assert i['cg_retried'] and len(exact_rhs)==3 and exact_rhs[1] is not None and exact_rhs[2] is None
    assert np.linalg.norm(d.T@(d@u)+.03*u-g)/np.linalg.norm(g)<=1.002e-9


def test_mixed_residual_refinement_is_checked(monkeypatch):
    import scipy.sparse.linalg as sla
    rng=np.random.default_rng(744)
    z=rng.normal(size=(120,32))+1j*rng.normal(size=(120,32))
    d=PfDesign(z,rng.normal(size=(120,4)),25);g=rng.normal(size=d.shape[1]);shift=.05
    A=lambda x:d.T@(d@x)+shift*x
    D=np.column_stack([d@v for v in np.eye(len(g))])
    truth=np.linalg.solve(D.T@D+shift*np.eye(len(g)),g)
    calls=[];true_cg=sla.cg
    direction=rng.normal(size=len(g));direction*=5.e-5*np.linalg.norm(g)/np.linalg.norm(A(direction))
    def cg(*a,**kw):
        calls.append(a[1].copy())
        if len(calls)==1:
            return truth+direction,1
        return true_cg(*a,**kw)
    monkeypatch.setattr(sla,'cg',cg)
    u,i=parameter_row_cg_direction(d,g,shift,1.e-6,100,16,64,mixed_until=200)
    assert i['sr_mixed_refinement_accepted'] and i['sr_mixed_refinement_iterations']>0
    assert np.linalg.norm(g-A(u))/np.linalg.norm(g)<1.002e-6
    np.testing.assert_allclose(u,truth,rtol=3e-4,atol=2e-6)
