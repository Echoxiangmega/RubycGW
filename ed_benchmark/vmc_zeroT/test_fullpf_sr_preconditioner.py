"""Fused norms and exact preconditioner checks for both real design layouts."""
import numpy as np
from fullpf_sr import PfDesign,RealTRDesign
from unrestricted_sr import sample_cg_direction


def run_case(kind,m,n,b,k,scale,rank,shift,expected_solver):
    rng=np.random.default_rng(517)
    z=scale*(rng.normal(size=(m,n+b))+1j*rng.normal(size=(m,n+b)))/np.sqrt(m)
    j=scale*rng.normal(size=(m,k))/np.sqrt(m)
    design=PfDesign(z,j.copy(),n) if kind=='complex' else RealTRDesign(z,j.astype(complex),n)
    # Explicit design via selected-column API verifies physical parameter
    # ordering independent of whether n represents a PF pair or Slater Q.
    dense=design.columns(np.arange(design.shape[1]))
    for axis,got in enumerate(design.preconditioner_norms()):
        expected=np.sum(dense*dense,axis=axis)
        np.testing.assert_allclose(got,expected,rtol=2.e-14,atol=2.e-14)
        np.testing.assert_allclose(got,design.norms(axis),rtol=2.e-14,atol=2.e-14)
    force=rng.normal(size=len(design))
    gradient=design.T@force
    d,info=sample_cg_direction(design,gradient,force,shift,tol=1.e-8,maxiter=100,rank=rank)
    ref=np.linalg.solve(dense.T@dense+shift*np.eye(design.shape[1]),gradient)
    residual=np.linalg.norm(dense.T@(dense@d)+shift*d-gradient)/np.linalg.norm(gradient)
    assert residual<1.001e-8
    assert info['sr_precondition_solver']==expected_solver
    np.testing.assert_allclose(d,ref,rtol=3.e-6,atol=1.e-7)
    print(kind,design.shape,expected_solver,'residual',residual,
          'direction relative error',np.linalg.norm(d-ref)/np.linalg.norm(ref),flush=True)


def test_solver():
    for kind in ('complex','realTR'):
        # Generic orbital counts need not be a triangular PF pair count,
        # e.g. n=36 corresponds to a 12-site by 3-orbital Slater matrix.
        run_case(kind,24,36,4,7,1.,16,.05,'gram_cholesky')
        run_case(kind,16,6,0,0,600.,32,.5,'svd')


def test_sample_fallback_warm_start():
    from unittest.mock import patch
    from unrestricted_ansatz import sr_direction
    from unrestricted_sr import SampleSRConvergenceError
    rng=np.random.default_rng(92)
    design=rng.normal(size=(20,48))/np.sqrt(20)
    force=rng.normal(size=len(design))
    g=design.T@force
    shift,tol=.05,1.e-6
    matrix=design.T@design+shift*np.eye(design.shape[1])
    exact=np.linalg.solve(matrix,g)
    perturb=rng.normal(size=len(g))
    perturb*=1.3*tol*np.linalg.norm(g)/np.linalg.norm(matrix@perturb)
    near=exact+perturb
    residual=np.linalg.norm(matrix@near-g)/np.linalg.norm(g)
    assert residual>tol
    # Simulate a naturally near-converged exhausted sample solve. The
    # fallback must retain its fixed-shift iterate and check the original
    # equation rather than discard progress or silently damp the metric.
    with patch('unrestricted_sr.sample_cg_direction',
               side_effect=SampleSRConvergenceError(residual,tol,near)):
        d,info=sr_direction(design,g,shift,tol,maxiter=100,solver='cg',
                            sample_force=force,preconditioner='sample-lowrank')
    assert info['sr_sample_warm_start']
    assert info['sr_shift_effective']==shift and not info['sr_regularization_retries']
    assert info['sr_sample_initial_relative_residual']==residual
    assert np.linalg.norm(matrix@d-g)/np.linalg.norm(g)<=1.001*tol
    assert info['cg_iterations']<20
    print('warm sample fallback fixed shift, iterations',info['cg_iterations'],flush=True)


def test_bad_condition_guard():
    # A deliberately ill-conditioned metric must not run the extra
    # near-tolerance block. Preserve and report the ordinary adaptive
    # damping path when the requested shift cannot be solved.
    from unrestricted_ansatz import sr_direction
    from unrestricted_sr import SampleSRConvergenceError
    rng=np.random.default_rng(122);m,n=24,60
    u=np.linalg.qr(rng.normal(size=(m,m)))[0]
    v=np.linalg.qr(rng.normal(size=(n,m)))[0]
    design=(u*np.geomspace(1.,1.e5,m))@v.T
    force=rng.normal(size=m);g=design.T@force
    shift,tol=.05,1.e-8
    try:
        sample_cg_direction(design,g,force,shift,tol,maxiter=1,rank=1)
    except SampleSRConvergenceError as error:
        assert error.iterations==4 and error.residual>16*tol
    else:
        raise AssertionError('Ill-conditioned fixture unexpectedly solved')
    d,info=sr_direction(design,g,shift,tol,maxiter=1,solver='cg',sample_force=force,
                        preconditioner='sample-lowrank',precondition_rank=1)
    assert info['sr_regularization_retries']>=1 and info['sr_shift_effective']>shift
    assert info['sr_sample_iterations_before_fallback']==4
    assert not info['sr_sample_warm_start']
    reg=info['sr_shift_effective']+info['sr_relative_shift']*np.sum(design*design,axis=0)
    residual=np.linalg.norm(design.T@(design@d)+reg*d-g)/np.linalg.norm(g)
    assert residual<1.001*tol
    print('ill-conditioned guard, sample iterations 4, adaptive shift',
          info['sr_shift_effective'],'residual',residual,flush=True)


def test_auto_sample_gap():
    """Auto must not switch to expensive parameter CG just above the dual limit."""
    from unrestricted_ansatz import sr_direction
    from unittest.mock import patch
    rng=np.random.default_rng(2026)
    for kind in ('complex','realTR'):
        m,n,b,k=27,80,4,3
        z=(rng.normal(size=(m,n+b))+1j*rng.normal(size=(m,n+b)))/np.sqrt(m)
        j=rng.normal(size=(m,k))/np.sqrt(m)
        design=PfDesign(z,j,n) if kind=='complex' else RealTRDesign(z,j.astype(complex),n)
        force=rng.normal(size=len(design)); g=design.T@force
        shift=.05; tol=1.e-7; limit=len(design)-1
        assert limit<len(design)<min(4096,design.shape[1])
        d,info=sr_direction(design,g,shift,tol,maxiter=100,solver='auto',
                            dual_max_rows=limit,sample_force=force)
        residual=np.linalg.norm(design.T@(design@d)+shift*d-g)/np.linalg.norm(g)
        assert residual<=1.001*tol
        assert info['sr_shift_effective']==shift
        assert info['sr_precondition_solver'] in ('gram_cholesky','svd')
        # An explicit diagonal preconditioner still bypasses sample space.
        with patch('unrestricted_sr.sample_cg_direction',side_effect=AssertionError('unexpected sample solve')):
            d2,info2=sr_direction(design,g,shift,tol,maxiter=100,solver='auto',
                                  dual_max_rows=limit,sample_force=force,preconditioner='diagonal')
        assert info2['sr_shift_effective']==shift
        assert np.linalg.norm(d-d2)<=2.002*tol*np.linalg.norm(g)/shift
        print('auto dual-gap',kind,design.shape,'residual',residual,flush=True)


if __name__=='__main__':
    test_solver()
    test_sample_fallback_warm_start()
    test_bad_condition_guard()
    test_auto_sample_gap()
