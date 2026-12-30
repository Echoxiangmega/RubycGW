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


if __name__=='__main__':test_solver()
