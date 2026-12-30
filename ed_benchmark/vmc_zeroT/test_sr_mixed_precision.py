"""Optional early mixed sample CG is accepted only at original ridge residual."""
import numpy as np
from unittest.mock import patch
from fullpf_sr import PfDesign,RealTRDesign
from unrestricted_sr import sample_cg_direction,SampleSRConvergenceError,_single_precision_sample_products
from unrestricted_ansatz import sr_direction

def fixture(real,scale=1.):
    rng=np.random.default_rng(517)
    m,n,b,k=36,72,4,5
    z=scale*(rng.normal(size=(m,n+b))+1j*rng.normal(size=(m,n+b)))/np.sqrt(m)
    j=scale*rng.normal(size=(m,k))/np.sqrt(m)
    d=RealTRDesign(z,j.astype(complex),n) if real else PfDesign(z,j,n)
    force=rng.normal(size=len(d));g=d.T@force
    return d,force,g

def residual(d,u,g,shift):
    return np.linalg.norm(d.T@(d@u)+shift*u-g)/np.linalg.norm(g)

def test_exact_and_memory():
    for real in (False,True):
        d,f,g=fixture(real)
        shift=.05;tol=1.e-7
        mat=d.columns(np.arange(d.shape[1]))
        ref=np.linalg.solve(mat.T@mat+shift*np.eye(d.shape[1]),g)
        exact,old=sample_cg_direction(d,g,f,shift,tol,maxiter=100,rank=16)
        for mixed in (100,300):
            u,info=sample_cg_direction(d,g,f,shift,tol,maxiter=100,rank=16,mixed_until=mixed,mixed_max_mib=64)
            assert info['sr_mixed_iterations_used']>0
            assert info['sr_shift_effective']==shift
            assert residual(d,u,g,shift)<=1.001*tol
            np.testing.assert_allclose(u,ref,rtol=5.e-6,atol=5.e-7)
        u,info=sample_cg_direction(d,g,f,shift,tol,maxiter=100,rank=16,mixed_until=300,mixed_max_mib=0)
        assert info['sr_mixed_skip_reason']=='memory_limit' and info['sr_mixed_iterations_used']==0
        np.testing.assert_array_equal(u,exact)
        print('realTR' if real else 'complex','mixed exact residual',residual(d,u,g,shift),'memory skip exact',flush=True)

def test_retry_and_overflow():
    d,f,g=fixture(False);tol=1e-7;shift=.05
    args=dict(tol=tol,maxiter=100,solver='auto',dual_max_rows=len(d)-1,
              sample_force=f,precondition_rank=16,mixed_until=100,mixed_max_mib=64)
    real_sample=sample_cg_direction
    attempts=[]
    def fail_mixed(*a,**kw):
        mixed=kw.get('mixed_until',a[8] if len(a)>8 else 0);attempts.append(mixed)
        if mixed:raise SampleSRConvergenceError(.1,tol,np.zeros_like(g),3)
        return real_sample(*a,**kw)
    with patch('unrestricted_sr.sample_cg_direction',side_effect=fail_mixed):
        u,info=sr_direction(d,g,shift,**args)
    assert attempts==[100,0] and info['sr_mixed_retry_exact']
    assert info['sr_shift_effective']==shift and residual(d,u,g,shift)<=1.001*tol
    # Float64 finite inputs can overflow the optional FP32 copy. The
    # eligibility check must reject that copy without modifying the input.
    huge,_,_=fixture(False,1e40)
    before=huge.z.copy()
    out,reason=_single_precision_sample_products(huge,16,64)
    assert out is None and reason=='single_precision_overflow'
    np.testing.assert_array_equal(before,huge.z)
    print('mixed failure retried exact shift; FP32 overflow rejected',flush=True)

def test_ill_conditioned():
    for real in (False,True):
        rng=np.random.default_rng(77)
        m,n=24,64
        u=np.linalg.qr(rng.normal(size=(m,m)))[0]
        v=np.linalg.qr(rng.normal(size=(n,m)))[0]
        z=((u*np.geomspace(.1,1.e3,m))@v.T).astype(complex)
        z+=.1j*z
        j=rng.normal(size=(m,3))
        d=RealTRDesign(z,j.astype(complex),n) if real else PfDesign(z,j,n)
        f=rng.normal(size=len(d));g=d.T@f
        shift=.05;tol=1e-6
        x,info=sr_direction(d,g,shift,tol=tol,maxiter=100,solver='auto',dual_max_rows=len(d)-1,
                         sample_force=f,mixed_until=200,mixed_max_mib=64,precondition_rank=8)
        reg=info['sr_shift_effective']+info.get('sr_relative_shift',0)*d.norms(0)
        r=np.linalg.norm(d.T@(d@x)+reg*x-g)/np.linalg.norm(g)
        assert r<=1.001*tol
        # Any adaptive change is still observed in the original info.
        assert info['sr_shift_effective']>=shift
        print('ill-conditioned','TR' if real else 'complex','checked residual',r,
              'shift',info['sr_shift_effective'],'mixed',info.get('sr_mixed_iterations_used'),flush=True)

if __name__=='__main__':
    test_exact_and_memory();test_retry_and_overflow();test_ill_conditioned()
