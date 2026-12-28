"""Exact TR design view vs dense convention, update and selected columns."""
import numpy as np
from types import SimpleNamespace
from fullpf_projected import sr_system
from unrestricted_ansatz import sr_direction


def test_real_tr():
    rng=np.random.default_rng(320)
    m,n,b,k=64,17,3,4
    z=rng.normal(size=(m,n+b))+1j*rng.normal(size=(m,n+b))
    j=rng.normal(size=(m,k))+1j*rng.normal(size=(m,k))
    w=rng.random(m);w/=w.sum()
    loc=rng.normal(size=m)
    cent=lambda x:(x-w@x)*np.sqrt(w)[:,None]
    c=cent(z);q=cent(j)
    ref=np.column_stack((c[:,:n].real,-c[:,:n].imag,q.real,c[:,n:].real,-c[:,n:].imag))
    f=2*np.sqrt(w)*(loc-w@loc)
    t=SimpleNamespace(norb=n,nparam=2*(n+b)+k)
    design,g,ff=sr_system(t,SimpleNamespace(real=True),w,loc,z.copy(),j.copy())
    p=rng.normal(size=design.shape[1]);v=rng.normal(size=len(design));ids=rng.integers(0,design.shape[1],10)
    np.testing.assert_allclose(ref@p,design@p)
    np.testing.assert_allclose(ref.T@v,design.T@v)
    np.testing.assert_allclose(ref[:,ids],design.columns(ids))
    np.testing.assert_allclose(np.sum(ref*ref,0),design.norms(0))
    np.testing.assert_allclose(np.sum(ref*ref,1),design.norms(1))
    np.testing.assert_allclose(ref.T@f,g)
    np.testing.assert_allclose(ff,f)
    for solver in ('woodbury','cg'):
        a,_=sr_direction(ref,g,.05,solver=solver,sample_force=f)
        b,_=sr_direction(design,g,.05,solver=solver,sample_force=f)
        error=np.linalg.norm(a-b)/np.linalg.norm(a)
        print(solver,'direction relative error',error)
        assert error<1e-7
    assert design.nbytes<=ref.nbytes+8*m*k
    print('PASS: exact TR projection design and SR, no duplicate real Jacobian')


if __name__=='__main__':
    test_real_tr()
