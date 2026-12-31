"""Exact finite-support bridge identity, disjoint support and jackknife check."""
import numpy as np
from remeasure_vmc_pair_bridge import pair_estimate,jackknife_pair,jackknife_affine_pair,affine_at_v

def establish(psi,H):
    f=psi*psi; e=np.zeros(len(psi));mask=f>0
    e[mask]=(H@psi)[mask]/psi[mask];return f,e

def test_bridge_exact():
    H=np.array([[2.,.4,-.3,.5],[.4,-.5,.2,.1],[-.3,.2,1.,-.6],[.5,.1,-.6,-1.]])
    a=np.array([1.,2.,0.,1.]);b=np.array([0.,1.,3.,2.])
    f0,e0=establish(a,H);f1,e1=establish(b,H)
    # Use complete exact probability counts on both supports; includes
    # points that are nodes of one state and not the other.
    n=int(np.lcm(int(f0.sum()),int(f1.sum()))*10)
    x=np.r_[np.repeat(np.arange(4),np.rint(n*f0/f0.sum()).astype(int)),
            np.repeat(np.arange(4),np.rint(n*f1/f1.sum()).astype(int))]
    with np.errstate(divide='ignore'):
        d=np.log(f1[x])-np.log(f0[x])
    m0,m1,info=pair_estimate(d,e0[x],e1[x],n)
    np.testing.assert_allclose(info['log_Z1_over_Z0'],np.log(f1.sum()/f0.sum()),atol=1e-10)
    np.testing.assert_allclose([m0,m1],[a@H@a/(a@a),b@H@b/(b@b)],atol=1e-10)
    rng=np.random.default_rng(2026);n=32768
    x=np.r_[rng.choice(4,n,p=f0/f0.sum()),rng.choice(4,n,p=f1/f1.sum())]
    with np.errstate(divide='ignore'):d=np.log(f1[x])-np.log(f0[x])
    j=jackknife_pair(d,e0[x],e1[x],n,32)
    assert abs(j['delta']-(m1-m0))<6*j['SE_delta']
    assert j['overlap']>0
    # Same draws at all couplings: covariance of E and diagonal V slope
    # must reproduce a fresh paired jackknife at every target V.
    slope=np.array([0.,1.,2.,3.])[x]
    mean,cov=jackknife_affine_pair(d,e0[x],e1[x],slope,n,32)
    for dv in (-4.,-.4,0.,.1,1.5,17.):
        a=jackknife_pair(d,e0[x]+dv*slope,e1[x]+dv*slope,n,32)
        gap,se=affine_at_v(mean,cov,dv)
        np.testing.assert_allclose([gap,se],[a['delta'],a['SE_delta']],atol=1e-11,rtol=1e-11)
    assert np.linalg.eigvalsh(cov).min()>-1e-12
    print('PASS affine energy slope, full paired jackknife covariance over V')
    try:pair_estimate(np.r_[np.full(8,-np.inf),np.full(8,np.inf)],np.ones(16),np.ones(16),8)
    except ValueError:pass
    else:raise AssertionError('Disjoint support must not yield a bridge estimate')
    print('PASS exact finite Fock bridge energies, unknown relative norm, nodes, jackknife and disjoint support')
if __name__=='__main__':test_bridge_exact()
