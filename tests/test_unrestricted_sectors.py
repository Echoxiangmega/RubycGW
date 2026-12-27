"""Separate spin populations and a general interspecies orbital transformation."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('numba')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from fullpf_kernels import _row_data,_matrix
from fullpf_sectors import random_sector,sector_draw,sector_proposals
from unrestricted_ansatz import logpf_batch


def data(up,down):
    rng = np.random.default_rng(34521)
    n = 16
    f = rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    orbital = np.arange(n)
    # A moving particle can change both spins' rows. The support is directed.
    sites = np.stack((orbital,(orbital+8)%n,(orbital+1)%n),axis=1)
    weights = (rng.normal(size=sites.shape)+1j*rng.normal(size=sites.shape))*.04
    j = rng.normal(size=(n,n))*.07
    j += j.T.copy()
    s = (f-f.T,sites,weights,(up+down)/n,j,j.sum(axis=1))
    return s,random_sector(rng,8,8,up,down)


@pytest.mark.parametrize('up,down',[(4,4),(3,5),(8,2),(2,8),(0,6),(6,0)])
def test_sector_balance_and_dense_replay(up,down):
    s,x = data(up,down)
    results = []
    for threads,dense in ((1,False),(3,False),(1,True)):
        draws,final,stats = sector_draw(s,x,up,np.random.default_rng(177),20,4,
                                      threads=threads,dense=dense,global_probability=.2)
        assert np.all((draws<8).sum(axis=1)==up)
        assert np.all(np.diff(draws,axis=1)>0)
        assert np.all((final>=8).sum(axis=1)==down)
        assert stats['global_attempted']>0 and stats['global_accepted']>0
        results.append((draws,final,stats['accepted']))
    for actual in results[1:]:
        for a,b in zip(actual,results[0]):
            np.testing.assert_array_equal(a,b)


def test_fixed_spin_pfaffian_determinant_sign():
    rng = np.random.default_rng(727)
    for m in (1,2,3,4,5):
        p = rng.normal(size=(8,8))+1j*rng.normal(size=(8,8))
        a = np.zeros_like(p)
        f = np.block([[a,p],[-p.T,a]])
        s = f,np.arange(16)[:,None],np.zeros((16,1),complex),m/8,np.zeros((16,16)),np.zeros(16)
        xs = random_sector(rng,17,8,m,m)
        for x in xs:
            ref = (-1)**(m*(m-1)//2)*np.linalg.det(p[np.ix_(x[:m],x[m:]-8)])
            y = _matrix(s,x,_row_data(s,x))
            np.testing.assert_allclose(np.exp(logpf_batch(y[None])[0]),ref,rtol=1.e-12,atol=1.e-12)


def test_bad_sector_inputs():
    rng = np.random.default_rng(177)
    for u,d in ((3,4),(9,3),(0,0),(8,8),(-1,1)):
        with pytest.raises(ValueError):
            sector_proposals(rng,2,9,8,u,d)
    s,x = data(4,4)
    for y in (x[:,::-1],np.zeros_like(x),x-17,x.astype(float)):
        with pytest.raises(ValueError):
            sector_draw(s,y,4,rng,2)
    with pytest.raises(ValueError):
        sector_draw((s[0],s[1]+1,*s[2:]),x,4,rng,2)


@pytest.mark.parametrize('complex_hops',[True,False])
def test_sector_local_against_entire_fock_space(complex_hops):
    """36 Fock states, complex backflow, both hopping directions and U."""
    from itertools import combinations,product
    from fullpf_sectors import sector_local_energy
    rng=np.random.default_rng(910)
    occ=np.array([a+b for a,b in product(combinations(range(4),2),combinations(range(4,8),2))])
    f=rng.normal(size=(8,8))+1j*rng.normal(size=(8,8))
    f-=f.T.copy()
    sites=np.column_stack((np.arange(8),(np.arange(8)+4)%8,(np.arange(8)+1)%8))
    weights=(rng.normal(size=sites.shape)+1j*rng.normal(size=sites.shape))*.06
    j=rng.normal(size=(8,8))*.08
    j+=j.T.copy()
    s=(f,sites,weights,.5,j,j.sum(1))
    i=np.array([0,3,2,4,7,6])
    k=np.array([3,2,1,7,6,5])
    v=rng.normal(size=6)
    if complex_hops:
        v=v+1j*rng.normal(size=6)
    terms=i,k,v
    density=np.array([0,1,2,3,2,0]),np.array([4,5,6,7,2,3]),np.array([4.,4.,4.,4.,.17,-.4])
    basis={tuple(x):row for row,x in enumerate(occ)}
    h=np.zeros((len(occ),len(occ)),complex)
    psi=np.empty(len(occ),complex)
    for b,x in enumerate(occ):
        z=np.zeros(8)
        z[x]=1
        r=np.eye(8,dtype=complex)[x]
        for row,site in enumerate(x):
            for t,l in enumerate(sites[site]):
                r[row,l]+=weights[site,t]*(z[l]-.5)
        a=r@f@r.T
        pf=a[0,1]*a[2,3]-a[0,2]*a[1,3]+a[0,3]*a[1,2]
        psi[b]=pf*np.exp(.5*(z-.5)@j@(z-.5))
        h[b,b]=sum(val*z[src]*z[dst] for src,dst,val in zip(*density))
        for left,right,t in zip(*terms):
            for src,dst,val in [(right,left,t),(left,right,t.conjugate())]:
                if src in x and dst not in x:
                    y=x.tolist()
                    sign=(-1)**y.index(src)
                    y.remove(src)
                    sign*=(-1)**sum(l<dst for l in y)
                    y.append(dst)
                    h[basis[tuple(sorted(y))],b]+=sign*val
    expected=(h@psi)/psi
    for threads in (1,3):
        actual=sector_local_energy(s,occ,2,terms,density,threads=threads,chunk=5)
        np.testing.assert_allclose(actual,expected,rtol=2.e-11,atol=2.e-11)
    np.testing.assert_allclose(sector_local_energy(s,occ,2,None,density),h.diagonal())
    with pytest.raises(ValueError,match='spin-conserving'):
        sector_local_energy(s,occ,2,([0],[4],[1.]))
    with pytest.raises(ValueError,match='real'):
        sector_local_energy(s,occ,2,None,([0],[4],[2j]))
