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
