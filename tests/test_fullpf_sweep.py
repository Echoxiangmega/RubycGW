"""Signed skew inverses, residual checks and large-root replay."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import FullSpaceTrial, logpf_batch, primitive_geometry
from fullpf_kernels import (_chain, _energy_products, _green_residual, _hop_support,
                            _inverse, _logpf_upper, _matrix, _rebuild, _row_data,
                            _sweep_inverse, balance_choices, parameters, proposals)


@pytest.mark.parametrize("n,scale", [(2,1.), (48,1.e-90), (66,1.), (104,1.e80), (176,1.)])
def test_skew_sweep_signed_inverse(n,scale):
    rng = np.random.default_rng(n)
    m = rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    a = (m-m.T)*scale
    # Force pivot swaps. Both rows and columns must return to particle order.
    if n>2:
        a[0,1],a[1,0] = 0.,0.
    saved = a.copy()
    inv,log = _sweep_inverse(a)
    np.testing.assert_array_equal(a,saved)
    np.testing.assert_array_equal(inv,-inv.T)
    np.testing.assert_allclose(a@inv,np.eye(n),atol=2.e-11)
    np.testing.assert_allclose(inv*scale,np.linalg.inv(a)*scale,atol=2.e-11)
    direct = logpf_batch(a[None])[0]
    np.testing.assert_allclose(np.exp(log-direct),1.,atol=1.e-10,rtol=0.)
    np.testing.assert_allclose(log,_logpf_upper(a.copy()),atol=1.e-12,rtol=0.)
    rebuilt,actual,ok = _rebuild(a)
    assert ok and abs(rebuilt-log.real)<1.e-10
    np.testing.assert_allclose(actual*scale,inv*scale,atol=2.e-11)


@pytest.mark.parametrize("last", [0.,1.e-13,1.e-7])
def test_unresolved_pivot_or_large_condition(last):
    a = np.zeros((66,66),complex)
    i = np.arange(0,len(a),2)
    a[i,i+1] = 1.
    a[-2,-1] = last
    a -= a.T.copy()
    log,inv,safe = _rebuild(a)
    ref,valid = _inverse(a)
    assert safe == valid == (last>1.e-10)
    if last:
        assert abs(log-np.log(last))<1.e-12
        np.testing.assert_allclose(inv,ref)
    else:
        assert np.isneginf(log)


def large_root():
    t = FullSpaceTrial(primitive_geometry(6,6),66,backflow=True,kernel_backend='numba')
    rng = np.random.default_rng(9502)
    th = rng.normal(0,.06,t.nparam)
    x = rng.choice(t.g.Ns,t.nf,replace=False)
    return t,parameters(t.prepare(th)),x


def test_green_residual_and_offdiagonal_error():
    t,s,x = large_root()
    r = _row_data(s,x)
    pt = np.empty((len(x),t.g.Ns),complex)
    a = _matrix(s,x,r,pt)
    local = _hop_support(s,t.edge_i,t.edge_j)
    inv,ok,gt,h = _energy_products(s,x,r,a,pt,local)
    assert ok
    p,g = np.ascontiguousarray(pt.T),np.ascontiguousarray(gt.T)
    assert _green_residual(s,x,r,a,inv,p,g)
    ref = np.linalg.inv(a)
    np.testing.assert_allclose(g,p@ref,atol=1.e-10)
    ij = local[:2]
    np.testing.assert_allclose(h[ij],(s[0]+p@ref@pt)[ij],atol=1.e-10)
    for delta in (1.e-4j,complex(np.nan,0)):
        bad = g.copy()
        bad[x[3],-1] += delta
        assert not _green_residual(s,x,r,a,inv,p,bad)


def test_large_root_walk_against_dense():
    t,s,x = large_root()
    rng = np.random.default_rng(4241)
    steps = 192
    slot,empty,glob,repl,logu = proposals(rng,1,steps,t.g.Ns,t.nf,.04)
    balance = balance_choices(rng,slot.shape,.4,.04)[0]
    def walk(dense):
        return _chain(s,x,slot[0],empty[0],glob[0],repl,logu[0],
                      1,0,1,steps,dense,balance,True,True)
    expected,actual = walk(True),walk(False)
    np.testing.assert_array_equal(actual[0],expected[0])
    assert actual[2:5] == expected[2:5]
    assert actual[2] > 0


@pytest.mark.parametrize('backflow',[False,True])
def test_block_pair_green_matches_dense_and_slot_replacements(backflow):
    from fullpf_kernels import _pair_products, _minor
    # 216 sites leave a partial final tile. Use complex F and nonsorted slots.
    t = FullSpaceTrial(primitive_geometry(6,6),66,backflow=backflow,kernel_backend='numba')
    rng = np.random.default_rng(191)
    th = rng.normal(0.,.08,t.nparam)
    s = parameters(t.prepare(th))
    order = rng.permutation(t.g.Ns)
    x = order[:t.nf]
    r = _row_data(s,x)
    pt = np.empty((len(x),t.g.Ns),complex)
    a = _matrix(s,x,r,pt)
    inv,safe,gt,h = _pair_products(s,x,r,a,pt)
    assert safe
    np.testing.assert_array_equal(h,-h.T)
    np.testing.assert_allclose(h,s[0]+pt.T@np.linalg.inv(a)@pt,atol=2.e-11)
    for count in (1,2):
        y = x.copy()
        y[:count] = order[t.nf:t.nf+count]
        ry = _row_data(s,y)
        actual = _minor(s,x,r,inv,gt,h,y,ry)
        before,after = logpf_batch(np.stack([a,_matrix(s,y,ry)]))
        np.testing.assert_allclose(actual,np.exp(after-before),atol=2.e-10,rtol=2.e-10)
