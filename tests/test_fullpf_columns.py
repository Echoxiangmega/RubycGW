"""Column kernels must preserve the scalar complex operation order."""
from pathlib import Path
import sys

import numpy as np
import pytest
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from fullpf_columns import _add_tail
from fullpf_kernels import _logpf_upper, _pair_update, _sweep_inverse


@njit
def update_column_range(rows, start, stop, u, v):
    _pair_update(rows[0], rows[1], rows[2], start, stop, u, v)


@njit
def scalar_columns(rows, start, stop, u, v):
    for j in range(start, stop):
        rows[0, j] += u*rows[1, j] - v*rows[2, j]


@pytest.mark.parametrize('dtype', [np.complex128, np.complex64])
@pytest.mark.parametrize('stride', [1, 2, -1])
def test_column_range(dtype, stride):
    rng = np.random.default_rng(411)
    z = rng.normal(size=(3, 37, 2)).view(np.complex128)[:, :, 0].astype(dtype)
    u, v = dtype(.27+1.62j), dtype(-.14-.42j)
    for start in range(4):
        for size in range(14):
            expected, actual = z.copy(), z.copy()
            scalar_columns(expected[:, ::stride], start, start+size, u, v)
            update_column_range(actual[:, ::stride], start, start+size, u, v)
            # Includes untouched columns, source rows, and gaps between columns.
            np.testing.assert_array_equal(actual, expected)


def test_upper_only_in_c_f_and_reversed_storage():
    rng = np.random.default_rng(3194)
    for n in (0, 2, 6, 40, 66, 104):
        a = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
        a -= a.T.copy()
        inv, expected = _sweep_inverse(a)
        np.testing.assert_allclose(a @ inv, np.eye(n), atol=1.e-10)
        lower = np.tril_indices(n)
        for b in (a.copy(), a.copy(order='F'), np.empty_like(a)[::-1, ::-1]):
            b[:] = a
            b[lower] = complex(np.nan, np.nan)
            assert _logpf_upper(b) == expected
            assert np.all(np.isnan(b[lower]))


@pytest.mark.parametrize('shape', [(3, 3), (6, 4), (4, 6)])
def test_bad_skew_dimensions(shape):
    a = np.zeros(shape, complex)
    for function in (_sweep_inverse, _logpf_upper):
        with pytest.raises(ValueError, match='even square'):
            function(a)


@njit
def add_columns(dst, src, z):
    _add_tail(dst, src, z)


@njit
def scalar_add(dst, src, z):
    for j in range(len(src)):
        dst[j] += z*src[j]


@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
@pytest.mark.parametrize('step', [1, -1, 2])
def test_derivative_row_prefix(dtype, step):
    rng = np.random.default_rng(701)
    dst, src = (rng.normal(size=(2,70))+1j*rng.normal(size=(2,70))).astype(dtype)
    z = dtype(-.17-.38j)
    for begin in (0, 1, 3):
        for width in (0, 1, 2, 3, 4, 5, 7, 8, 9, 23, 31):
            ref, actual = dst.copy(), dst.copy()
            x = src[::step][begin:begin+width]
            scalar_add(ref[::step][begin:], x, z)
            add_columns(actual[::step][begin:], x, z)
            np.testing.assert_array_equal(actual, ref)


def test_sweep_ignores_unused_lower_triangle():
    rng = np.random.default_rng(382)
    for n in (2, 4, 6, 8, 10, 44, 66, 104):
        a = rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n))
        a -= a.T.copy()
        inv, log = _sweep_inverse(a)
        for other in (a.copy(), a.copy(order='F'), np.empty_like(a)[::-1, ::-1]):
            other[:] = a
            other[np.tril_indices(n)] = complex(np.nan, np.nan)
            saved = other.copy()
            compare, phase = _sweep_inverse(other)
            np.testing.assert_array_equal(compare, inv)
            np.testing.assert_array_equal(other, saved)
            assert phase == log


@pytest.mark.parametrize('with_backflow', [False, True])
def test_derivative_writes_only_requested_row(with_backflow):
    from fullpf_joint import write_root
    from fullpf_kernels import parameters, _matrix, _row_data
    from fullpf_projected import _workspace
    from unrestricted_ansatz import FullSpaceTrial, primitive_geometry

    t = FullSpaceTrial(primitive_geometry(3,3),16,backflow=with_backflow,kernel_backend='numba')
    rng = np.random.default_rng(728)
    theta = rng.normal(0.,.07,t.nparam)
    x = rng.permutation(t.g.Ns)[:t.nf]
    filled = np.full(t.g.Ns,-1)
    filled[x] = np.arange(t.nf)
    s = parameters(t.prepare(theta))
    r = _row_data(s,x)
    pt = np.empty((len(x),t.g.Ns),complex)
    inv = np.linalg.inv(_matrix(s,x,r,pt))
    inv = .5*(inv-inv.T)
    data = _workspace(t,3)
    for dst in data[:3]:
        dst.fill(np.nan)
    write_root(data,1,x,filled,r,inv,pt,True,None)
    np.testing.assert_array_equal(data[3],[False,True,False])
    for dst in data[:3]:
        assert np.isnan(dst[[0,2]]).all() and np.isfinite(dst[1]).all()
    z,j,eta = (dst[1] for dst in data[:3])
    got = np.concatenate([z,1j*z,j,eta,1j*eta])
    ref = t.dense_logderivatives(x[None],theta)[0]
    np.testing.assert_allclose(got,ref,rtol=2.e-10,atol=2.e-10)
