"""Column-pair kernels must preserve the scalar complex operation order."""
from pathlib import Path
import sys

import numpy as np
import pytest
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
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
