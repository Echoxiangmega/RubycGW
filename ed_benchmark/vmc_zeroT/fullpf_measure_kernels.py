"""Sample momentum occupation and pair matrices from the same root cache."""
import numpy as np
from fullpf_kernels import (jit, logpf, _matrix, _inverse, _row_data, _minor, _products,
                            _jastrow, _jhop)


@jit
def _ratio(s, x, r, a, inv, gt, h, safe, y, j0, src, dst):
    ry = _row_data(s, y)
    if safe:
        ratio = _minor(s, x, r, inv, gt, h, y, ry)
    if not safe or not np.isfinite(ratio) or abs(ratio) < 1.e-10:
        ratio = np.exp(logpf(_matrix(s, y, ry))-logpf(a))
    dj = _jhop(s, x, src, dst) if src >= 0 else _jastrow(s, y)-j0
    return np.conj(ratio)*np.exp(dj)


@jit
def accumulate(s, samples, origins, bonds, differences, spatial=None):
    """Ket P=c_i c_j, bra P^dag=c_l^dag c_k^dag.

    Replace particle slots i->k, j->l, keeping their original positions in
    the exterior product. This includes both signs, even on shared sites.
    """
    nc, nb = bonds.shape[:2]
    rho = np.zeros((nc, 6, 6), np.complex128)
    pair = np.zeros((nc, nb, nb), np.complex128)
    index = np.empty(len(s[0]), np.int64)
    for b, x in enumerate(samples):
        index[:] = -1
        for slot, i in enumerate(x):
            index[i] = slot
        r = _row_data(s, x)
        a = _matrix(s, x, r)
        inv, safe = _inverse(a)
        gt, h = _products(s, x, r, inv, True)
        j0 = _jastrow(s, x)
        y = x.copy()
        for t in origins[b]:
            for c in range(nc):
                dr = differences[c,t]
                for col in range(6):
                    i = 6*t+col
                    if index[i] < 0:
                        continue
                    for row in range(6):
                        k = 6*c+row
                        if k == i:
                            value = 1.+0j
                        elif index[k] < 0:
                            y[index[i]] = k
                            value = _ratio(s, x, r, a, inv, gt, h, safe, y, j0, i, k)
                            y[index[i]] = i
                        else:
                            continue
                        rho[dr, row, col] += value
                        if spatial is not None:
                            spatial[k, i] += value
                for col in range(nb):
                    i, j = bonds[t, col]
                    if index[i] < 0 or index[j] < 0:
                        continue
                    for row in range(nb):
                        k, l = bonds[c, row]
                        if index[k] >= 0 and k != i and k != j:
                            continue
                        if index[l] >= 0 and l != i and l != j:
                            continue
                        if i == k and j == l:
                            pair[dr, row, col] += 1.
                            continue
                        y[index[i]], y[index[j]] = k, l
                        pair[dr, row, col] += _ratio(s, x, r, a, inv, gt, h, safe, y, j0, -1, -1)
                        y[index[i]], y[index[j]] = i, j
    return pair/origins.size, rho/origins.size
