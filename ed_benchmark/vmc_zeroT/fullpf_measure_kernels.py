"""Sample momentum occupation and pair matrices from the same root cache."""
import numpy as np
from fullpf_kernels import jit, logpf, _matrix, _inverse, _row_data, _products
from fullpf_transitions import (incoming, workspace, transition_minor,
                                jastrow_field, jastrow_change)


@jit
def _ratio(s, reverse, work, index, x, r, a, inv, gt, h, field, safe, i,k,j,l):
    if safe:
        ratio = transition_minor(s,reverse,work,index,r,inv,gt,h,i,k,j,l)
    if not safe or not np.isfinite(ratio) or abs(ratio) < 1.e-10:
        y = x.copy()
        y[index[i]] = k
        if j >= 0:
            y[index[j]] = l
        ratio = np.exp(logpf(_matrix(s,y,_row_data(s,y)))-logpf(a))
    return np.conj(ratio)*np.exp(jastrow_change(s[4],field,i,k,j,l))


@jit
def accumulate(s, samples, origins, bonds, differences, spatial=None, resolved=None):
    """Ket P=c_i c_j, bra P^dag=c_l^dag c_k^dag.

    Replace particle slots i->k, j->l, keeping their original positions in
    the exterior product. This includes both signs, even on shared sites.
    """
    nc, nb = bonds.shape[:2]
    rho = np.zeros((nc, 6, 6), np.complex128)
    pair = np.zeros((nc, nb, nb), np.complex128)
    index = np.empty(len(s[0]), np.int64)
    reverse = incoming(s)
    work = workspace(s,reverse)
    pt = np.empty((samples.shape[1],len(s[0])),np.complex128)
    for b, x in enumerate(samples):
        index[:] = -1
        for slot, i in enumerate(x):
            index[i] = slot
        r = _row_data(s, x)
        a = _matrix(s, x, r, pt)
        inv, safe = _inverse(a)
        gt, h = _products(s, x, r, inv, True, None, pt)
        field = jastrow_field(s,x)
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
                            value = _ratio(s,reverse,work,index,x,r,a,inv,gt,h,field,safe,i,k,-1,-1)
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
                            value = 1.+0j
                        else:
                            value = _ratio(s,reverse,work,index,x,r,a,inv,gt,h,
                                           field,safe,i,k,j,l)
                        pair[dr,row,col] += value
                        if resolved is not None:
                            resolved[c,row,t,col] += value
    return pair/origins.size, rho/origins.size
