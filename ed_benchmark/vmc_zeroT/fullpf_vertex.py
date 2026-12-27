"""Wick background of a projected pair mode for inhomogeneous fixed-N states.

G_ki = <c^dagger_k c_i> in the original physical-site basis. Never multiply
two translation averages. Each product in the background uses two different
validation chains to avoid auto-correlated products of noisy estimators.
"""
import numpy as np


def _local_form(bonds, mode):
    """Map each translated ordered pair operator to a small skew tensor."""
    flat = bonds.reshape(len(bonds),-1)
    _, positions, labels = np.unique(flat[0],return_index=True,return_inverse=True)
    sites = flat[:,positions]
    if not np.array_equal(sites[:,labels],flat):
        raise ValueError('Inconsistent translations of pair support')
    mode = np.asarray(mode)
    if mode.shape not in ((bonds.shape[1],),bonds.shape[:2]):
        raise ValueError('Expected a uniform mode or a mode on each cell')
    local = np.zeros((*mode.shape[:-1],len(positions),len(positions)),complex)
    local[...,labels[::2],labels[1::2]] = mode
    return sites,local-local.swapaxes(-2,-1)


def _wick_curve(green, sites, local, dr):
    """Average G_ki G_lj - G_kj G_li on each displacement at fixed mode."""
    nc = len(sites)
    curve = np.zeros(nc,complex)
    # Keep peak memory bounded for large extended supports. A transpose here
    # is algebraic even for TR-broken states with complex one-body matrices.
    width = max(1,2**19//(nc*local.shape[-1]**2))
    for start in range(0,nc,width):
        src = sites[start:start+width]
        g = green[src[:,None,:,None],sites[None,:,None,:]]
        w = (g@local)@g.swapaxes(-2,-1)
        if local.ndim==2:
            values = .5*np.einsum('ab,ijab->ij',local.conj(),w)
        else:
            # g@local uses the ket cell. The bra cell carries its own form.
            values = .5*np.einsum('iab,ijab->ij',local[start:start+width].conj(),w)
        np.add.at(curve,dr[start:start+width].ravel(),values.ravel())
    return curve/nc


def vertex(greens, bonds, dr, mode, phase, observed, far):
    """Return demodulated normal, connected curves and chain jackknife errors.

    observed[c,d] is already demodulated. For each selected statistic the
    estimator is mean(observed) minus the cross-chain Wick U-statistic.
    """
    n = len(greens)
    if n<2 or observed.shape != (n,len(bonds)):
        raise ValueError('Require matching measurements from at least two validation chains')
    if not np.isfinite(greens).all():
        raise FloatingPointError('Nonfinite site-basis one-body matrix')
    sites, form = _local_form(bonds,mode)
    def wick(g):
        return (_wick_curve(g,sites,form,dr)*phase).real
    total = greens.sum(axis=0)
    diagonal = np.asarray([wick(g) for g in greens])
    diag_sum = diagonal.sum(axis=0)
    normal = (wick(total)-diag_sum)/(n*(n-1))
    connected = observed.real.mean(axis=0)-normal
    # Delete an entire chain from both pieces. This includes covariance
    # between the pair observable and the normal part on the same chain.
    leave = None
    if n>=3:
        off = np.asarray([wick(total-g) for g in greens])-diag_sum+diagonal
        leave = (observed.real.sum(axis=0)-observed.real)/(n-1)-off/((n-1)*(n-2))
    def error(mask):
        if leave is None or not np.any(mask):
            return None
        scores = leave[:,mask].mean(axis=1)
        return float(np.std(scores,ddof=0)*np.sqrt(n-1))
    all_d = np.ones(len(bonds),bool)
    out = dict(sc_wick_m2_cv=float(normal.mean()),
               sc_vertex_m2_cv=float(connected.mean()),sc_vertex_m2_cv_error=error(all_d),
               sc_wick_far_cv=float(normal[far].mean()) if far.any() else None,
               sc_vertex_far_cv=float(connected[far].mean()) if far.any() else None,
               sc_vertex_far_cv_error=error(far))
    return out,normal,connected
