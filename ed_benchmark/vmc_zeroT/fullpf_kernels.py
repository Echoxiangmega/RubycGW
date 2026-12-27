"""Optional fused spinless Pfaffian kernels for the unrestricted driver.

Only imported with Numba enabled. No fastmath or probability cutoffs. The
chain keeps particle slots in place and sorts only the snapshots. The sign of
a slot replacement already contains the Fock sign in a hopping estimator.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import numpy as np
from numba import njit
from unrestricted_compiled import _logpf_one

jit = njit(cache=True, nogil=True, fastmath=False, error_model="numpy")
logpf = jit(_logpf_one)


def parameters(p):
    """The first column in each sparse row is the occupied site itself."""
    if p.has_backflow:
        sites, weights = p.trial.btargets, p.bweights
    else:
        sites = np.arange(p.trial.g.Ns)[:, None]
        weights = np.zeros(sites.shape, complex)
    return (p.matrix, sites, weights, p.nu, p.jmat, p.jrows)


@jit
def _row_data(s, x):
    f, sites, weights, nu, _, _ = s
    filled = np.zeros(len(f), np.bool_)
    for i in x:
        filled[i] = True
    r = np.empty((len(x), sites.shape[1]), np.complex128)
    for i, u in enumerate(x):
        for k in range(sites.shape[1]):
            r[i, k] = weights[u, k] * (float64_bool(filled[sites[u, k]]) - nu)
        r[i, 0] += 1.
    return r


@jit
def float64_bool(x):
    return 1. if x else 0.


@jit
def _entry(s, x, r, i, j):
    f, sites, _, _, _, _ = s
    a, b = x[i], x[j]
    if sites.shape[1] == 1:
        return f[a, b]
    value = 0j
    for k in range(sites.shape[1]):
        if r[i, k] == 0:
            continue
        u = sites[a, k]
        z = 0j
        for l in range(sites.shape[1]):
            z += f[u, sites[b, l]] * r[j, l]
        value += r[i, k] * z
    return value


@jit
def _matrix(s, x, r):
    a = np.empty((len(x), len(x)), np.complex128)
    for i in range(len(x)):
        a[i, i] = 0.
        for j in range(i):
            a[i, j] = _entry(s, x, r, i, j)
            a[j, i] = -a[i, j]
    return a


@jit
def _jastrow(s, x):
    _, _, _, nu, j, rows = s
    v = 0.
    for i, u in enumerate(x):
        v += .5 * j[u, u] - nu * rows[u]
        for k in range(i):
            v += j[u, x[k]]
    return v  # configuration-independent constant cancels


@jit
def _jhop(s, x, src, dst):
    _, _, _, nu, j, rows = s
    v = .5 * (j[src, src] + j[dst, dst] - 2 * j[src, dst])
    v -= nu * (rows[dst] - rows[src])
    for u in x:
        v += j[dst, u] - j[src, u]
    return v


@jit
def _stable(a, inv, check):
    # Conservative l1 majorant of the complex absolute value.
    ma, mi = 0., 0.
    for i in range(len(a)):
        sa, si = 0., 0.
        for j in range(len(a)):
            z, w = a[i, j], inv[i, j]
            sa += abs(z.real) + abs(z.imag)
            si += abs(w.real) + abs(w.imag)
        if not np.isfinite(sa + si):
            return False
        ma, mi = max(ma, sa), max(mi, si)
    if ma * mi >= 1.e10:
        return False
    if check:
        residual = a @ inv
        for i in range(len(a)):
            residual[i, i] -= 1.
        return np.max(np.abs(residual)) < 1.e-8
    return True


@jit
def _inverse(a):
    try:
        inv = np.linalg.inv(a)
    except Exception:
        return np.zeros_like(a), False
    inv = .5 * (inv - inv.T)
    return inv, _stable(a, inv, True)


@jit
def _change(s, x, r, a, inv, y, ry, updating):
    """Return the signed ratio and small skew Woodbury factors.

    A' - A = E D - D.T E.T. E selects *all* rows changed by occupancy
    backflow. D has half the change on the selected-selected block. The
    complex transposes are algebraic, not conjugate transposes.
    """
    n = len(x)
    ids = np.empty(n, np.int64)
    rank = 0
    for i in range(n):
        changed = x[i] != y[i]
        for t in range(r.shape[1]):
            changed |= r[i, t] != ry[i, t]
        if changed:
            ids[rank] = i
            rank += 1
    ids = ids[:rank]
    d = np.empty((rank, n), np.complex128)
    for l, i in enumerate(ids):
        for j in range(n):
            d[l, j] = _entry(s, y, ry, i, j) - a[i, j] if i != j else 0j
    for l, i in enumerate(ids):
        for k in range(l):
            j = ids[k]
            h = .25 * (d[l, j] - d[k, i])
            d[l, j], d[k, i] = h, -h
    small = np.zeros((2*rank, 2*rank), np.complex128)
    # W.T = (A^{-1} [E, D.T]).T
    wt = np.empty((2*rank, n), np.complex128)
    if rank == 1 and not updating:
        ratio = 1. + 0j
        for j in range(n):
            ratio += d[0, j] * inv[j, ids[0]]
        return ratio, ids, d, small, wt
    for l, i in enumerate(ids):
        for j in range(n):
            wt[l, j] = -inv[i, j]
            wt[l+rank, j] = 0.
        for k in range(n):
            v = d[l, k]
            for j in range(n):
                wt[l+rank, j] -= v * inv[k, j]
    for l, i in enumerate(ids):
        for k, j in enumerate(ids):
            small[l, k] = inv[i, j]
            h = (1. if l == k else 0.) - wt[rank+l, j]
            small[rank+l, k], small[k, rank+l] = h, -h
            if k < l:
                h = 0j
                for t in range(n):
                    h += wt[rank+k, t] * d[l, t] - wt[rank+l, t] * d[k, t]
                small[rank+l, rank+k], small[rank+k, rank+l] = .5*h, -.5*h
    if rank == 1:
        ratio = small[1, 0]
    else:
        sign = -1. if rank*(rank+1)//2 % 2 else 1.
        ratio = sign * np.exp(logpf(small))
    return ratio, ids, d, small, wt


@jit
def _commit(a, inv, ids, d, small, wt, check):
    try:
        sol = np.linalg.solve(small, wt)
    except Exception:
        return False
    correction = wt.T @ sol
    for l, i in enumerate(ids):
        for j in range(len(a)):
            a[i, j] += d[l, j]
            a[j, i] -= d[l, j]
    for i in range(len(a)):
        for j in range(i):
            inv[i, j] += .5 * (correction[i, j] - correction[j, i])
            inv[j, i] = -inv[i, j]
    return _stable(a, inv, check)


@jit
def _empty_site(x, scratch, index):
    scratch[:] = False
    for u in x:
        scratch[u] = True
    for i in range(len(scratch)):
        if not scratch[i]:
            if index == 0:
                return i
            index -= 1
    raise ValueError("Invalid empty-site index")


@jit
def _chain(s, start, slots, empties, global_ids, replacements, logu,
           sweep_size, burn, thin, frames, dense):
    x = start.copy()
    filled = np.empty(len(s[0]), np.bool_)
    saved = np.empty((frames, len(x)), np.int64)
    r = _row_data(s, x)
    a = _matrix(s, x, r)
    lp = logpf(a).real + _jastrow(s, x)
    if not np.isfinite(lp):
        raise ValueError("Chain starts at a node")
    inv, safe = _inverse(a)
    accepted, globals_accepted, locals_seen, rebuilds, fallbacks = 0, 0, 0, 1, 0
    since = 0
    for step in range(len(slots)):
        gi = global_ids[step]
        if gi >= 0:
            y = replacements[gi].copy()
        else:
            locals_seen += 1
            y = x.copy()
            y[slots[step]] = _empty_site(x, filled, empties[step])
        ry = _row_data(s, y)
        full = dense or gi >= 0 or not safe
        if not full:
            ratio, ids, d, small, wt = _change(s, x, r, a, inv, y, ry, True)
            delta = np.log(abs(ratio)) + _jhop(s, x, x[slots[step]], y[slots[step]])
            full = not np.isfinite(delta) or abs(ratio) < 1.e-10
        if full:
            fallbacks += int(gi < 0)
            trial_a = _matrix(s, y, ry)
            trial_lp = logpf(trial_a).real + _jastrow(s, y)
            delta = trial_lp - lp
        if np.isnan(delta):
            raise FloatingPointError("Nonfinite Metropolis probability")
        if logu[step] < 2. * delta:
            accepted += 1
            globals_accepted += int(gi >= 0)
            x, r = y, ry
            since += 1
            lp += delta
            if full or since >= 32 or not _commit(a, inv, ids, d, small, wt, since % 8 == 0):
                a = _matrix(s, x, r)
                lp = logpf(a).real + _jastrow(s, x)
                inv, safe = _inverse(a)
                since = 0
                rebuilds += 1
        sweep = step // sweep_size
        if (step+1) % sweep_size == 0 and sweep >= burn and (sweep-burn) % thin == 0:
            saved[(sweep-burn)//thin] = np.sort(x)
    return saved, np.sort(x), accepted, globals_accepted, locals_seen, rebuilds, fallbacks


def _map(fn, args, threads):
    """Coarse independent work units. Never nest multithreaded LAPACK."""
    count = min(len(args), threads)
    if count <= 1:
        return [fn(a) for a in args]
    try:
        from threadpoolctl import threadpool_limits
        limit = threadpool_limits(limits=1, user_api='blas')
    except ImportError:
        limit = nullcontext()
    with limit, ThreadPoolExecutor(max_workers=count) as pool:
        return list(pool.map(fn, args))


def proposals(rng, chains, steps, ns, nf, global_probability=.05):
    """State-independent random choices. No thread touches the RNG."""
    shape = chains, steps
    slots = rng.integers(nf, size=shape)
    empties = rng.integers(ns-nf, size=shape)
    mask = rng.random(shape) < global_probability
    logu = np.log(rng.random(shape))
    glob = np.full(shape, -1, dtype=np.int64)
    total = int(mask.sum())
    glob[mask] = np.arange(total)
    # Uniform choices without replacement. Bound temporary memory even on
    # long independent evaluations and large tori.
    replacements = np.empty((total, nf), dtype=np.int64)
    for i in range(total):
        replacements[i] = np.sort(rng.choice(ns, nf, replace=False))
    return slots, empties, glob, replacements, logu


def draw(sampler, theta, samples, burn, thin, progress=None, dense=False):
    trial = sampler.trial
    chains = len(sampler.occ)
    frames = (samples + chains - 1) // chains
    sweeps = burn + frames*thin
    steps = sweeps*sampler.sweep_size
    s = parameters(trial.prepare(theta))
    if progress:
        progress(0, steps, f'compiled chains={chains}, samples={samples}, burn={burn}, thin={thin}')
    slots, empties, glob, repl, logu = proposals(sampler.rng, chains, steps, trial.g.Ns, trial.nf,
        getattr(trial, 'global_probability', .05))
    def run(b):
        return _chain(s, sampler.occ[b], slots[b], empties[b], glob[b], repl, logu[b],
                      sampler.sweep_size, burn, thin, frames, dense)
    results = _map(run, list(range(chains)), trial.pf_threads)
    sampler.occ = np.stack([r[1] for r in results])
    accepted, accepted_global, ratios, builds, fallbacks = np.sum(
        [r[2:] for r in results], axis=0).tolist()
    sampler.last_kernel_stats = dict(kernel='fused', ratios=ratios, full_fallbacks=fallbacks,
                                     root_rebuilds=builds, global_attempted=len(repl),
                                     global_accepted=accepted_global)
    if progress:
        progress(steps, steps, str(sampler.last_kernel_stats))
    return np.stack([r[0] for r in results], axis=1).reshape(-1, trial.nf)[:samples], accepted/(chains*steps)


@jit
def _products(s, x, r, inv, need_pairs):
    """Root contractions for all one- and two-body estimators.

    P = F R.T, G = P A^-1, H = F + G P.T. For a change R' = R+E V.T
    it suffices to gather E.T inv E, V.T G E and V.T H V on sparse support.
    """
    f, sites, _, _, _, _ = s
    pt = np.zeros((len(x), len(f)), np.complex128)
    for k, i in enumerate(x):
        for m in range(sites.shape[1]):
            coeff = -r[k, m]
            if coeff != 0.:
                for j in range(len(f)):
                    pt[k, j] += coeff*f[sites[i, m], j]
    gt = -inv@pt
    if sites.shape[1] == 1 and not need_pairs:
        return gt, np.empty((0, 0), np.complex128)
    h = f + gt.T@pt
    return gt, h


@jit
def _minor(s, x, r, inv, gt, h, y, ry):
    sites = s[1]
    w = sites.shape[1]
    # At most two replaced particles, each touching two neighborhoods.
    limit = min(len(x), 2+4*(w-1))
    ids = np.empty(limit, np.int64)
    size = np.empty(limit, np.int64)
    support = np.empty((limit, 2*w), np.int64)
    coeff = np.empty((limit, 2*w), np.complex128)
    rank = 0
    for i in range(len(x)):
        changed = (x[i] != y[i])
        if not changed:
            for t in range(w):
                if r[i,t] != ry[i,t]:
                    changed = True
                    break
        if not changed:
            continue
        if rank >= limit:
            # Preserve correctness for future nonuniform backflow maps.
            return complex(np.nan, 0.)
        ids[rank] = i
        p = 0
        if x[i] == y[i]:
            for t in range(w):
                delta = ry[i,t]-r[i,t]
                if delta != 0.:
                    support[rank,p], coeff[rank,p] = sites[x[i],t], delta
                    p += 1
        else:
            for t in range(w):
                if r[i,t] != 0.:
                    support[rank,p], coeff[rank,p] = sites[x[i],t], -r[i,t]
                    p += 1
                if ry[i,t] != 0.:
                    support[rank,p], coeff[rank,p] = sites[y[i],t], ry[i,t]
                    p += 1
        size[rank] = p
        rank += 1
    if rank == 1:
        ratio = 1.+0j
        for k in range(size[0]):
            ratio += coeff[0,k]*gt[ids[0],support[0,k]]
        return ratio
    small = np.zeros((2*rank,2*rank), np.complex128)
    for i in range(rank):
        for j in range(rank):
            small[i,j] = inv[ids[i],ids[j]]
            v = 1.+0j if i == j else 0j
            for a in range(size[i]):
                v += coeff[i,a]*gt[ids[j],support[i,a]]
            small[rank+i,j], small[j,rank+i] = v, -v
            if j < i:
                z = 0j
                for a in range(size[i]):
                    u = support[i,a]
                    for b in range(size[j]):
                        vsite = support[j,b]
                        z += coeff[i,a]*(h[u,vsite]-h[vsite,u])*coeff[j,b]
                small[rank+i,rank+j], small[rank+j,rank+i] = .5*z, -.5*z
    sign = -1. if rank*(rank+1)//2 % 2 else 1.
    return sign*np.exp(logpf(small))


@jit
def _energy(s, roots, edge_i, edge_j, edge_t, v, observe):
    out = np.zeros(len(roots), np.complex128)
    hops = np.zeros((len(roots) if observe else 0, len(edge_i), 2), np.complex128)
    for b, x in enumerate(roots):
        filled = np.full(len(s[0]), -1, np.int64)
        for i, u in enumerate(x):
            filled[u] = i
            for j in range(i):
                if x[j] // 3 == u // 3:
                    out[b] += v
        r = _row_data(s, x)
        a = _matrix(s, x, r)
        inv, safe = _inverse(a)
        gt, h = _products(s, x, r, inv, False)
        for k, (i, j) in enumerate(zip(edge_i, edge_j)):
            if (filled[i] < 0) == (filled[j] < 0):
                continue
            src, dst = (i, j) if filled[i] >= 0 else (j, i)
            y = x.copy()
            y[filled[src]] = dst
            ry = _row_data(s, y)
            if safe:
                ratio = _minor(s, x, r, inv, gt, h, y, ry)
            if not safe or not np.isfinite(ratio) or abs(ratio) < 1.e-10:
                ratio = np.exp(logpf(_matrix(s, y, ry)) - logpf(a))
            ratio *= np.exp(_jhop(s, x, src, dst))
            out[b] += edge_t[k]*ratio
            if observe:
                hops[b, k, int(i != src)] = ratio
    return out, hops


def local_energies(trial, theta, occ, v, chunk, observer, progress):
    s = parameters(trial.prepare(theta))
    out = np.empty(len(occ), complex)
    def run(x):
        return _energy(s, x, trial.edge_i, trial.edge_j, trial.edge_t, float(v), observer is not None)
    for start in range(0, len(occ), 8*chunk*trial.pf_threads):
        x = occ[start:start+8*chunk*trial.pf_threads]
        batches = [x[i:i+chunk] for i in range(0, len(x), chunk)]
        for a, (e, hops) in enumerate(_map(run, batches, trial.pf_threads)):
            offset = start + a*chunk
            out[offset:offset+len(e)] = e
            if observer:
                n = np.zeros((len(e), trial.g.Ns))
                n[np.arange(len(e))[:, None], batches[a]] = 1.
                observer(offset, n, hops)
        if progress:
            progress(start + len(x), len(occ), 'compiled hopping ratios')
    if not np.all(np.isfinite(out)):
        raise FloatingPointError('Nonfinite local energy')
    return out
