"""Optional fused spinless Pfaffian kernels for the unrestricted driver.

Only imported with Numba enabled. No fastmath or probability cutoffs. The
chain keeps particle slots in place and sorts only the snapshots. The sign of
a slot replacement already contains the Fock sign in a hopping estimator.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import numpy as np
from numba import njit, types
from numba.extending import intrinsic, overload
from llvmlite import ir
from unrestricted_compiled import _logpf_one
from fullpf_joint import write_root, add_projected_row
from fullpf_transitions import (incoming, workspace, transition_minor,
                                jastrow_field, jastrow_change, small_pf_value)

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
def _orbital_table(s, compact=False):
    """Cache -R F for all 16 neighborhoods or just codes 0,1,2,4,8."""
    f,sites,weights,nu = s[0],s[1],s[2],s[3]
    ns = len(f)
    lanes = 5 if compact else 16
    table = np.empty((ns,lanes,ns),np.complex128)
    for u in range(ns):
        for lane in range(lanes):
            code = 1 << (lane-1) if compact and lane else lane
            # Lane zero is the occupied site. Use the very same products
            # and left-to-right sum as _matrix, including complex phases.
            row = table[u,lane]
            for t in range(5):
                v = sites[u,t]
                z = weights[u,t]*(((2*code+1)>>t & 1)-nu)
                if t == 0:
                    z += 1.
                    for j in range(ns):
                        row[j] = z*f[v,j]
                else:
                    for j in range(ns):
                        row[j] += z*f[v,j]
            for j in range(ns):
                row[j] = -row[j]
    return table


def image_table(s, visits, available=None):
    """One read-only table per fixed parameter call, shared by its workers.

    An empty array keeps the same compiled signature for the direct path.
    Never attach this cache to a trial, chain, file or mutable parameters.
    """
    ns = len(s[0])
    budget = 24*2**20
    if available is not None:
        budget = min(budget,available)
    if (s[1].shape[1] != 5 or visits < 512
            or not np.array_equal(s[1][:,0],np.arange(ns))):
        return np.empty((0,0,0),complex)
    lane_bytes = 16*ns*ns
    if 16*lane_bytes <= budget:
        return _orbital_table(s)
    # A two-species lattice with 216 sites has 432 orbitals. Five
    # neighborhoods fit in 14.24 MiB, versus 45.56 MiB for all sixteen.
    # Amortize the additional lookup only over a substantial orbit pool.
    if visits >= 1024 and 5*lane_bytes <= budget:
        return _orbital_table(s,True)
    return np.empty((0,0,0),complex)


@jit
def _matrix(s, x, r, pt=None, table=None):
    """Form R F R.T and optionally retain P.T = -R F for Green functions.

    The scalar product is bilinear, including for complex backflow. A single
    scratch row suffices when the only consumer is the signed log Pfaffian.
    """
    f,sites = s[0],s[1]
    n = len(x)
    a = np.empty((n,n),np.complex128)
    if r.shape[1] == 1:
        for i in range(n):
            for j in range(n):
                a[i,j] = f[x[i],x[j]]
            if pt is not None:
                for j in range(len(f)):
                    pt[i,j] = -f[x[i],j]
        return a
    cached = table is not None and len(table) != 0
    compact = table is not None and table.shape[1] == 5
    if cached:
        occupied = np.zeros(len(f),np.int64)
        for u in x:
            occupied[u] = 1
    buf = np.empty(len(f) if pt is None and (not cached or compact) else 0,np.complex128)
    for i,u in enumerate(x):
        a[i,i] = 0.
        tmp = buf if pt is None else pt[i]
        if r.shape[1] == 5:
            # Ruby bond backflow: fuse the five contiguous reads in a
            # single pass. Keep the original summation order and precision.
            code = -1
            if table is not None and cached:
                code = 0
                for t in range(4):
                    code |= occupied[sites[u,t+1]]<<t
                # Cache at most one occupied neighbor in the small table.
                # Every other pattern uses the original five-term product.
                if compact and code > 2:
                    code = 3 if code == 4 else (4 if code == 8 else -1)
            if table is not None and code >= 0:
                tmp = table[u,code]
                if pt is not None:
                    pt[i,:] = tmp
            else:
                s0,s1,s2,s3,s4 = sites[u,0],sites[u,1],sites[u,2],sites[u,3],sites[u,4]
                z0,z1,z2,z3,z4 = r[i,0],r[i,1],r[i,2],r[i,3],r[i,4]
                for j in range(len(f)):
                    tmp[j] = -(z0*f[s0,j]+z1*f[s1,j]+z2*f[s2,j]+z3*f[s3,j]+z4*f[s4,j])
            for j in range(i):
                h = 0j
                for t in range(5):
                    h += tmp[sites[x[j],t]]*r[j,t]
                a[i,j],a[j,i] = -h,h
        else:
            tmp[:] = 0.
            for t in range(r.shape[1]):
                site = sites[u,t]
                z = -r[i,t]
                if z != 0.:
                    for j in range(len(f)):
                        tmp[j] += z*f[site,j]
            for j in range(i):
                h = 0j
                for t in range(r.shape[1]):
                    h += tmp[sites[x[j],t]]*r[j,t]
                a[i,j],a[j,i] = -h,h
    return a


@jit
def _root_logpf(matrix):
    return _logpf_upper(matrix.copy())


@jit
def _global_logabs(a):
    """Log modulus for one whole-configuration Metropolis proposal.

    On the skew sweep path use the same signed pivots as the rebuild.
    Keep the determinant and dense reference for an unresolved pivot
    or a size outside that path. An accepted root is always rebuilt.
    """
    if 40 <= len(a) <= 192:
        z = _root_logpf(a)
        if np.isfinite(z):
            return z.real
    _,ld = np.linalg.slogdet(a)
    return .5*ld if np.isfinite(ld) else logpf(a).real


@jit
def _pivot_floor(best):
    # Only discard entries strictly below the pivot. Near ties and
    # extreme scales retain the original overflow-safe complex modulus.
    if not 1.e-150 < best < 1.e150:
        return 0.
    return (best*best)*(1.-32.*np.finfo(np.float64).eps)


@jit
def _pair_pivot(a, k):
    pivot = k+1
    best = abs(a[k,pivot])
    floor = _pivot_floor(best)
    for j in range(k+2,len(a)):
        z = a[k,j]
        if z.real*z.real + z.imag*z.imag < floor:
            continue
        candidate = abs(z)
        if candidate > best:
            best, pivot = candidate,j
            floor = _pivot_floor(best)
    return pivot,best


@jit
def _pivot_swap(a, k, pivot):
    """Swap k+1 with pivot in the active upper triangle, skew signs included."""
    a[k,k+1],a[k,pivot] = a[k,pivot],a[k,k+1]
    for j in range(k+2,pivot):
        a[k+1,j],a[j,pivot] = -a[j,pivot],-a[k+1,j]
    a[k+1,pivot] = -a[k+1,pivot]
    for j in range(pivot+1,len(a)):
        a[k+1,j],a[pivot,j] = a[pivot,j],a[k+1,j]


def _pair_update(row, left, right, begin, end, u, v):
    """Update independent columns [begin,end), including strided views."""
    for j in range(begin, end):
        row[j] += u*left[j] - v*right[j]


@intrinsic
def _pair_two(typingctx, row, left, right, index, u, v):
    """Two interleaved complex128 columns. Only reached from _pair_impl."""
    signature = types.void(row, left, right, index, u, v)

    def codegen(context, builder, sig, args):
        # LLVM can split this into narrower instructions. No target-specific
        # ISA, fast-math flags, horizontal sums, or reads past either end.
        vec = ir.VectorType(ir.DoubleType(), 4)
        mask = ir.VectorType(ir.IntType(32), 4)
        zero = ir.Constant(ir.IntType(32), 0)

        def ptr(i):
            a = context.make_array(sig.args[i])(context, builder, value=args[i])
            return builder.bitcast(builder.gep(a.data, [args[3]]), vec.as_pointer())

        def broadcast(value):
            one = builder.insert_element(ir.Constant(vec, ir.Undefined), value, zero)
            return builder.shuffle_vector(one, one, ir.Constant(mask, [0]*4))

        def product(i, factor):
            x = builder.load(ptr(i), align=1)
            re = builder.fmul(x, broadcast(builder.extract_value(factor, 0)))
            im = builder.fmul(x, broadcast(builder.extract_value(factor, 1)))
            cross = builder.shuffle_vector(im, im, ir.Constant(mask, [1, 0, 3, 2]))
            even = ir.Constant(ir.VectorType(ir.IntType(1), 4), [1, 0, 1, 0])
            return builder.select(even, builder.fsub(re, cross), builder.fadd(re, cross))

        dst = ptr(0)
        change = builder.fsub(product(1, args[4]), product(2, args[5]))
        builder.store(builder.fadd(builder.load(dst, align=1), change), dst, align=1)
        return context.get_dummy_value()

    return signature, codegen


@overload(_pair_update, inline='always')
def _pair_impl(row, left, right, begin, end, u, v):
    # The input rows and the destination never overlap in a skew update.
    # Require unit-stride complex128 arrays at compile time. In particular
    # a column-major matrix row and non-unit slices must take the scalar path.
    if (u != types.complex128 or v != types.complex128
            or any(not isinstance(a, types.Array) or a.ndim != 1
                   or a.layout != 'C' or a.dtype != types.complex128
                   for a in (row, left, right))):
        return _pair_update

    def impl(row, left, right, begin, end, u, v):
        start = begin + (end-begin) % 2
        if start > begin:
            row[begin] += u*left[begin] - v*right[begin]
        for j in range(start, end, 2):
            _pair_two(row, left, right, j, u, v)
    return impl


@jit
def _logpf_upper(a):
    """Destructive pivoted log Pfaffian. Access only the upper triangle."""
    n = len(a)
    if n % 2 or a.shape[1] != n:
        raise ValueError('Log Pfaffian needs an even square matrix')
    value = 0j
    for k in range(0,n,2):
        pivot,best = _pair_pivot(a,k)
        if best <= np.finfo(np.float64).tiny:
            return complex(-np.inf,0.)
        if not np.isfinite(best):
            return complex(np.nan,np.nan)
        if pivot != k+1:
            _pivot_swap(a,k,pivot)
            value += 1j*np.pi
        p = a[k,k+1]
        value += np.log(p)
        for i in range(k+2,n):
            u,v = a[k+1,i]/p,a[k,i]/p
            _pair_update(a[i], a[k], a[k+1], i+1, n, u, v)
    return value


@jit
def _sweep_inverse(a):
    """Principal pivot transforms on skew 2x2 blocks, in particle order.

    For a pivot D = [[0,w],[-w,0]] and coupling block B, transform [[D,B],[-B.T,C]] to
        [[D^-1, -D^-1 B], [-B.T D^-1, C + B.T D^-1 B]].
    Sweeping every index exchanges input and output in y = A x. The
    trailing blocks give the signed Pfaffian in the same pass. Consumers
    must check the inverse residual before use, including a failed pivot.
    """
    n = len(a)
    if n % 2 or a.shape[1] != n:
        raise ValueError('Skew sweep needs an even square matrix')
    f = a.copy()
    order = np.arange(n)
    left = np.empty(n,np.complex128)
    right = np.empty(n,np.complex128)
    log = 0j
    for k in range(0,n,2):
        q = k+1
        pivot,best = _pair_pivot(f,k)
        if not np.isfinite(best) or best <= np.finfo(np.float64).tiny:
            return np.zeros_like(a),complex(-np.inf,0.)
        if pivot != q:
            order[q],order[pivot] = order[pivot],order[q]
            for j in range(k):
                f[j,q],f[j,pivot] = f[j,pivot],f[j,q]
            _pivot_swap(f,k,pivot)
            log += 1j*np.pi
        w = f[k,q]
        log += np.log(w)
        for j in range(k):
            left[j],right[j] = -f[j,k],-f[j,q]
        left[k],right[k],left[q],right[q] = 0.,0.,0.,0.
        for j in range(q+1,n):
            left[j],right[j] = f[k,j],f[q,j]
        # Previous pivot columns must be transformed too. Write each
        # cross block once, with the sign of its stored upper triangle.
        for i in range(k):
            u,v = right[i]/w,left[i]/w
            _pair_update(f[i], left, right, i+1, n, u, v)
            f[i,k],f[i,q] = -u,v
        for i in range(q+1,n):
            u,v = right[i]/w,left[i]/w
            _pair_update(f[i], left, right, i+1, n, u, v)
            f[k,i],f[q,i] = u,-v
        f[k,q] = -1./w
    inv = np.empty_like(a)
    for i in range(n):
        uidx = order[i]
        inv[uidx,uidx] = 0.
        for j in range(i+1,n):
            inv[uidx,order[j]],inv[order[j],uidx] = f[i,j],-f[i,j]
    return inv,log


@jit
def _root_logs(s, occ, constant, table=None):
    logs = np.empty(len(occ),np.complex128)
    for i,x in enumerate(occ):
        r = _row_data(s,x)
        logs[i] = _logpf_upper(_matrix(s,x,r,None,table)) + (_jastrow(s,x) + constant)
    return logs


def root_logs(prepared,occ,chunk):
    """Full complex logs, including configuration-independent Jastrow term."""
    s = parameters(prepared)
    batches = [occ[i:i+chunk] for i in range(0,len(occ),chunk)]
    def run(batch):
        return _root_logs(s,batch,prepared.jconstant)
    return np.concatenate(_map(run,batches,prepared.trial.pf_threads))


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
def _inverse_bound(a, inv):
    # Conservative l1 majorant of the complex absolute value.
    ma, mi = 0., 0.
    for i in range(len(a)):
        sa, si = 0., 0.
        for j in range(len(a)):
            z, w = a[i, j], inv[i, j]
            sa += abs(z.real) + abs(z.imag)
            si += abs(w.real) + abs(w.imag)
        if not np.isfinite(sa + si):
            return np.inf
        ma, mi = max(ma, sa), max(mi, si)
    return mi if ma*mi < 1.e10 else np.inf


@jit
def _stable(a, inv, check):
    if not np.isfinite(_inverse_bound(a,inv)):
        return False
    if check:
        residual = a @ inv
        for i in range(len(a)):
            residual[i, i] -= 1.
        for i in range(len(a)):
            for j in range(len(a)):
                z = residual[i,j]
                # Reject NaNs as well as excessive residuals.
                if not z.real*z.real+z.imag*z.imag < 1.e-16:
                    return False
    return True


@jit
def _inverse(a):
    try:
        inv = np.linalg.inv(a)
    except Exception:
        return np.zeros_like(a),False
    inv = .5*(inv-inv.T)
    return inv,_stable(a,inv,True)


@jit
def _signed_rebuild(a):
    """Keep the LAPACK path for small, large or poorly resolved roots."""
    if 40 <= len(a) <= 192:
        inv,log = _sweep_inverse(a)
        if np.isfinite(log.real) and _stable(a,inv,True):
            return log,inv,True
    inv,safe = _inverse(a)
    return _root_logpf(a),inv,safe


@jit
def _rebuild(a):
    log,inv,safe = _signed_rebuild(a)
    return log.real,inv,safe


@jit
def _move_workspace(n,ns):
    return (np.empty((3,n),np.int64),np.empty((3,n),np.complex128),
            np.empty(3,np.int64),np.empty(n,np.complex128),np.empty(n,np.complex128),
            np.empty((3,n),np.complex128),np.empty((6,n),np.complex128),
            np.empty(36,np.complex128),np.empty(ns,np.complex128))


@jit
def _move_components(s,x,r,a,inv,y,ry,slot,work=None,changes=None):
    """Exact rank <= 3 backflow update for one particle hop.

    Excluding the moving slot, R changes only in columns src and dst.
    Write that change as U V.T, V = (e_src, e_dst), and form
        D = V.T F R.T + 1/2 V.T F V U.T.
    Then delta A = U D - D.T U.T. The moving slot contributes a
    separate row and column, with the other two D rows zero at slot.
    U.T is stored as sparse lists of particle slots and coefficients.
    """
    f, sites, _, _, _, _ = s
    src, dst = x[slot], y[slot]
    n = len(x)
    if work is None:
        work = _move_workspace(n,len(f))
    ids, vals, counts, left, right, rows, products, buf, tmp = work
    counts[:] = 0
    ids[0,0], vals[0,0], counts[0] = slot, 1., 1
    # A chain already found the changes while preparing the candidate.
    # Standalone callers may instead supply an arbitrary candidate row.
    if changes is not None:
        left,right = changes
    else:
        left[:] = 0.
        right[:] = 0.
        for i in range(n):
            if i != slot:
                for t in range(r.shape[1]):
                    v = ry[i,t]-r[i,t]
                    if v != 0.:
                        if sites[x[i],t] == src:
                            left[i] += v
                        elif sites[x[i],t] == dst:
                            right[i] += v
                        else:
                            raise ValueError('One-body move altered a third backflow column')
    rank = 1
    for p in range(2):
        vector = left if p == 0 else right
        for i in range(n):
            if vector[i] != 0.:
                ids[rank,counts[rank]] = i
                vals[rank,counts[rank]] = vector[i]
                counts[rank] += 1
        if counts[rank]:
            rank += 1
    d = rows[:rank]
    if r.shape[1] == 1:
        for j in range(n):
            d[0,j] = f[dst,y[j]]-a[slot,j] if j != slot else 0j
    else:
        # Reuse one sparse orbital contraction for all occupied partners.
        tmp[:] = 0.
        for t in range(ry.shape[1]):
            site, z = sites[dst,t],ry[slot,t]
            if z!=0.:
                for j in range(len(f)):
                    tmp[j] += z*f[site,j]
        for j in range(n):
            value = _sparse_row_dot(tmp,sites,y[j],ry,j)
            d[0,j] = value-a[slot,j] if j!=slot else 0j
    if rank > 1:
        primary = src if left[ids[1,0]] != 0. else dst
        for l in range(1,rank):
            site = primary if l == 1 else dst
            for j in range(n):
                h = 0j
                if j != slot:
                    h = _sparse_row_dot(f[site],sites,x[j],r,j)
                    if site == src:
                        h += .5*f[src,dst]*right[j]
                    else:
                        h -= .5*f[src,dst]*left[j]
                d[l,j] = h
    # wt = (inv @ [U,D.T]).T. In rank 1 only its first row is
    # needed to evaluate a proposal. Defer the rest until acceptance.
    wt = products[:2*rank]
    small = buf[:4*rank*rank].reshape(2*rank,2*rank)
    small[:] = 0.
    return ids,vals,counts,d,small,wt


@njit(inline='always')
def _sparse_row_dot(row,sites,u,r,j):
    """Bilinear orbital contraction. Keep the original term order."""
    value = 0j
    if r.shape[1] == 5:
        for t in range(5):
            value += row[sites[u,t]]*r[j,t]
    else:
        for t in range(r.shape[1]):
            value += row[sites[u,t]]*r[j,t]
    return value


@jit
def _move_full_contractions(inv,ids,vals,counts,d,small,wt):
    rank,n=d.shape
    if rank == 1:
        slot=ids[0,0]
        ratio = 1.+0j
        for j in range(n):
            ratio -= d[0,j]*inv[slot,j]
            wt[0,j] = -inv[slot,j]
        small[1,0], small[0,1] = ratio,-ratio
        return ratio
    wt[:rank] = 0.
    for l in range(rank):
        for p in range(counts[l]):
            i, v = ids[l,p], vals[l,p]
            for j in range(n):
                wt[l,j] -= v*inv[i,j]
    np.dot(d,inv,wt[rank:])
    for l in range(rank):
        for j in range(n):
            wt[rank+l,j] = -wt[rank+l,j]
    for l in range(rank):
        for k in range(rank):
            h = 1.+0j if l == k else 0j
            for p in range(counts[k]):
                i, v = ids[k,p], vals[k,p]
                h -= v*wt[rank+l,i]
            small[rank+l,k], small[k,rank+l] = h,-h
            if k < l:
                z = 0j
                for p in range(counts[l]):
                    z += vals[l,p]*wt[k,ids[l,p]]
                small[l,k], small[k,l] = z,-z
                z = 0j
                for j in range(n):
                    z += wt[rank+k,j]*d[l,j] - wt[rank+l,j]*d[k,j]
                small[rank+l,rank+k], small[rank+k,rank+l] = .5*z,-.5*z
    sign = -1. if rank*(rank+1)//2 % 2 else 1.
    value,safe = small_pf_value(small,2*rank)
    ratio = sign*(value if safe else np.exp(logpf(small)))
    return ratio


@jit
def _move_lazy_contractions(inv,ids,vals,counts,d,small,wt):
    rank,n=d.shape
    # U columns each have only a few particle slots; only the first r-1
    # rows of D inv are needed for off-diagonal D inv D.T. Build the
    # complete inverse products only when an accepted update needs them.
    # At most two rows. A separate GEMV for each row avoids packing
    # the whole inverse for a very narrow GEMM. This is bilinear.
    for l in range(rank-1):
        np.dot(d[l],inv,wt[rank+l])
        for j in range(n):
            wt[rank+l,j]=-wt[rank+l,j]
    for l in range(rank):
        for k in range(rank):
            h=1.+0j if l==k else 0j
            if l<rank-1:
                for p in range(counts[k]):
                    i,v=ids[k,p],vals[k,p]
                    h-=v*wt[rank+l,i]
            else:
                # U.T inv D = - D.T inv U, with no conjugation.
                for p in range(counts[k]):
                    i,v=ids[k,p],vals[k,p]
                    z=0j
                    for j in range(n):
                        z+=inv[i,j]*d[l,j]
                    h-=v*z
            small[rank+l,k],small[k,rank+l]=h,-h
            if k<l:
                z=0j
                for p in range(counts[l]):
                    i,v=ids[l,p],vals[l,p]
                    w=0j
                    for q in range(counts[k]):
                        w+=inv[i,ids[k,q]]*vals[k,q]
                    z+=v*w
                small[l,k],small[k,l]=z,-z
                z=0j
                if l<rank-1:
                    for j in range(n):
                        z+=wt[rank+k,j]*d[l,j]-wt[rank+l,j]*d[k,j]
                    z*=.5
                else:
                    # The other orientation is its negative exactly.
                    for j in range(n):
                        z+=wt[rank+k,j]*d[l,j]
                small[rank+l,rank+k],small[rank+k,rank+l]=z,-z
    value,safe=small_pf_value(small,2*rank)
    sign=-1. if rank*(rank+1)//2%2 else 1.
    return sign*value,safe


@jit
def _move(s,x,r,a,inv,y,ry,slot,work=None,lazy=False,changes=None):
    """Exact low-rank proposal; optionally defer unused inverse products.

    Lazy and full paths use the same D construction, and retain the same
    magnitude/cancellation guard before using a small Pfaffian polynomial.
    An unsafe lazy result is recomputed with the complete contractions.
    """
    ids,vals,counts,d,small,wt=_move_components(s,x,r,a,inv,y,ry,slot,work,changes)
    if lazy and len(d)>1:
        ratio,safe=_move_lazy_contractions(inv,ids,vals,counts,d,small,wt)
        if safe:
            return ratio,ids,vals,counts,d,small,wt
    ratio=_move_full_contractions(inv,ids,vals,counts,d,small,wt)
    return ratio,ids,vals,counts,d,small,wt


@jit
def _skew_update(inv, small, wt):
    """Accumulate W.T @ S^-1 @ W, destroying the proposal scratch S,W.

    Eliminate a pivot pair via congruence. If S=[[A,B],[-B.T,D]],
    A[0,1]=p, the trailing blocks become D+B.T @ A^-1 @ B and
    W_tail+B.T @ A^-1 @ W_head. The solve needs at most three
    two-row corrections. No conjugation in any of these products.
    """
    m,n = wt.shape
    for k in range(0,m,2):
        a,b,best = k,k+1,0.
        for i in range(k,m-1):
            for j in range(i+1,m):
                z = abs(small[i,j])
                if z>best:
                    a,b,best = i,j,z
        if not np.isfinite(best) or best<=np.finfo(np.float64).tiny:
            return False
        for d in range(2):
            p,q = k+d, a if d==0 else b
            if p!=q:
                for j in range(k,m):
                    small[p,j],small[q,j] = small[q,j],small[p,j]
                for i in range(k,m):
                    small[i,p],small[i,q] = small[i,q],small[i,p]
                for j in range(n):
                    wt[p,j],wt[q,j] = wt[q,j],wt[p,j]
        pivot = small[k,k+1]
        for i in range(k+2,m):
            u,v = small[k+1,i]/pivot, small[k,i]/pivot
            for j in range(i+1,m):
                z = small[i,j]+(u*small[k,j]-v*small[k+1,j])
                small[i,j],small[j,i] = z,-z
            _pair_update(wt[i], wt[k], wt[k+1], 0, n, u, v)
        for i in range(n):
            wt[k+1,i] /= pivot
    for i in range(n):
        for k in range(0,m,2):
            u,v = wt[k+1,i],wt[k,i]
            # Both row tails are contiguous; do the rank-two update
            # before the strided copy of the conjugate-free skew triangle.
            _pair_update(inv[i], wt[k], wt[k+1], 0, i, u, v)
        for j in range(i):
            inv[j,i] = -inv[i,j]
    return True



@jit
def _commit_move(a, inv, ids, vals, counts, d, small, wt, check, lazy=False):
    rank, n = d.shape
    if rank == 1:
        wt[1] = -(d[0] @ inv)
        s = 1./small[1,0]
        for i in range(n):
            u, v = wt[0,i]*s, wt[1,i]*s
            _pair_update(inv[i], wt[1], wt[0], 0, i, u, v)
            for j in range(i):
                inv[j,i] = -inv[i,j]
    else:
        if lazy:
            wt[:rank]=0.
            for l in range(rank):
                for p in range(counts[l]):
                    i,v=ids[l,p],vals[l,p]
                    for j in range(n):
                        wt[l,j]-=v*inv[i,j]
            wt[-1]=-(d[-1]@inv)
        if not _skew_update(inv,small,wt):
            return False
    for l in range(rank):
        for p in range(counts[l]):
            i, v = ids[l,p], vals[l,p]
            for j in range(n):
                a[i,j] += v*d[l,j]
                a[j,i] -= v*d[l,j]
            a[i,i] = 0.
    return _stable(a,inv,check)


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
def _balanced_site(x, src, filled, u):
    """Uniform hop at fixed intra-triangle density interaction.

    The source slot is uniform over particles. A hop inside its triangle
    qualifies, as does a hop from occupancy m to an (m-1)-triangle.
    Its reverse has the same number of destinations because the two
    occupancies are interchanged. Return src if no destination exists.
    """
    filled[:] = False
    for i in x:
        filled[i] = True
    home = 3*(src//3)
    m = int(filled[home])+int(filled[home+1])+int(filled[home+2])
    candidates = np.empty(len(filled),np.int64)
    count = 0
    for i in range(0,len(filled),3):
        if i != home:
            v = int(filled[i])+int(filled[i+1])+int(filled[i+2])
            if v != m-1:
                continue
        for j in range(i,i+3):
            if not filled[j]:
                candidates[count] = j
                count += 1
    if count == 0:
        return src
    return candidates[min(count-1,int(u*count))]


def balance_choices(rng, shape, probability, global_probability):
    """Conditional on no global replacement. A negative entry means uniform."""
    if not (0. <= probability < 1.-global_probability):
        raise ValueError('Keep a positive weight for uniform particle hops')
    if probability == 0.:
        return np.empty((shape[0],0))
    cutoff = probability/(1.-global_probability)
    z = rng.random(shape)
    z[z >= cutoff] = -1.
    z /= cutoff
    return z


@jit
def _chain(s, start, slots, empties, global_ids, replacements, logu,
           sweep_size, burn, thin, frames, dense, balance=None, global_filter=False,
           local_filter=False,lazy=False):
    result,_ = _chain_segment(s,start,slots,empties,global_ids,replacements,logu,
                            sweep_size,burn,thin,frames,dense,balance,global_filter,local_filter,None,lazy)
    return result


@jit
def _empty_on_filled(filled,index):
    """Same ranked empty-site proposal without rebuilding occupancy."""
    for i in range(len(filled)):
        if not filled[i]:
            if index==0:return i
            index-=1
    raise ValueError('Invalid empty site')

@jit
def _balanced_on_filled(src,filled,u):
    home=3*(src//3)
    m=int(filled[home])+int(filled[home+1])+int(filled[home+2])
    candidates=np.empty(len(filled),np.int64);count=0
    for i in range(0,len(filled),3):
        if i!=home:
            v=int(filled[i])+int(filled[i+1])+int(filled[i+2])
            if v!=m-1:continue
        for j in range(i,i+3):
            if not filled[j]:candidates[count]=j;count+=1
    if count==0:return src
    return candidates[min(count-1,int(u*count))]

@jit
def _local_rows(s,x,r,y,ry,filled,slot,changes=None):
    """Recompute the moved row and all entries affected by src/dst density.

    Reuse the candidate buffer and preserve the original arithmetic exactly.
    The supplied occupancy is that of y, including unsorted particle slots.
    """
    _,sites,weights,nu,_,_=s
    src,dst=x[slot],y[slot]
    ry[:]=r
    for i,u in enumerate(y):
        left = right = 0j
        for k in range(sites.shape[1]):
            site=sites[u,k]
            if i==slot or site==src or site==dst:
                ry[i,k]=weights[u,k]*(float64_bool(filled[site])-nu)
                if k==0:ry[i,k]+=1.
                if changes is not None and i!=slot:
                    if site==src:
                        left += ry[i,k]-r[i,k]
                    else:
                        right += ry[i,k]-r[i,k]
        if changes is not None:
            changes[0][i],changes[1][i] = left,right

@jit
def _chain_segment(s,start,slots,empties,global_ids,replacements,logu,
                   sweep_size,burn,thin,frames,dense,balance,global_filter,local_filter,
                   resume=None,lazy=False):
    # The caller may retain the most recent accepted endpoint *within*
    # one fixed-theta walk. Particle labels change on sorting the physical
    # configuration. Permute both indices of both skew matrices together.
    x = start.copy()
    filled = np.zeros(len(s[0]), np.bool_)
    for u in x:filled[u]=True
    saved = np.empty((frames, len(x)), np.int64)
    r = _row_data(s, x)
    ry=np.empty_like(r)
    since = 0
    reused = False
    if resume is not None:
        last,mat,old,steps,valid,lp = resume
        if valid:
            n = len(x)
            lookup = np.full(len(s[0]),-1,np.int64)
            for i,site in enumerate(last):
                lookup[site] = i
            order = lookup[x]
            if np.min(order)<0:
                raise ValueError('Inconsistent inner-chain endpoint')
            a = np.empty_like(mat)
            inv = np.empty_like(old)
            for i in range(n):
                for j in range(n):
                    a[i,j] = mat[order[i],order[j]]
                    inv[i,j] = old[order[i],order[j]]
            safe = True
            since = steps
            reused = True
    if not reused:
        a = _matrix(s, x, r)
        logabs,inv,safe = _rebuild(a)
        lp = logabs + _jastrow(s,x)
    if not np.isfinite(lp):
        raise ValueError("Chain starts at a node")
    accepted, globals_accepted, locals_seen, rebuilds, fallbacks = 0, 0, 0, 1, 0
    nbal, abal, stuck, screened = 0, 0, 0, 0
    rebuilds -= int(reused)
    work = _move_workspace(len(x),len(s[0]))
    changes = work[3],work[4]
    for step in range(len(slots)):
        gi = global_ids[step]
        balanced, idle = False,False
        threshold = logu[step]
        if gi >= 0:
            y = replacements[gi].copy()
            dj = _jastrow(s,y)-_jastrow(s,x) if global_filter else 0.
        else:
            locals_seen += 1
            y = x.copy()
            if balance is not None and len(balance) and balance[step] >= 0.:
                balanced = True
                nbal += 1
                src = x[slots[step]]
                y[slots[step]] = _balanced_on_filled(src,filled,balance[step])
                idle = y[slots[step]] == src
                stuck += int(idle)
            else:
                y[slots[step]] = _empty_on_filled(filled,empties[step])
            dj = _jhop(s,x,x[slots[step]],y[slots[step]])
        if (gi >= 0 and global_filter) or (gi < 0 and local_filter):
            # With one uniform u, log(u) < min(0,2*dJ) + min(0,2*dPf).
            # Only the second stage needs the backflow rows and Pfaffian.
            if threshold >= 2.*dj:
                screened += int(gi < 0)
                sweep = step // sweep_size
                if (step+1) % sweep_size == 0 and sweep >= burn and (sweep-burn) % thin == 0:
                    saved[(sweep-burn)//thin] = np.sort(x)
                continue
            threshold += max(0.,2.*dj)
        if gi>=0:
            ry[:]=_row_data(s,y)
        else:
            src,dst=x[slots[step]],y[slots[step]]
            if src!=dst:filled[src]=False;filled[dst]=True
            _local_rows(s,x,r,y,ry,filled,slots[step],changes)
        full = dense or gi >= 0 or not safe
        if not full:
            ratio, ids, vals, counts, d, small, wt = _move(s, x, r, a, inv, y, ry, slots[step], work, lazy, changes)
            delta = np.log(abs(ratio)) + dj
            full = not np.isfinite(delta) or abs(ratio) < 1.e-10
        if full:
            fallbacks += int(gi < 0)
            trial_a = _matrix(s, y, ry)
            if gi >= 0 and not dense and safe:
                logabs = _global_logabs(trial_a)
            else:
                logabs = logpf(trial_a).real
            trial_lp = logabs + _jastrow(s,y)
            delta = trial_lp - lp
        if np.isnan(delta):
            raise FloatingPointError("Nonfinite Metropolis probability")
        if not idle and threshold < 2. * delta:
            abal += int(balanced)
            accepted += 1
            globals_accepted += int(gi >= 0)
            x,r,ry=y,ry,r
            if gi>=0:
                filled[:]=False
                for u in x:filled[u]=True
            since += 1
            lp += delta
            if full or since >= 32 or not _commit_move(a, inv, ids, vals, counts, d, small, wt, since % 8 == 0,lazy):
                a = _matrix(s, x, r)
                logabs,inv,safe = _rebuild(a)
                lp = logabs + _jastrow(s,x)
                since = 0
                rebuilds += 1
        elif gi<0 and src!=dst:
            filled[src]=True;filled[dst]=False
        sweep = step // sweep_size
        if (step+1) % sweep_size == 0 and sweep >= burn and (sweep-burn) % thin == 0:
            saved[(sweep-burn)//thin] = np.sort(x)
    result = (saved, np.sort(x), accepted, globals_accepted, locals_seen, rebuilds,
              fallbacks, nbal, abal, stuck, screened)
    return result,(x,a,inv,since,safe,lp)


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
    balance = balance_choices(sampler.rng,slots.shape,getattr(trial,'balanced_probability',0.),
                              getattr(trial,'global_probability',.05))
    def run(b):
        return _chain(s, sampler.occ[b], slots[b], empties[b], glob[b], repl, logu[b],
                      sampler.sweep_size, burn, thin, frames, dense, balance[b],
                      getattr(trial,'global_filter',False),getattr(trial,'local_filter',False),
                      getattr(trial,'pf_lazy_moves',trial.nf>=40))
    results = _map(run, list(range(chains)), trial.pf_threads)
    sampler.occ = np.stack([r[1] for r in results])
    accepted, accepted_global, ratios, builds, fallbacks, nbal, abal, stuck, screened = np.sum(
        [r[2:] for r in results], axis=0).tolist()
    sampler.last_kernel_stats = dict(kernel='fused', ratios=ratios-screened, full_fallbacks=fallbacks,
                                     local_attempted=ratios, local_screened=screened,
                                     root_rebuilds=builds, global_attempted=len(repl),
                                     global_accepted=accepted_global, balanced_attempted=nbal,
                                     balanced_accepted=abal, balanced_blocked=stuck,
                                     uniform_accepted=accepted-accepted_global-abal)
    if progress:
        progress(steps, steps, str(sampler.last_kernel_stats))
    return np.stack([r[0] for r in results], axis=1).reshape(-1, trial.nf)[:samples], accepted/(chains*steps)


@jit
def _hop_support(s, edge_i, edge_j):
    """V has support on the two orbital rows and unit endpoint vectors.

    Only the cross terms V_a.T H V_b with a != b enter a Pfaffian minor.
    For a single hop one of these two vectors is always an endpoint.
    """
    sites = s[1]
    n = len(sites)
    mask = np.zeros((n,n),np.bool_)
    for a,b in zip(edge_i,edge_j):
        for target in (a,b):
            for src in (a,b):
                for u in sites[src]:
                    if target != u:
                        mask[min(target,u),max(target,u)] = True
    rows,cols = np.nonzero(mask)
    return rows,cols,np.zeros((n,n),np.complex128)


@jit
def _hop_mask(s, reverse, edge_i, edge_j, filled, active):
    """Mark the H entries that can enter a single-hop minor of this root.

    V0 is the difference of the two sparse orbital rows. Every other V
    is a unit vector at a hop endpoint u, present only if some occupied
    slot *other than the moving one* responds to u. Pair each such u with
    both supports. This includes the endpoint pair because the first
    column of sites is the site itself. Keep all duplicate/zero terms.
    """
    sites = s[1]
    ptr, source = reverse[0], reverse[1]
    active[:] = False
    for a,b in zip(edge_i,edge_j):
        if (filled[a] < 0) == (filled[b] < 0):
            continue
        src = a if filled[a] >= 0 else b
        for u in (a,b):
            for off in range(ptr[u],ptr[u+1]):
                v = source[off]
                if v != src and filled[v] >= 0:
                    for site in (a,b):
                        for w in sites[site]:
                            active[min(u,w),max(u,w)] = True
                    break


@jit
def _fill_local(f,g,p,rows,cols,h,active=None):
    for a in range(len(rows)):
        i,j = rows[a],cols[a]
        if active is not None and not active[i,j]:
            continue
        v = f[i,j]
        for k in range(g.shape[1]):
            v += g[i,k]*p[j,k]
        h[i,j],h[j,i] = v,-v


@jit
def _green(s, x, r, inv):
    """G.T and P.T are sufficient for derivatives without hopping ratios."""
    f, sites, _, _, _, _ = s
    pt = np.zeros((len(x), len(f)), np.complex128)
    for k, i in enumerate(x):
        for m in range(sites.shape[1]):
            coeff = -r[k, m]
            if coeff != 0.:
                for j in range(len(f)):
                    pt[k, j] += coeff*f[sites[i, m], j]
    return -inv@pt, pt


@jit
def _products(s, x, r, inv, need_pairs, local=None, right=None):
    """Root contractions for all one- and two-body estimators.

    P = F R.T, G = P A^-1, H = F + G P.T. For a change R' = R+E V.T
    it suffices to gather E.T inv E, V.T G E and V.T H V on sparse support.
    """
    f, sites = s[0],s[1]
    if right is None:
        gt, pt = _green(s,x,r,inv)
    else:
        pt = right
        gt = -inv@pt
    if sites.shape[1] == 1 and not need_pairs:
        return gt, np.empty((0, 0), np.complex128)
    if local is not None and not need_pairs:
        rows, cols, h = local
        _fill_local(f,np.ascontiguousarray(gt.T),np.ascontiguousarray(pt.T),rows,cols,h)
        return gt, h
    h = f + gt.T@pt
    return gt, h


@jit
def _green_residual(s, x, r, a, inv, p, g):
    """Check every entry of A inv - I using A = R P and G = P inv.

    The sparse contraction R G costs O(width * Nf**2). Use a tighter
    tolerance than the direct check and revert to that check if the
    change of association could be significant, including near nodes.
    """
    n = len(x)
    mi = _inverse_bound(a,inv)
    if not np.isfinite(mi):
        return False
    mr,mp = 0.,0.
    for i in range(n):
        row = 0.
        for z in r[i]:
            row += abs(z.real)+abs(z.imag)
        mr = max(mr,row)
    # Independent maxima avoid one long loop-carried reduction. As in
    # the scalar check, a nonfinite contraction cannot pass the residual.
    col_max = np.zeros(n,np.float64)
    for i in range(len(p)):
        for j in range(n):
            z = p[i,j]
            col_max[j] = max(col_max[j],abs(z.real)+abs(z.imag))
    for value in col_max:
        mp = max(mp,value)
    # Bound the roundoff scale of the two complex contractions by
    # ||R||_inf * max|P_ij| * ||inv||_1. inv is explicitly skew.
    scale = mi*mr*mp
    if not 0. < scale*8*np.finfo(np.float64).eps*(n+2*r.shape[1]) < 1.e-9:
        return False
    row_values = np.empty(n,np.complex128)
    for i,u in enumerate(x):
        row_values[:] = 0.
        for t in range(r.shape[1]):
            site = s[1][u,t]
            coeff = r[i,t]
            for j in range(n):
                row_values[j] += coeff*g[site,j]
        row_values[i] -= 1.
        for z in row_values:
            if not z.real*z.real+z.imag*z.imag < 1.e-20:
                return False
    return True


@jit
def _checked_green(s, x, r, a, pt, buffers=None):
    """Reuse the same validated inverse in hopping and pair measurements.

    Optional site-major P and G belong to one worker. The caller must
    consume both views before the next image overwrites these buffers.
    """
    inv,log = _sweep_inverse(a)
    if buffers is None:
        p = np.ascontiguousarray(pt.T)
        g = np.empty_like(p)
    else:
        p,g = buffers
        for i in range(len(p)):
            for j in range(len(x)):
                p[i,j] = pt[j,i]
    np.dot(p,inv,g)
    safe = _green_residual(s,x,r,a,inv,p,g)
    if not safe:
        inv,safe = _inverse(a)
        np.dot(p,inv,g)
    return inv,safe,g,p,log


@jit
def _energy_products(s, x, r, a, pt, local, signed=None, b=0, active=None, buffers=None):
    """Keep P and G contiguous by site for both the residual and local H."""
    if local is None or not 40 <= len(a) <= 192:
        inv,safe = _inverse(a)
        if signed is not None:
            signed[0][b] = _root_logpf(a)
        gt,h = _products(s,x,r,inv,False,local,pt)
        return inv,safe,gt,h
    inv,safe,g,p,log = _checked_green(s,x,r,a,pt,buffers)
    if signed is not None:
        # An unresolved pivot, e.g. at an intrinsic node, must use
        # exactly the same signed amplitude as standalone sampling.
        signed[0][b] = log if np.isfinite(log) else _root_logpf(a)
    rows,cols,h = local
    _fill_local(s[0],g,p,rows,cols,h,active)
    return inv,safe,g.T,h


@jit
def _pair_products(s, x, r, a, pt):
    """Form the full skew contraction for one- and two-body observables.

    With no conjugation, H = F + P inv P.T is skew. Multiply one block
    row at a time from its diagonal onwards. Copy the opposite triangle
    with the fermionic sign, including when a tile ends inside a row.
    """
    f = s[0]
    n = len(f)
    if n < 144 or not 40 <= len(a) <= 192:
        inv,safe = _inverse(a)
        gt,h = _products(s,x,r,inv,True,None,pt)
        return inv,safe,gt,h
    inv,safe,g,p,_ = _checked_green(s,x,r,a,pt)
    h = np.empty_like(f)
    for start in range(0,n,32):
        end = min(start+32,n)
        block = g[start:end] @ p[start:].T
        for i in range(start,end):
            h[i,i] = 0.
            for j in range(i+1,n):
                value = f[i,j]+block[i-start,j-start]
                h[i,j],h[j,i] = value,-value
    return inv,safe,g.T,h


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
def _energy_scratch(s, edge_i, edge_j):
    """Reuse the graph and one private hop workspace across projected blocks."""
    reverse = incoming(s)
    work = workspace(s,reverse)
    # Dense BLAS is competitive on the small clusters and for wide maps.
    use_local = len(s[0]) >= 144 and 1 < s[1].shape[1] <= 8
    return reverse, work, _hop_support(s,edge_i,edge_j) if use_local else None


@jit
def _energy(s, roots, edge_i, edge_j, edge_t, v, observe, joint=None,
            mask=None, scratch=None, orbit=None, signed=None, projection=None, table=None):
    """Optionally select energy/gradient separately; orbit ties pairing derivatives."""
    out = np.zeros(len(roots), np.complex128)
    hops = np.zeros((len(roots) if observe else 0, len(edge_i), 2), np.complex128)
    reverse, work, local = _energy_scratch(s,edge_i,edge_j) if scratch is None else scratch
    pt = np.empty((roots.shape[1],len(s[0])),np.complex128)
    active = (np.empty((len(s[0]),len(s[0])),np.bool_)
              if local is not None and 40 <= roots.shape[1] <= 192 else None)
    buffers = None
    if active is not None and len(roots) > 1:
        shape = (len(s[0]),roots.shape[1])
        buffers = np.empty(shape,np.complex128),np.empty(shape,np.complex128)
    # A single-site orbital changes exactly one slot. On sparse graphs
    # contract that row of the inverse only with active destinations.
    direct = s[1].shape[1] == 1 and 4*len(edge_i) < roots.shape[1]*len(s[0])
    for b, x in enumerate(roots):
        need_energy = mask is None or mask[b,0]
        need_grad = joint is not None and (mask is None or mask[b,1])
        if not (need_energy or need_grad):
            continue
        filled = np.full(len(s[0]), -1, np.int64)
        for i, u in enumerate(x):
            filled[u] = i
        r = _row_data(s, x)
        a = _matrix(s, x, r, pt, table)
        if direct or not need_energy:
            if signed is not None:
                signed[0][b],inv,safe = _signed_rebuild(a)
            elif 40 <= len(a) <= 192:
                _,inv,safe = _rebuild(a)
            else:
                inv,safe = _inverse(a)
            # Even when eta starts at zero, retain d log(Pf)/d eta using
            # P.T and the potentially wider derivative support.
            product,h = pt,np.empty((0,0),np.complex128)
        else:
            if active is not None:
                _hop_mask(s,reverse,edge_i,edge_j,filled,active)
            inv,safe,product,h = _energy_products(s,x,r,a,pt,local,signed,b,active,buffers)
        if signed is not None:
            signed[0][b] += _jastrow(s,x)+signed[1]
            if not np.isfinite(signed[0][b].real):
                # The local ratio is undefined. Let the caller evaluate
                # H psi itself at this image, even if its amplitude is zero.
                out[b] = complex(np.nan,0.)
                continue
        if projection is not None and need_grad and not safe:
            # Evaluate H psi and d psi together through the scaled fallback.
            out[b] = complex(np.nan,0.)
            continue
        if need_energy:
            field = jastrow_field(s,x)
            # Count each occupied intratriangle pair by its larger site
            # label rather than comparing all Nf*(Nf-1)/2 slot pairs.
            # The diagonal term adds the very same number of copies of v.
            for u in x:
                for j in range(3*(u//3),u):
                    if filled[j] >= 0:
                        out[b] += v
            for k, (i, j) in enumerate(zip(edge_i, edge_j)):
                if (filled[i] < 0) == (filled[j] < 0):
                    continue
                src, dst = (i, j) if filled[i] >= 0 else (j, i)
                if safe:
                    if direct:
                        slot = filled[src]
                        ratio = 0j
                        for l in range(len(x)):
                            ratio -= inv[slot,l]*pt[l,dst]
                    else:
                        ratio = transition_minor(s,reverse,work,filled,r,inv,product,h,src,dst,-1,-1)
                if not safe or not np.isfinite(ratio) or abs(ratio) < 1.e-10:
                    y = x.copy()
                    y[filled[src]] = dst
                    ratio = np.exp(logpf(_matrix(s, y, _row_data(s,y))) - logpf(a))
                ratio *= np.exp(jastrow_change(s[4],field,src,dst,-1,-1))
                out[b] += edge_t[k]*ratio
                if observe:
                    hops[b, k, int(i != src)] = ratio
        if joint is not None and need_grad and safe and (projection is None or np.isfinite(out[b])):
            row = b if projection is None else 0
            write_root(joint,row,x,filled,r,inv,product,direct or not need_energy,orbit)
            if projection is not None:
                # Reduce this complete image derivative while its single
                # scratch row is hot. Keep the serial image summation order.
                weights,z,jac = projection
                if weights[b] != 0.:
                    add_projected_row(joint,0,weights[b],z,jac,joint[0].shape[1])
    return out, hops


def local_energies(trial, theta, occ, v, chunk, observer, progress, joint=None):
    s = parameters(trial.prepare(theta))
    out = np.empty(len(occ), complex)
    def run(args):
        offset, batch = args
        data = None if joint is None else joint.block(offset,len(batch))
        energy,hops = _energy(s, batch, trial.edge_i, trial.edge_j, trial.edge_t,
                              float(v), observer is not None, data)
        return energy,hops,data
    # At most one uncompressed derivative block per worker in packed mode.
    stride = (1 if joint is not None and joint.packed else 8)*chunk*trial.pf_threads
    for start in range(0, len(occ), stride):
        x = occ[start:start+stride]
        batches = [x[i:i+chunk] for i in range(0, len(x), chunk)]
        args = [(start+a*chunk,batch) for a,batch in enumerate(batches)]
        for a, (e, hops, data) in enumerate(_map(run, args, trial.pf_threads)):
            offset = start + a*chunk
            out[offset:offset+len(e)] = e
            if joint is not None:
                joint.receive(offset,data,batches[a])
            if observer:
                n = np.zeros((len(e), trial.g.Ns))
                n[np.arange(len(e))[:, None], batches[a]] = 1.
                observer(offset, n, hops)
        if progress:
            progress(start + len(x), len(occ), 'compiled hopping ratios')
    if not np.all(np.isfinite(out)):
        raise FloatingPointError('Nonfinite local energy')
    return out
