"""Coherent local energy and analytic SR for a projected unrestricted Pfaffian."""
import numpy as np
from fullpf_kernels import parameters, _energy, _map, jit, _energy_scratch, image_table
from fullpf_projected_sampler import (_parts, _pull, image_logs, coherent_logs,
                                      apply_gauge_logs, intrinsic_log_and_coeff,
                                      _check_image_table)
from fullpf_joint import add_projected_row, jastrow_features
from fullpf_sr import PfDesign, RealTRDesign, _design_array


def _workspace(t, batch, norb=None, jastrow=True):
    # Thread-local, recycled across samples and symmetry blocks.
    k = t.nj if jastrow else 0
    return (np.empty((batch,t.norb if norb is None else norb),complex), np.empty((batch,k)),
            np.empty((batch,t.nb),complex), np.zeros(batch,bool),
            t.btargets,t.bvalid,t.bmats,t.jmats[:k],t.jrows[:k],t.jconstants[:k],t.nf/t.g.Ns,
            np.empty((0,0),complex),np.empty((0,0,0),complex))


@jit
def _reduce(data, weights, z, j, n, bad):
    valid = data[3]
    for i, w in enumerate(weights):
        if w == 0.:
            continue
        if not valid[i]:
            bad[i] = True
            continue
        add_projected_row(data,i,w,z,j,n)


def _fallback(t, theta, prep, x, log, coeff, scale, v, grad):
    """Scaled H psi and d psi even at nodes of an individual image."""
    amp = np.exp(log-scale)
    filled = np.full(t.g.Ns,-1,int)
    filled[x] = np.arange(t.nf)
    count = np.bincount(x//3,minlength=t.g.Ns//3)
    energy = v*(count@(count-1))/2*amp
    active = (filled[t.edge_i] >= 0) != (filled[t.edge_j] >= 0)
    left, right = t.edge_i[active], t.edge_j[active]
    y = np.tile(x,(len(left),1))
    y[np.arange(len(y)),np.maximum(filled[left],filled[right])] = np.where(
        filled[left] >= 0,right,left)
    for a in range(0,len(y),16):
        energy += t.edge_t[active][a:a+16] @ np.exp(prep.logpsi(y[a:a+16])-scale)
    der = None
    if grad:
        # Called serially: the reference cofactor method uses trial._current_occ.
        d = t.amplitude_derivatives(x[None],theta,np.array([amp]),-scale)[0]
        k = 2*t.norb
        der = coeff*np.concatenate([d[:t.norb],d[k+t.nj:k+t.nj+t.nb],d[k:k+t.nj]])
    return coeff*energy, der


class ProjectedPool:
    """Unique configurations with multiplicities and actual Markov time order."""
    def __init__(self, sector, occ, logs):
        self.sector = sector
        self.occ, first, inv, self.counts = np.unique(
            occ,axis=0,return_index=True,return_inverse=True,return_counts=True)
        self.index = inv.reshape(-1)
        self.logs = logs[first]
        self.logpsi = coherent_logs(self.logs,sector)
        if not np.isfinite(self.logpsi).all():
            raise ValueError('Projected pool includes a node')
        self.weights = self.counts/len(occ)

    def reweight(self, prep, logs=None):
        if logs is None:
            logs = image_logs(prep,self.sector,self.occ)
        elif logs.shape != self.logs.shape:
            raise ValueError('Incompatible candidate image logs')
        lp = coherent_logs(logs,self.sector)
        delta = 2*(lp.real-self.logpsi.real)
        if not np.isfinite(delta).any():
            raise ValueError('Proposed step annihilates the sample pool')
        ratio = np.exp(delta-delta.max())
        weights = self.weights*ratio
        weights /= weights.sum()
        # ESS fraction of the original sample sequence, including repeats.
        ess = 1./np.sum(weights**2/self.weights)
        return logs,weights,ess


def _image_ranges(samples, images, threads):
    """Partition independent image evaluations before any coherent sums.

    Keep complete configurations together for pools large enough to
    balance the workers. For short uneven pools give each worker one
    contiguous interval of the flattened (sample, image) grid.
    """
    if min(samples, images, threads) < 1:
        raise ValueError('Expected positive image grid dimensions and workers')
    split = (images >= 32 and samples < 4*threads and samples % threads != 0)
    units = samples*images if split else samples
    workers = min(threads, units)
    width, extra = divmod(units, workers)
    step = 1 if split else images
    return [(step*(i*width+min(i,extra)), step*((i+1)*width+min(i+1,extra)))
            for i in range(workers)]


def image_energy_logs(prep, sector, occ, v, batch):
    """Return signed image logs and raw local energies in a single pass.

    The signed skew sweep already computes log Pf. Keep its result when
    both quantities are needed. An intrinsic node has a nonfinite local
    energy sentinel. Only the caller knows how to scale H psi there.
    """
    t = prep.trial
    s = parameters(prep)
    m,ng = len(occ),len(sector.coeff)
    if batch<1 or m<1 or occ.shape!=(m,t.nf):
        raise ValueError('Invalid joint image batch')
    logs = np.empty((m,ng),np.complex128)
    local = np.empty_like(logs)
    table = image_table(s,m*ng)
    def run(bounds):
        lo,hi = bounds
        work = _energy_scratch(s,t.edge_i,t.edge_j)
        for i in range(lo//ng,(hi-1)//ng+1):
            left,right = max(0,lo-i*ng),min(ng,hi-i*ng)
            roots = _pull(sector.inverse[left:right],occ[i])
            for start in range(0,len(roots),batch):
                sl = slice(left+start,min(left+start+batch,right))
                signed = (logs[i,sl],prep.jconstant)
                local[i,sl] = _energy(s,roots[start:start+batch],t.edge_i,t.edge_j,t.edge_t,float(v),
                                      False,None,None,work,None,signed,None,table)[0]
    _map(run,_image_ranges(m,ng,t.pf_threads),t.pf_threads)
    return apply_gauge_logs(logs,sector,occ),local


@jit
def probe_weights(a, budget, u):
    """Unbiased image quadrature with a deterministic control variate.

    Anchor on the largest modulus. Integrate differences to the anchor by
    systematic probability-proportional-to-size sampling on the rest.
    Exact nodes and underflow use the complete sum.
    """
    if budget == 0 or budget >= len(a):
        return a
    if budget < 2 or not 0 <= u < 1:
        raise ValueError('Need >=2 probes and a uniform offset')
    p = np.abs(a)
    if p.min() <= 1.e-100*p.max():
        return a
    h = np.argmax(p)
    p[h] = 0.
    p *= (budget-1)/p.sum()
    weights = np.zeros_like(a)
    lower = 0.
    for i in range(len(a)):
        if i != h:
            upper = lower+p[i]
            hits = np.floor(upper+u) - np.floor(lower+u)
            if hits:
                weights[i] = a[i]*(hits/p[i])
            lower = upper
    weights[h] = a.sum()-weights.sum()
    return weights


@jit
def _fold_pairing(source,orbit,dest):
    """Accumulate dF once per configuration, including orbit orientation."""
    pos = 0
    for i in range(len(orbit)):
        for j in range(i+1,len(orbit)):
            code = orbit[i,j]
            if code>0:
                dest[code-1] += source[pos]
            elif code<0:
                dest[-code-1] -= source[pos]
            pos += 1


@jit
def _exact_gradient_rows(s,occ,logs,inverse,coeff,real,edge_i,edge_j,edge_t,v,
                         batch,rows,data,work,z,j,out,denominators,failed,
                         norb,full_n,orbit,fold,same_j,jmat,jrows,jconstants,nu,table=None):
    """Keep the exact energy/gradient image loop off the Python GIL.

    Each worker owns disjoint output rows and one recycled root workspace.
    The fallback mask is returned to Python for the same node-safe
    amplitude derivatives as before. No image or sample is discarded.
    """
    _check_image_table(s,table)
    expanded = np.empty(full_n if fold else 0,np.complex128)
    features = np.empty(len(jmat) if same_j else 0,np.float64)
    for row,i in enumerate(rows):
        a, den, scale, _ = _parts(logs[i],coeff,real)
        denominators[i] = den
        if den == 0.:
            raise ValueError('Zero projected amplitude in energy evaluation')
        roots = _pull(inverse,occ[i])
        if same_j:
            jastrow_features(occ[i],jmat,jrows,jconstants,nu,features)
            j[i] = (complex(den.real,a.sum().imag) if real else den)*features
        bad = ~np.isfinite(logs[i].real)
        finite = np.flatnonzero(~bad)
        dest = expanded if fold else z[i]
        if fold:
            expanded[:] = 0.
        total = 0j
        stream_projected=abs(den)>=1.e-6*np.abs(a).sum()
        for start in range(0,len(finite),batch):
            idx = finite[start:start+batch]
            el,_ = _energy(s,roots[idx],edge_i,edge_j,edge_t,v,False,data,None,work,
                           None if fold else orbit,None,(a[idx],dest,j[i]),table,stream_projected)
            invalid = ~np.isfinite(el)
            bad[idx] = invalid
            # Same complex dot product on the finite image subset.
            total += a[idx[~invalid]] @ el[~invalid]
        if fold and orbit is not None:
            _fold_pairing(expanded,orbit,z[i])
            z[i,norb:] = expanded[full_n-(len(z[i])-norb):]
        out[i] = total
        failed[row] = bad


def _invariant_jastrow(trial, sector):
    """Check the actual channels, never infer invariance from the irrep label.

    For a symmetry-invariant diagonal feature J_k(x), the projected derivative
    numerator is J_k(x) * sum_g a_g. This remains true at individual-image
    nodes and for the real TR projection. Cache only the last projector
    and retain copies of the checked data, so custom channel/map edits
    cannot accidentally reuse a previous positive result.
    """
    cached = getattr(trial,'_jastrow_projection_cache',None)
    mat,rows = trial.jmats,trial.jrows
    if (cached is not None and cached[0] is sector
            and np.array_equal(cached[2],mat) and np.array_equal(cached[3],rows)
            and np.array_equal(cached[4],sector.inverse)):
        return cached[1]
    answer = all(np.array_equal(mat,mat[:,p[:,None],p]) and np.array_equal(rows,rows[:,p])
                 for p in sector.inverse)
    trial._jastrow_projection_cache = (sector,answer,mat.copy(),rows.copy(),sector.inverse.copy())
    return answer


def evaluate(trial, theta, sector, occ, logs, v, grad=False, batch=16,
             max_mib=3072, probes=0, offsets=None, scratch=None, paired=False, restriction=None, image_energy=None,
             share_jastrow=True, fused_exact=None):
    """Return E_loc and uncentered projected derivatives compressed as Z,J.

    For a real projection, Re(Z) and -Im(Z) are d log Phi/d Re and
    d log Phi/d Im. Taking the real part before forming i Z would lose
    all derivatives in the imaginary parameter coordinates.

    In paired energy-only mode return two independent quadratures per
    sample. Shared images within a pair require just one local energy.
    """
    t = trial
    m, ng = len(occ), len(sector.coeff)
    # The compiled outer loop benefits the one-image raw phase. Measured
    # large full projections are dominated by the inner numerical kernel,
    # and the existing image loop was slightly faster on the test CPU.
    if fused_exact is None:
        fused_exact = ng==1
    if image_energy is not None and (image_energy.shape!=(m,ng) or grad or probes or paired):
        raise ValueError('Precomputed roots require a complete energy-only evaluation')
    if paired and (grad or not probes):
        raise ValueError('Paired evaluation is for energy-only image probes')
    if batch < 1 or m < 1 or logs.shape != (m,ng):
        raise ValueError('Incompatible image logs or block size')
    if probes and (probes < 2 or offsets is None or offsets.shape != (m,2)):
        raise ValueError('Provide two independent offsets per sample')
    batch = min(batch,ng)
    prep = t.prepare(theta)
    s = parameters(prep)
    out = np.empty((m,2) if paired else m,complex)
    denominators = np.empty(m,complex)
    norb = t.norb if restriction is None else restriction.norb
    orbit = None if restriction is None else restriction.signed_orbit
    if restriction is not None and (restriction.g is not t.g or restriction.nj!=t.nj or restriction.nb!=t.nb):
        raise ValueError("Incompatible periodic derivative map")
    if restriction is not None:
        from fullpf_periodic_projection import restrict
        restrict(t,restriction,theta)
    n, k = norb+t.nb,t.nj
    full_n = t.norb+t.nb
    # The signed restriction map is linear and independent of the image.
    # For many images, reduce contiguous full rows before scattering to
    # periodic orbits. Only two temporary full rows per worker are needed.
    resident = t.pf_threads*(n+k)+m*k+(m*n if scratch is None else 0)
    extra = t.pf_threads*(2*full_n-n)
    fold = (grad and restriction is not None and ng>=8 and not probes
            and prep.has_backflow and 16*(resident+extra)<=max_mib*2**20)
    if grad and 16*resident > max_mib*2**20:
        raise MemoryError('Projected derivatives exceed --max-mib. Reduce samples or threads')
    free = max_mib*2**20-16*(resident+extra*fold) if grad else max_mib*2**20
    visits = m*min(ng,probes or ng) if image_energy is None else 0
    table = image_table(s,visits,free)
    z = _design_array(m,n,scratch) if grad else None
    if grad:
        z.fill(0.)
    j = np.zeros((m,k),complex) if grad else None
    # Only exact sums enter this path. The old image quadrature/feature
    # accumulation remains available for probes and arbitrary channel layouts.
    same_j = grad and share_jastrow and ng>=4 and not probes and _invariant_jastrow(t,sector)
    def run(rows):
        data = _workspace(t,1,t.norb if fold else norb,not same_j) if grad else None
        work = _energy_scratch(s,t.edge_i,t.edge_j) if image_energy is None else None
        failed = []
        if grad and fused_exact and not probes:
            marks = np.empty((len(rows),ng),bool)
            _exact_gradient_rows(s,occ,logs,sector.inverse,sector.coeff,sector.real,
                                 t.edge_i,t.edge_j,t.edge_t,float(v),batch,rows,data,work,
                                 z,j,out,denominators,marks,norb,full_n,orbit,fold,same_j,
                                 t.jmats,t.jrows,t.jconstants,t.nf/t.g.Ns,table)
            for ri in np.flatnonzero(marks.any(axis=1)):
                i = rows[ri]
                a,_,scale,_ = _parts(logs[i],sector.coeff,sector.real)
                bad = marks[ri]
                roots = _pull(sector.inverse,occ[i])
                failed.append((i,roots[bad],np.flatnonzero(bad),scale,a,a,a))
            return failed
        features = np.empty(k) if same_j else None
        expanded = np.empty(full_n,complex) if fold else None
        for i in rows:
            a, den, scale, _ = _parts(logs[i],sector.coeff,sector.real)
            denominators[i] = den
            if den == 0:
                raise ValueError('Zero projected amplitude in energy evaluation')
            roots = _pull(sector.inverse,occ[i]) if image_energy is None else None
            wa = wd = a
            if same_j:
                jastrow_features(occ[i],t.jmats,t.jrows,t.jconstants,t.nf/t.g.Ns,features)
                j[i] = (complex(den.real,a.sum().imag) if sector.real else den)*features
            if probes:
                wa = probe_weights(a,probes,offsets[i,0])
                wd = probe_weights(a,probes,offsets[i,1]) if grad or paired else wa
            bad = ~np.isfinite(logs[i].real)
            active = ((wa!=0)|(wd!=0)) if probes else np.ones(ng,bool)
            if probes and np.any(a == 0):
                active[:] = True
            finite = np.flatnonzero(~bad & active)
            total = second = 0j
            stream_projected=not probes and abs(den)>=1.e-6*np.abs(a).sum()
            if fold:
                expanded.fill(0.)
            for start in range(0,len(finite),batch):
                idx = finite[start:start+batch]
                # The two independent quadratures need not visit the same images.
                # Never read a skipped derivative row from a recycled workspace.
                mask = np.column_stack((wa[idx]!=0,wd[idx]!=0)) if probes and grad else None
                if image_energy is None:
                    el, _ = _energy(s,roots[idx],t.edge_i,t.edge_j,t.edge_t,float(v),
                                    False,data,mask,work,None if fold else orbit,None,
                                    (wd[idx],expanded if fold else z[i],j[i]) if grad else None,table,stream_projected)
                else:
                    el = image_energy[i,idx]
                invalid = ~np.isfinite(el)
                bad[idx] = invalid
                total += wa[idx[~invalid]] @ el[~invalid]
                if paired:
                    second += wd[idx[~invalid]] @ el[~invalid]
            if fold:
                _fold_pairing(expanded,orbit,z[i])
                z[i,norb:] = expanded[t.norb:]
            if paired:
                out[i] = total,second
            else:
                out[i] = total
            if bad.any():
                if roots is None:
                    roots = _pull(sector.inverse,occ[i])
                failed.append((i,roots[bad],np.flatnonzero(bad),scale,a,wa,wd))
        return failed
    blocks = np.array_split(np.arange(m),min(t.pf_threads,m))
    for failed in _map(run,blocks,t.pf_threads):
        for i,roots,ops,scale,a,wa,wd in failed:
            for x,h in zip(roots,ops):
                log0,coef0=intrinsic_log_and_coeff(sector,occ[i],h,logs[i,h])
                e,d = _fallback(t,theta,prep,x,log0,coef0,scale,v,grad)
                # Even if one image is a node it can have nonzero H psi.
                # In that case both weights use the complete sum.
                if paired:
                    for k,w in enumerate((wa,wd)):
                        out[i,k] += e if w[h]==a[h] else e*(w[h]/a[h])
                else:
                    out[i] += e if wa[h]==a[h] else e*(wa[h]/a[h])
                if grad:
                    if wd[h]!=a[h]:
                        d *= wd[h]/a[h]
                    if restriction is None:
                        z[i] += d[:n]
                    else:
                        z[i,:norb] += restriction.expand.T@d[:t.norb]
                        z[i,norb:] += d[t.norb:full_n]
                    if not same_j:
                        j[i] += d[full_n:]
    # Broadcast a single denominator per sample; this is the same
    # elementwise complex division without a Python loop over MC roots.
    if sector.real:
        out.imag.fill(0.)
    out /= denominators[:,None] if paired else denominators
    if grad:
        z /= denominators[:,None]
        j /= denominators[:,None]
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite projected energy')
    return out,z,j


@jit
def _center_scale(data,mean,root):
    """One memory pass over the compact complex Jacobian."""
    for i in range(data.shape[0]):
        for k in range(data.shape[1]):
            data[i,k] = (data[i,k]-mean[k])*root[i]


def sr_system(t, sector, weights, local, z, j, max_mib=3072, scratch=None):
    """Center and scale in place. Return real SR design, gradient and force."""
    mean = weights@local
    root = np.sqrt(weights)
    force = 2*root*(local-mean)
    for data in (z,j):
        # On large Jacobians the two vectorized assignments would stream
        # the same memory twice. Small arrays need no JIT or layout change.
        if data.nbytes >= 16*2**20:
            _center_scale(data,weights@data,root)
        else:
            data -= weights@data
            data *= root[:,None]
    n = t.norb
    if sector.real:
        design = RealTRDesign(z,j,n)
    elif np.allclose(j.imag,0.,rtol=0.,atol=1.e-12):
        design = PfDesign(z,j.real.copy(),n)
    else:
        # A future noninvariant Jastrow channel needs a general real design.
        rows = 2*len(weights)
        if scratch is None and z.nbytes+j.nbytes+8*rows*t.nparam > max_mib*2**20:
            raise MemoryError('Expanded projected derivative layout exceeds --max-mib')
        design = _design_array(rows,t.nparam,scratch,float)
        offset = 0
        for a, imaginary in ((z[:,:n],False),(z[:,:n],True),(j,False),
                             (z[:,n:],False),(z[:,n:],True)):
            width = a.shape[1]
            dst = design[:,offset:offset+width]
            if imaginary:
                np.negative(a.imag,out=dst[:len(weights)])
            else:
                dst[:len(weights)] = a.real
            if not sector.real:
                dst[len(weights):] = a.real if imaginary else a.imag
            offset += width
    rhs = force.real if sector.real else np.concatenate([force.real,force.imag])
    return design,design.T@rhs,rhs
