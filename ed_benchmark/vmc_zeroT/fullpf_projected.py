"""Coherent local energy and analytic SR for a projected unrestricted Pfaffian."""
import numpy as np
from fullpf_kernels import parameters, _energy, _map, jit, _energy_scratch
from fullpf_projected_sampler import _parts, _pull, image_logs, coherent_logs
from fullpf_sr import PfDesign, RealTRDesign, _design_array


def _workspace(t, batch, norb=None):
    # Thread-local, recycled across samples and symmetry blocks.
    return (np.empty((batch,t.norb if norb is None else norb),complex), np.empty((batch,t.nj)),
            np.empty((batch,t.nb),complex), np.zeros(batch,bool),
            t.btargets,t.bvalid,t.bmats,t.jmats,t.jrows,t.jconstants,t.nf/t.g.Ns,
            np.empty((0,0),complex),np.empty((0,0,0),complex))


@jit
def _reduce(data, weights, z, j, n, bad):
    f, features, eta, valid = data[0], data[1], data[2], data[3]
    for i, w in enumerate(weights):
        if w == 0.:
            continue
        if not valid[i]:
            bad[i] = True
            continue
        for k in range(n):
            z[k] += w*f[i,k]
        for k in range(eta.shape[1]):
            z[n+k] += w*eta[i,k]
        for k in range(features.shape[1]):
            j[k] += w*features[i,k]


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

    def reweight(self, prep):
        logs = image_logs(prep,self.sector,self.occ)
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


def evaluate(trial, theta, sector, occ, logs, v, grad=False, batch=16,
             max_mib=3072, probes=0, offsets=None, scratch=None, paired=False, restriction=None):
    """Return E_loc and uncentered projected derivatives compressed as Z,J.

    For a real projection, Re(Z) and -Im(Z) are d log Phi/d Re and
    d log Phi/d Im. Taking the real part before forming i Z would lose
    all derivatives in the imaginary parameter coordinates.

    In paired energy-only mode return two independent quadratures per
    sample. Shared images within a pair require just one local energy.
    """
    t = trial
    m, ng = len(occ), len(sector.coeff)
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
    norb = t.norb if restriction is None else restriction.norb
    orbit = None if restriction is None else restriction.signed_orbit
    if restriction is not None and (restriction.g is not t.g or restriction.nj!=t.nj or restriction.nb!=t.nb):
        raise ValueError("Incompatible periodic derivative map")
    if restriction is not None:
        from fullpf_periodic_projection import restrict
        restrict(t,restriction,theta)
    n, k = norb+t.nb,t.nj
    full_n = t.norb+t.nb
    resident = batch*t.pf_threads*(n+k)+m*k+(m*n if scratch is None else 0)
    if grad and 16*resident > max_mib*2**20:
        raise MemoryError('Projected derivatives exceed --max-mib. Reduce samples, batch or threads')
    z = _design_array(m,n,scratch) if grad else None
    if grad:
        z.fill(0.)
    j = np.zeros((m,k),complex) if grad else None
    def run(rows):
        data = _workspace(t,batch,norb) if grad else None
        work = _energy_scratch(s,t.edge_i,t.edge_j)
        failed = []
        for i in rows:
            a, den, scale, _ = _parts(logs[i],sector.coeff,sector.real)
            if den == 0:
                raise ValueError('Zero projected amplitude in energy evaluation')
            roots = _pull(sector.inverse,occ[i])
            wa = wd = a
            if probes:
                wa = probe_weights(a,probes,offsets[i,0])
                wd = probe_weights(a,probes,offsets[i,1]) if grad or paired else wa
            bad = ~np.isfinite(logs[i].real)
            active = ((wa!=0)|(wd!=0)) if probes else np.ones(ng,bool)
            if probes and np.any(a == 0):
                active[:] = True
            finite = np.flatnonzero(~bad & active)
            total = second = 0j
            for start in range(0,len(finite),batch):
                idx = finite[start:start+batch]
                if grad:
                    data[3][:] = False
                # The two independent quadratures need not visit the same images.
                # Never read a skipped derivative row from a recycled workspace.
                mask = np.column_stack((wa[idx]!=0,wd[idx]!=0)) if probes and grad else None
                el, _ = _energy(s,roots[idx],t.edge_i,t.edge_j,t.edge_t,float(v),
                                False,data,mask,work,orbit)
                invalid = ~np.isfinite(el)
                if grad:
                    data[3][:len(idx)] &= ~invalid
                    _reduce(data,wd[idx],z[i],j[i],norb,invalid)
                bad[idx] = invalid
                total += wa[idx[~invalid]] @ el[~invalid]
                if paired:
                    second += wd[idx[~invalid]] @ el[~invalid]
            if paired:
                out[i] = total,second
            else:
                out[i] = total
            if bad.any():
                failed.append((i,roots[bad],np.flatnonzero(bad),scale,a,wa,wd))
        return failed
    blocks = np.array_split(np.arange(m),min(t.pf_threads,m))
    for failed in _map(run,blocks,t.pf_threads):
        for i,roots,ops,scale,a,wa,wd in failed:
            for x,h in zip(roots,ops):
                e,d = _fallback(t,theta,prep,x,logs[i,h],sector.coeff[h],scale,v,grad)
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
                    j[i] += d[full_n:]
    for i in range(m):
        den = _parts(logs[i],sector.coeff,sector.real)[1]
        out[i] = (out[i].real if sector.real else out[i])/den
        if grad:
            z[i] /= den
            j[i] /= den
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite projected energy')
    return out,z,j


def sr_system(t, sector, weights, local, z, j, max_mib=3072, scratch=None):
    """Center and scale in place. Return real SR design, gradient and force."""
    mean = weights@local
    root = np.sqrt(weights)
    force = 2*root*(local-mean)
    for data in (z,j):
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
