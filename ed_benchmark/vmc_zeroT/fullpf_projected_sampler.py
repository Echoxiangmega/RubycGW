"""Sampling a coherent projection without updating a full group at every hop.

Let a_g=c_g <g^-1 x|psi>, M=sum |a_g|^2, Phi=sum a_g (or its
real part). Choose g with probability |a_g|^2/M. Any fixed power of
the raw Metropolis kernel in that image, mapped back, gives a proposal
reversible w.r.t. M after summing over g. One outer accept/reject with
target/M therefore samples the coherent law, including interference.
"""
import numpy as np
from fullpf_kernels import (jit, _map, _root_logs, _chain, _chain_segment, parameters,
                            proposals, balance_choices, _empty_site, image_table)


@jit
def _parts(logs, coeff, real):
    scale = -np.inf
    for v in logs:
        if np.isnan(v.real) or not np.isfinite(v.imag) or v.real == np.inf:
            raise FloatingPointError('Nonfinite image amplitude')
        scale = max(scale, v.real)
    a = np.zeros(len(logs), np.complex128)
    if scale == -np.inf:
        return a, 0j, scale, -np.inf
    total, norm, size = 0j, 0., 0.
    for i, v in enumerate(logs):
        z = coeff[i]*np.exp(v-scale)
        a[i] = z
        total += z
        norm += abs(z)**2
        size += abs(z)
    if real:
        total = complex(total.real, 0.)
    # Resolve exact symmetry nodes to floating-point precision relative
    # to the sum of moduli. Do not floor or regularize MH probabilities.
    if abs(total) <= 64*np.finfo(np.float64).eps*size:
        return a, 0j, scale, -np.inf
    return a, total, scale, 2*np.log(abs(total)) - np.log(norm)


@jit
def _pick(a, u):
    w = np.abs(a)**2
    threshold = u*w.sum()
    last = -1
    for i, v in enumerate(w):
        if v > 0:
            last = i
            threshold -= v
            if threshold < 0.:
                break
    return last


@jit
def _pull(inverse, x):
    out = np.empty((len(inverse), len(x)), np.int64)
    for i, p in enumerate(inverse):
        for j, site in enumerate(x):
            out[i,j] = p[site]
    return out



@jit
def _gauge_parity(x):
    n=0
    for i in x:n+=int(i%6>=3)
    return 1-2*(n%2)

@jit
def _signed_image_logs(logs,x,mask):
    if mask is not None and _gauge_parity(x)<0:
        for h in range(len(logs)):
            if mask[h]:logs[h]+=1j*np.pi
    return logs

def apply_gauge_logs(logs,sector,occ):
    mask=getattr(sector,'gauge_mask',None)
    if mask is not None and np.any(mask):
        odd=((np.asarray(occ)%6>=3).sum(axis=1)%2).astype(bool)
        logs[np.ix_(odd,np.asarray(mask,bool))]+=1j*np.pi
    return logs

def intrinsic_log_and_coeff(sec,x,h,log):
    mask=getattr(sec,'gauge_mask',None)
    if mask is not None and mask[h] and int(np.sum(np.asarray(x)%6>=3))%2:
        return log-1j*np.pi,-sec.coeff[h]
    return log,sec.coeff[h]

@jit
def _check_image_table(s, table):
    """Validate shared orbital storage before a compiled orbit loop.

    Both nonempty layouts use the same Numba array type. The five-lane
    version requires a direct contraction for every missing pattern.
    """
    if table is not None and len(table):
        ns = len(s[0])
        if (s[1].shape[1] != 5 or table.shape[0] != ns or table.shape[2] != ns
                or table.shape[1] not in (5,16)):
            raise ValueError('Incompatible orbital table for projected images')


@jit
def _images(s, constant, inverse, rows, table=None):
    _check_image_table(s,table)
    out = np.empty((len(rows), len(inverse)), np.complex128)
    for i,x in enumerate(rows):
        out[i] = _root_logs(s, _pull(inverse,x), constant, table)
    return out


def image_logs(prepared, sector, occ):
    trial = prepared.trial
    s = parameters(prepared)
    def run(x):
        return _images(s, prepared.jconstant, sector.inverse, x, table)
    rows = np.ascontiguousarray(occ, np.int64)
    if rows.ndim != 2 or rows.shape[1] != trial.nf or not len(rows):
        raise ValueError('Invalid image roots')
    table = image_table(s,len(rows)*len(sector.coeff))
    blocks = np.array_split(rows, min(trial.pf_threads, len(rows)))
    return apply_gauge_logs(np.vstack(_map(run, blocks, trial.pf_threads)),sector,rows)


@jit
def _project_logs(logs, coeff, real):
    result = np.empty(len(logs), np.complex128)
    for i, row in enumerate(logs):
        _, den, scale, _ = _parts(row, coeff, real)
        result[i] = scale+np.log(den) if den != 0 else complex(-np.inf,0.)
    return result


def coherent_logs(logs, sector):
    return _project_logs(logs, sector.coeff, sector.real)


def correction_schedule(burn, thin, frames, micro, span):
    """Cumulative raw hop counts at mandatory projection tests.

    Use a fixed power of the same reversible kernel within an image.
    Close a partial block at burn-in and at every requested saved frame.
    Block lengths must not depend on states, moves or acceptance rates.
    """
    if not isinstance(span,(int,np.integer)) or span < 1:
        raise ValueError('Use a positive integer correction span')
    def blocks(length):
        full, remainder = divmod(length,span)
        return [span]*full + ([remainder] if remainder else [])
    warm = blocks(burn)
    stride = blocks(thin)
    boundaries = np.cumsum([0]+warm+stride*frames,dtype=np.int64)*micro
    return boundaries, len(warm), len(stride)


@jit
def _walk(s, constant, inverse, forward, coeff, real, start, logs,
          slots, empties, glob, repl, logu, balance, pick, outer,
          boundaries, burn, thin, frames, direct, global_filter, local_filter,gauge_mask=None,lazy=False,
          table=None):
    _check_image_table(s,table)
    x = start.copy()
    a, den, scale, corr = _parts(logs, coeff, real)
    if den == 0:
        raise ValueError('Chain starts at a projected node')
    saved = np.empty((frames,len(x)), np.int64)
    amplitudes = np.empty((frames,len(coeff)), np.complex128)
    accepted = moved = inner = nodes = cost = screened = 0
    filled = np.empty(len(s[0]), np.bool_)
    last = None
    previous_image = -1
    for step in range(len(outer)):
        if direct:
            if glob[step] >= 0:
                y = repl[glob[step]].copy()
            else:
                y = x.copy()
                y[slots[step]] = _empty_site(x,filled,empties[step])
                y.sort()
        else:
            idx = _pick(a,pick[step])
            sl = slice(boundaries[step],boundaries[step+1])
            # Preserve the 8/32 accepted-move residual/rebuild clocks across
            # segments. Never reuse an inverse after rejecting its endpoint,
            # changing image, changing theta or leaving this chain.
            length = sl.stop-sl.start
            if length<=24:
                cache = last if idx==previous_image else None
                result,last = _chain_segment(s,inverse[idx,x],slots[sl],empties[sl],glob[sl],repl,
                                logu[sl],length,0,1,1,False,balance[sl],global_filter,local_filter,cache,lazy)
                previous_image = idx
            else:
                # Long segments usually reach the rebuild interval anyway.
                # Do not retain a second pair of dense endpoint matrices.
                previous_image = -1
                last = None
                result = _chain(s,inverse[idx,x],slots[sl],empties[sl],glob[sl],repl,
                                logu[sl],length,0,1,1,False,balance[sl],global_filter,local_filter,lazy)
            inner += result[2]
            screened += result[10]
            y = np.sort(forward[idx,result[1]])
        if np.array_equal(y,x):
            accepted += 1
        else:
            cost += 1
            ly = _signed_image_logs(_root_logs(s, _pull(inverse,y), constant, table),y,gauge_mask)
            b, dy, sy, cy = _parts(ly, coeff, real)
            nodes += int(dy == 0)
            delta = cy-corr
            if direct and dy != 0:
                delta = 2*((sy-scale)+np.log(abs(dy))-np.log(abs(den)))
            if outer[step] < delta:
                x, logs, a, den, scale, corr = y, ly, b, dy, sy, cy
                accepted += 1
                moved += 1
            else:
                previous_image = -1
                last = None
        if step >= burn and (step+1-burn) % thin == 0:
            k = (step+1-burn)//thin - 1
            saved[k], amplitudes[k] = x, logs
    return saved, amplitudes, (accepted, moved, inner, nodes, cost, screened)


@jit
def _walk_identity(s,constant,start,logs,slots,empties,glob,repl,logu,balance,
                   boundaries,burn,thin,frames,global_filter,local_filter,lazy=False,table=None):
    """One-image identity projector: the outer correction is exactly one.

    Preserve the same proposal boundaries and sorting as the general
    projected walk, but continue the accepted raw inverse between all
    segments and evaluate signed amplitudes only at saved frames. The
    original accepted-move rebuild/residual clocks are retained.
    """
    _check_image_table(s,table)
    x = start.copy()
    saved = np.empty((frames,len(x)),np.int64)
    amplitudes = np.empty((frames,1),np.complex128)
    moved = inner = screened = 0
    last = None
    dirty = False
    for step in range(len(boundaries)-1):
        sl = slice(boundaries[step],boundaries[step+1])
        length = sl.stop-sl.start
        result,last = _chain_segment(s,x,slots[sl],empties[sl],glob[sl],repl,
                 logu[sl],length,0,1,1,False,balance[sl],global_filter,local_filter,last,lazy,table)
        inner += result[2]
        screened += result[10]
        y = result[1]
        if not np.array_equal(y,x):
            moved += 1
            dirty = True
        x = y
        if step >= burn and (step+1-burn)%thin == 0:
            k = (step+1-burn)//thin-1
            if dirty:
                logs = _root_logs(s,x.reshape(1,-1),constant,table)
                if not np.isfinite(logs[0]):
                    raise FloatingPointError('Raw sampler reached a node')
                dirty = False
            saved[k],amplitudes[k] = x,logs
    # The target/auxiliary ratio is exactly constant, hence all outer
    # proposals (including self-transitions) are accepted. None can land
    # on a node of the raw wavefunction.
    return saved,amplitudes,(len(boundaries)-1,moved,inner,0,moved,screened)


class ProjectedSampler:
    """All random choices are generated on the caller thread."""
    def __init__(self, trial, sector, seed, chains, micro=None, direct=False,
                 global_probability=.01, balanced_probability=0., raw_burn=0, correction_span=1):
        self.trial, self.sector, self.direct = trial, sector, direct
        self.micro = (trial.nf if micro is None else micro)
        self.chains = chains
        self.raw_burn = raw_burn
        if direct and correction_span != 1:
            raise ValueError('Direct MH requires one correction per hop')
        self.correction_span = correction_span
        if raw_burn<0:
            raise ValueError('Negative raw warmup')
        if chains < 1 or self.micro < 1 or not 0 <= global_probability < 1:
            raise ValueError('Invalid chain count, micro-steps or global proposal weight')
        if not 0 <= balanced_probability < 1-global_probability or (direct and balanced_probability):
            raise ValueError('Invalid balanced proposal weight or direct sampler')
        self.rng = np.random.default_rng(seed)
        self.global_probability = global_probability
        self.balanced_probability = balanced_probability
        self.occ = None
        self._endpoint = None

    def retain_endpoints(self, theta, pool, logs):
        """Reuse complete image logs from the accepted SR line search.

        Only the last chain frame is kept. A restart can recompute it
        without consuming any random numbers or changing the trajectory.
        """
        last = pool.index[-self.chains:]
        if (pool.sector is not self.sector or logs.shape!=pool.logs.shape or
                not np.array_equal(pool.occ[last],self.occ)):
            raise ValueError('Line search does not match the projected chain endpoints')
        self._endpoint = (self.trial,self.sector,theta.copy(),self.occ.copy(),logs[last])

    def _initialize(self, prep, theta):
        ns, nf = self.trial.g.Ns, self.trial.nf
        if self.occ is None:
            self.occ = np.stack([np.sort(self.rng.choice(ns,nf,replace=False))
                                 for i in range(self.chains)])
        cached,self._endpoint = self._endpoint,None
        if (cached is not None and cached[0] is self.trial and cached[1] is self.sector
                and np.array_equal(theta,cached[2]) and np.array_equal(self.occ,cached[3])):
            logs = cached[4]
        else:
            logs = image_logs(prep,self.sector,self.occ)
        # A proposed parameter update may annihilate a subset of the
        # previous states. Use the same node check in either path.
        for attempt in range(128):
            bad = np.flatnonzero(~np.isfinite(coherent_logs(logs,self.sector).real))
            if not len(bad):
                return logs
            for i in bad:
                self.occ[i] = np.sort(self.rng.choice(ns,nf,replace=False))
            logs[bad] = image_logs(prep,self.sector,self.occ[bad])
        raise ValueError('No nonzero projected starts. Check sector, TR phase or seed symmetry')

    def draw(self, theta, samples, burn, thin):
        if samples % self.chains or samples < self.chains or burn < 0 or thin < 1:
            raise ValueError('Use complete frames of chains, nonnegative burn and positive thin')
        if self.occ is None and self.raw_burn:
            # Fresh raw walkers are cheap even for a large group. Always
            # run projected thermalization afterwards. These draws never
            # enter the projected sample or any validation statistic.
            from unrestricted_ansatz import Metropolis
            seed = int(self.rng.integers(2**62))
            raw = Metropolis(self.trial,theta,seed,self.chains)
            self.occ = raw.draw(theta,self.chains,self.raw_burn-1,1)[0]
        prep = self.trial.prepare(theta)
        s, sec = parameters(prep), self.sector
        logs = self._initialize(prep,theta)
        frames = samples//self.chains
        steps = burn+frames*thin
        micro = 1 if self.direct else self.micro
        bounds, warm, stride = correction_schedule(burn,thin,frames,micro,self.correction_span)
        tests = len(bounds)-1
        rng = self.rng
        slots, empty, glob, repl, logu = proposals(rng,self.chains,steps*micro,
            self.trial.g.Ns,self.trial.nf,self.global_probability)
        identity = (not self.direct and not sec.real and len(sec.coeff)==1
                    and sec.coeff[0]!=0 and np.array_equal(sec.forward[0],np.arange(self.trial.g.Ns)))
        # Share the fixed-theta orbital table with raw full proposals.
        # Keep the existing projected inner-chain path (no table there).
        visits=(samples+len(repl) if identity else
                (tests*self.chains*len(sec.coeff) if len(sec.coeff)>1 else 0))
        table=image_table(s,visits)
        bal = balance_choices(rng,slots.shape,self.balanced_probability,self.global_probability)
        pick = rng.random((self.chains,tests))
        outer = np.log(rng.random((self.chains,tests)))
        def run(i):
            if identity:
                return _walk_identity(s,prep.jconstant,self.occ[i],logs[i],slots[i],empty[i],glob[i],repl,
                         logu[i],bal[i],bounds,warm,stride,frames,
                         getattr(self.trial,'global_filter',False),getattr(self.trial,'local_filter',False),
                         getattr(self.trial,'pf_lazy_moves',self.trial.nf>=40),table)
            return _walk(s,prep.jconstant,sec.inverse,sec.forward,sec.coeff,sec.real,
                         self.occ[i],logs[i],slots[i],empty[i],glob[i],repl,
                         logu[i],bal[i],pick[i],outer[i],bounds,warm,stride,frames,
                         self.direct,getattr(self.trial,'global_filter',False),
                         getattr(self.trial,'local_filter',False),getattr(sec,'gauge_mask',None),
                         getattr(self.trial,'pf_lazy_moves',self.trial.nf>=40),table)
        results = _map(run,list(range(self.chains)),self.trial.pf_threads)
        occ = np.stack([v[0] for v in results],axis=1).reshape(samples,-1)
        self.occ = occ[-self.chains:].copy()
        images = np.stack([v[1] for v in results],axis=1).reshape(samples,-1)
        acc, moved, inner, nodes, cost, screened = np.sum([v[2] for v in results],axis=0).tolist()
        total = self.chains*tests
        attempts = self.chains*steps*micro
        stats = dict(raw_hops=attempts,correction_span=self.correction_span,
                     outer_steps=total,local_screened=screened,acceptance=acc/total, moved=moved/total,
                     raw_identity_fast=identity,
                     proposed_nodes=nodes, projected_endpoints=cost,
                     inner_acceptance=None if self.direct else inner/attempts)
        return occ, images, stats
