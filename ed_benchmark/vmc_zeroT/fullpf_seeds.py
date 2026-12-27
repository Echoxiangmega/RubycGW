"""Stratified starts on the *physical* torus. No parameter tying after seeding."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

# Diagnostics are also imported by standalone analysis commands that never
# load the training driver. Resolve native_ed and research relative to source.
_root = Path(__file__).resolve().parents[2]
for _folder in (_root/'ed_benchmark/native_ed',_root/'research'):
    if str(_folder) not in sys.path:
        sys.path.insert(0,str(_folder))
from geometry import BONDS, RubyPBC
from benchmark_observables import ruby_star_formfactor
from quarter_sdw_vmc import W, local_fields
from vmc_ansatz import one_body_seed_hamiltonian

AB = ((0, 0), (0, 1), (-1, 0))
NNN = ((1, 0), (0, 1), (-1, -1))
K = (1/3, 1/3)
KP = (2/3, 2/3)
M = ((.5, 0.), (0., .5), (.5, .5))
# The index is stable when jobs are split or additional seeds are requested.
PLAN = (('CO', K), ('LC', KP), ('CDW', K),
        *(('CO', q) for q in M), *(('LC', q) for q in M),
        ('two_ph', (0., 0.)), ('one_ph', K), ('one_ph', KP),
        ('pair_E', (0., 0.)), ('pair_E', K), ('pair_E', KP), ('pair_E', M[0]),
        ('pair_all', (0., 0.)), ('pair_nnn', None), ('normal_noise', None),
        ('pair_noise', None))


def periodic_star(g):
    """Repeat the Hex18 star wherever compatible, including primitive 6x6."""
    if not np.allclose(g.M.T@K, np.rint(g.M.T@K)):
        return None
    ref = RubyPBC('ring3', **g.t)
    star = ruby_star_formfactor(ref).reshape(3, 12)
    return np.concatenate([star[ref.reduce(r)[0]] for r in g.reps])


@lru_cache(maxsize=8)
def spectrum(g):
    """Primitive Bloch eigenvectors in real space. No twist or folded mesh."""
    q = np.asarray(g.permitted_momenta())
    # Recover exact fractions after RubyPBC's decimal deduplication.
    q = np.rint(q*g.num_cells)/g.num_cells
    phase = np.exp(2j*np.pi*(np.asarray(g.reps)@q.T))/np.sqrt(len(q))
    h = np.zeros((len(q), 6, 6), complex)
    for i, j, dx, dy, label in BONDS:
        v = g.t[label]*np.exp(2j*np.pi*(q@np.array([dx, dy])))
        h[:, i, j] += v
        h[:, j, i] += v.conj()
    e, u = np.linalg.eigh(h)
    psi = np.einsum('rk,kab->rakb', phase, u).reshape(g.Ns, g.Ns)
    return q, e, u, psi


def _key(q, nc):
    return tuple(np.rint(np.array(q)*nc).astype(int) % nc)


def _choose(q, target, rng):
    if target is not None:
        for k in q:
            if np.allclose(k, target, rtol=0., atol=1.e-10):
                return k
    finite = q[np.any(q != 0., axis=1)]
    return finite[rng.integers(len(finite))] if len(finite) else np.zeros(2)


def shell_occupations(q, e, nf, index=0, sector='auto'):
    """Count distinct Bloch *occupation vectors* without listing determinants.

    Each k with g degenerate levels contributes choices 0..g, each once.
    The dynamic program counts suffixes by (population, total crystal
    momentum). Explicit sectors use exact, repeat-free unranking.
    """
    nc = len(q)
    eps = e.ravel()
    order = np.argsort(eps,kind='stable')
    cut = eps[order[nf-1]]
    tol = 1.e-11*max(1.,np.max(abs(eps)))
    lower = np.flatnonzero(eps < cut-tol)
    at = np.flatnonzero(abs(eps-cut) <= tol)
    need = nf-len(lower)
    capacity = np.bincount(at//6,minlength=nc)
    groups = np.flatnonzero(capacity)
    # Equivalently count unoccupied shell levels when the shell is nearly full.
    holes = need > len(at)-need
    count = len(at)-need if holes else need
    base = np.bincount(lower//6,minlength=nc) + (capacity if holes else 0)
    step = -1 if holes else 1
    base_k = _key(base@q,nc)
    shifts = [tuple(map(int,_key(step*q[k],nc))) for k in groups]
    dp = [None]*(len(groups)+1)
    dp[-1] = {(0,0,0):1}
    for pos in range(len(groups)-1,-1,-1):
        k = groups[pos]
        target = {}
        a,b = shifts[pos]
        for (n,u,v),ways in dp[pos+1].items():
            for r in range(min(capacity[k],count-n)+1):
                key = n+r,(u+r*a)%nc,(v+r*b)%nc
                target[key] = target.get(key,0)+ways
        dp[pos] = target
    options = {(int((base_k[0]+u)%nc),int((base_k[1]+v)%nc)):ways
               for (n,u,v),ways in dp[0].items() if n == count}
    targets = {'gamma':(0.,0.),'k':K,'kprime':KP}
    def number(vec):
        key = _key(vec,nc)
        return options.get(key,0) if np.allclose(np.asarray(key)/nc,vec) else 0
    info = {name:number(vec) for name,vec in targets.items()}
    info['any'] = sum(options.values())
    if sector == 'auto':
        return _anchor(q,e,nf,index),info
    if sector not in info or index<0 or index>=info[sector]:
        raise ValueError(f'No shell index {index} in sector {sector}, occupation counts {info}')
    if sector == 'any':
        for chosen, ways in sorted(options.items()):
            if index < ways:
                break
            index -= ways
    else:
        chosen = _key(targets[sector],nc)
    u,v = (np.asarray(chosen)-base_k)%nc
    left = count
    result = base.copy()
    for pos, k in enumerate(groups):
        a,b = shifts[pos]
        cap = min(left,capacity[k])
        for r in range(cap+1) if holes else range(cap,-1,-1):
            nxt = left-r,(u-r*a)%nc,(v-r*b)%nc
            ways = dp[pos+1].get(nxt,0)
            if index < ways:
                result[k] += step*r
                left,u,v = nxt
                break
            index -= ways
    if left or u or v or result.sum()!=nf:
        raise RuntimeError('Shell unranking failed')
    mask = np.arange(6)[None,:] < result[:,None]
    occupied = order[mask.ravel()[order]]
    return occupied,info


def _anchor(q, e, nf, shell_index):
    # Reproducible tie-breaking across all competing Gamma fields.
    order = np.argsort(np.round(e.ravel(), 11), kind='stable')
    cut = e.ravel()[order[nf-1]]
    tol = 1.e-11*max(1.,np.max(abs(e)))
    levels = np.flatnonzero(abs(e.ravel()[order]-cut) <= tol)
    if levels[-1] >= nf:
        if shell_index:
            # Shuffle momentum labels, then occupy the lowest bands at each k.
            shuffled = np.random.default_rng(shell_index).permutation(order[levels])
            order[levels] = shuffled
            counts = np.bincount(order[:nf]//6, minlength=len(e))
            return np.concatenate([6*i+np.arange(n) for i,n in enumerate(counts)])
        # At the default open shell, prefer total Gamma if reachable without
        # promoting a particle. Dynamic programming on integer quotient keys
        # avoids a combinatorial list of degenerate determinants.
        lower = order[:levels[0]]
        need = nf-len(lower)
        nc = len(q)
        wanted = _key(-q[lower//6].sum(0), nc)
        paths = [{(0,0): ()}]+[{} for _ in range(need)]
        for idx in order[levels]:
            k = _key(q[idx//6], nc)
            for n in range(need, 0, -1):
                for prev, chosen in paths[n-1].items():
                    point = ((prev[0]+k[0])%nc, (prev[1]+k[1])%nc)
                    paths[n].setdefault(point, chosen+(idx,))
            if wanted in paths[need]:
                return np.r_[lower, np.asarray(paths[need][wanted], int)]
    return order[:nf].copy()


def _excite(q, e, occupied, transfer, two, rng):
    """Pick low-cost 1p1h transfers or momentum-conserving 2p2h starts."""
    from itertools import combinations
    eps = e.ravel()
    filled = np.zeros(len(eps), bool)
    filled[occupied] = True
    holes = np.flatnonzero(filled)[np.argsort(-eps[filled])]
    parts = np.flatnonzero(~filled)[np.argsort(eps[~filled])]
    if two:
        # Restrict the search, never the training space. A matching transfer
        # always exists when two distinct k groups on both sides can match.
        left = combinations(holes[:32], 2)
        right = combinations(parts[:32], 2)
    else:
        left, right = ((i,) for i in holes), ((i,) for i in parts)
    candidates = []
    by_q = {}
    for target in right:
        ids = np.asarray(target)
        by_q.setdefault(_key(q[ids//6].sum(0), len(q)), []).append(ids)
    for src in left:
        ids = np.asarray(src)
        key = _key(q[ids//6].sum(0)+transfer, len(q))
        for dest in by_q.get(key, []):
            if np.array_equal(np.sort(ids//6), np.sort(dest//6)):
                continue
            candidates.append((eps[dest].sum()-eps[ids].sum(), ids, dest))
    if not candidates:
        raise ValueError('No distinct shell transfer for this torus/filling')
    candidates.sort(key=lambda item: item[0])
    cost, removed, added = candidates[rng.integers(min(6, len(candidates)))]
    return np.r_[occupied[~np.isin(occupied, removed)], added], dict(
        holes_k_band=np.column_stack(divmod(removed, 6)), particles_k_band=np.column_stack(divmod(added, 6)),
        bare_excitation_energy=float(cost))


def _field(g, label, q, strength, rng):
    h = np.zeros((g.Ns, g.Ns), complex)
    phase = 2*np.pi*(np.asarray(g.reps)@q)
    # At an M point a sine field vanishes identically.
    offset = 0. if np.allclose(2*q, np.rint(2*q)) else rng.uniform(0., 2*np.pi)
    amp = strength*np.cos(phase+offset)*rng.choice([-1., 1.])
    sign = rng.choice([-1., 1.])
    if label == 'LC':
        for loop in (lp for lp in g.cycles() if len(lp) == 3):
            v = amp[loop[0]//6]*(1. if loop[0] % 6 < 3 else sign)
            for i, j in zip(loop, loop[1:]+loop[:1]):
                h[i,j] += 1j*v
                h[j,i] -= 1j*v
    else:
        if label == 'CO':
            axis = rng.uniform(0., 2*np.pi)
            pattern = np.cos(axis+2*np.pi*np.arange(3)/3.)
        else:
            pattern = np.ones(3)
        h.flat[::g.Ns+1] = (amp[:, None]*np.r_[pattern, sign*pattern]).ravel()
    return h, sign


def mixed_pair(g, q, rng, kind):
    """Independent 2x2 (E) or 3x3 (E+s) tensors per oriented bond."""
    w = W if kind != 'pair_all' else np.column_stack((W, np.ones(3)/np.sqrt(3)))
    d = np.zeros((g.Ns, g.Ns), complex)
    bonds = [(0, 3, dr) for dr in AB] if kind != 'pair_nnn' else [
        (sub, sub, dr) for sub in (0, 3) for dr in NNN]
    for a, b, dr in bonds:
        z = rng.standard_normal((2, w.shape[1], w.shape[1]))
        local = w@(z[0]+1j*z[1])@w.T
        for c, r in enumerate(g.reps):
            dest = g.reduce(tuple(np.asarray(r)+dr))[0]
            i = slice(6*c+a, 6*c+a+3)
            j = slice(6*dest+b, 6*dest+b+3)
            d[i,j] += np.exp(2j*np.pi*np.dot(q, r))*local
    return d-d.T


def _determinant(u):
    return u[:, ::2]@u[:, 1::2].T-u[:, 1::2]@u[:, ::2].T


def _matched_basis(g, trial, psi, ref_counts, label, strength):
    """Rotate occupied Bloch subspaces while preserving each n(k)."""
    if label.startswith('lc'):
        h = one_body_seed_hamiltonian(g, label, strength, trial.star)
    else:
        pattern = np.array([1., -.5, -.5])
        sign = 1 if label.endswith('even') else -1
        h = one_body_seed_hamiltonian(g, 'normal', 0., trial.star)
        h.flat[::g.Ns+1] += strength*np.tile(np.r_[pattern, sign*pattern], len(ref_counts))
    blocks = []
    for k, count in enumerate(ref_counts):
        if count:
            basis = psi[:, 6*k:6*k+6]
            _, vecs = np.linalg.eigh(basis.conj().T@(h@basis))
            blocks.append(basis@vecs[:, :count])
    return np.column_stack(blocks)


def stratified(trial, seed, amplitude, jitter, rng_seed, shell_index=0, window=.15):
    """Return full packed F and a diagnostic for the pre-jitter determinant."""
    from periodic72_ansatz import RANDOM_PATTERN
    from ruby_did_vmc import pairing_source
    g, nf = trial.g, trial.nf
    rng = np.random.default_rng(rng_seed)
    q, e, _, psi = spectrum(g)
    sector = getattr(trial, 'shell_sector', 'auto')
    occupied, options = shell_occupations(q, e, nf, shell_index, sector)
    ref_counts = np.bincount(occupied//6, minlength=len(q))
    q0 = np.zeros(2)
    metadata = dict(seed=seed, shell_sector=sector, shell_occupation_counts=options,
                    shell_index=shell_index, k_primitive=q, bare_energies=e,
                    reference_n_k=ref_counts, reference_total_k=np.asarray(
                        _key(ref_counts@q, len(q)))/len(q),
                    momentum_constraint='none', diagnostic_stage='Slater component before jitter and pairing')
    match = RANDOM_PATTERN.fullmatch(seed)
    strength = amplitude
    label = seed
    if match:
        index = int(match[1])
        label, requested = PLAN[index % len(PLAN)]
        cycle = index // len(PLAN)
        if index % len(PLAN) == 15:
            requested = M[cycle % 3]
        elif cycle and label in ('CO','CDW','LC','pair_E'):
            requested = None
        q0 = _choose(q, requested, rng)
        if label in ('normal_noise', 'pair_noise'):
            strength = trial.random_amplitude
        else:
            strength = trial.random_amplitude * np.exp(rng.uniform(np.log(.08), np.log(.7)))
        metadata.update(requested_q=requested, realized_q=q0 if label not in ('normal_noise','pair_noise') else None,
                        q_substituted=requested is not None and not np.allclose(requested, q0))
    source = None
    u = psi[:, occupied].copy()
    if label in ('fs_gamma','fs_k','fs_kprime','fs_neutral'):
        requested = {'fs_gamma':(0.,0.),'fs_k':K,'fs_kprime':KP,'fs_neutral':None}[label]
        if requested is not None:
            if not np.allclose(g.M.T@requested, np.rint(g.M.T@requested)):
                raise ValueError('Requested total momentum is absent from this torus')
            q0 = np.array(requested)
        label = 'two_ph' if requested is None else 'one_ph'
    if label in ('one_ph', 'two_ph'):
        reference = metadata['reference_total_k']
        target = q0 if label == 'one_ph' else reference
        transfer = np.asarray(_key(target-reference,len(q)))/len(q)
        metadata.update(target_total_k=target, transfer=transfer, realized_q=transfer)
        try:
            occupied, excitation = _excite(q, e, occupied, transfer, not np.any(transfer), rng)
            if not np.any(transfer):
                label = 'two_ph'
            metadata.update(excitation)
            u = psi[:, occupied].copy()
        except ValueError as error:
            if seed.startswith('fs_'):
                raise
            label = 'normal_noise'
            metadata.update(fallback=str(error), realized_q=None)
    gamma_fields = ('lc_same','lc_opposite','ps_co_even','ps_co_odd')
    explicit = dict(zip(('pair_e_gamma','pair_e_k','pair_e_kprime','pair_e_m1','pair_e_m2','pair_e_m3'),
                        ((0.,0.),K,KP,*M)))
    if label in explicit:
        q0 = np.array(explicit[label])
        if not np.allclose(g.M.T@q0,np.rint(g.M.T@q0)):
            raise ValueError('Requested pair momentum is absent from this torus')
        metadata.update(requested_q=q0,realized_q=q0,q_substituted=False)
        label = 'pair_E'
    if label.startswith('pf_') or label in ('pair_E','pair_all','pair_nnn'):
        bg = getattr(trial,'pair_background','normal')
        metadata.update(pair_background=bg,background_strength=0. if bg=='normal' else amplitude,
                        realized_q=q0)
        if bg!='normal':
            if bg not in gamma_fields:
                raise ValueError(f'Unknown pairing background: {bg}')
            u = _matched_basis(g,trial,psi,ref_counts,bg,amplitude)
    if label in gamma_fields:
        u = _matched_basis(g,trial,psi,ref_counts,label,strength)
    elif label in ('CO', 'CDW', 'LC', 'sd', 'isd', 'sdw'):
        h = one_body_seed_hamiltonian(g, 'normal', 0., trial.star)
        if label == 'sdw':
            if np.any(g.M % 2):
                raise ValueError('sdw requires all three M points. Omit it from --seeds on this torus')
            h += local_fields(g, strength, strength, 'tetra', 1)
        elif label in ('sd','isd'):
            star = periodic_star(g)
            if star is None:
                raise ValueError('sd/isd require K. Omit them from --seeds on this torus')
            h = one_body_seed_hamiltonian(g, label, strength, star)
        else:
            field, sign = _field(g, label, q0, strength, rng)
            metadata['ab_sign'] = float(sign)
            h += field
        u = np.linalg.eigh(h)[1][:, :nf]
    elif label.startswith('pf_'):
        form = {'pf_s':'s', 'pf_dplus':'d+', 'pf_dminus':'d-', 'pf_dxy':'dxy',
                'pf_dx2y2':'dx2y2', 'pf_f_ab':'f_ab', 'pf_f_nnn':'f_nnn'}[label]
        source = pairing_source(g, 1., form).conj()
    elif label in ('pair_E','pair_all','pair_nnn'):
        source = mixed_pair(g, q0, rng, label)
    elif label in ('normal_noise','random_normal','random','pair_noise','random_pair'):
        z = rng.standard_normal((2, g.Ns, nf))
        u = np.linalg.qr(u+strength*(z[0]+1j*z[1])/np.sqrt(2*g.Ns))[0]
        if label in ('pair_noise','random_pair'):
            z = rng.standard_normal((2, g.Ns, g.Ns))
            v = np.eye(g.Ns)-u@u.conj().T
            z = z[0]+1j*z[1]
            source = v@(z-z.T)@v.T
    elif label not in ('normal','one_ph','two_ph'):
        raise ValueError(f'Unknown stratified seed {seed!r}')
    # Exact Wick reference for this uncorrelated determinant only. This also
    # separates a shell promotion cost from interaction energy at a chosen V.
    density = np.sum(abs(u)**2,axis=1)
    i,j = trial.edge_i,trial.edge_j
    rho = np.einsum('ij,ij->i',u[i].conj(),u[j])
    tri = np.array([edge.kind=='t' for edge in g.edges])
    wick = (density[i]*density[j]-abs(rho)**2)[tri]
    metadata.update(determinant_kinetic=float(2*trial.edge_t@rho.real),
                    determinant_interaction_per_V=float(wick.sum()))
    projected = psi.conj().T@u
    counts = np.sum(abs(projected.reshape(len(q),6,nf))**2, axis=(1,2))
    # Test translation invariance of the occupied projector, not just integer
    # block traces (an integer trace need not imply an invariant subspace).
    proj = projected@projected.conj().T
    mask = np.arange(g.Ns)[:,None]//6 != np.arange(g.Ns)[None,:]//6
    leak = np.linalg.norm(proj[mask])/np.sqrt(nf)
    momentum = np.asarray(_key(counts@q, len(q)))/len(q) if leak < 1.e-8 else None
    if 'bare_excitation_energy' in metadata:
        if momentum is None or not np.allclose(momentum, metadata['target_total_k']):
            raise RuntimeError('Incorrect particle-hole seed momentum')
    metadata.update(family=label, strength=strength, n_k=counts, determinant_total_k=momentum,
                    bare_band_weights=(abs(projected)**2).sum(1).reshape(len(q),6),
                    k_mixing=leak, matched_shell=bool(leak < 1.e-8 and np.allclose(counts,ref_counts)),
                    pairing_window=window, unrestricted_f_complex_elements=trial.norb)
    f = _determinant(u)
    if source is not None:
        # Smooth two-leg filter in the full six-band basis. Retain both FS
        # sheets and interband terms, with a nonzero tail outside the window.
        if window > 0 and label != 'pair_noise':
            lo, hi = np.sort(e.ravel())[nf-1:nf+1]
            weights = 1/np.sqrt(1+((e.ravel()-.5*(lo+hi))/window)**2)
            filt = (psi*weights)@psi.conj().T
            source = filt@source@filt.T
        size = np.linalg.norm(source)
        if size < 1.e-11:
            raise ValueError(f'Pair source {label} vanishes on this torus')
        source *= np.sqrt(nf)/size
        v = np.eye(g.Ns)-u@u.conj().T
        metadata['virtual_pair_norm'] = float(np.linalg.norm(v@source@v.T))
        f += strength*source
    if jitter:
        z = rng.standard_normal((2, g.Ns, g.Ns))
        z = z[0]+1j*z[1]
        f += jitter*(z-z.T)/np.sqrt(2*g.Ns)
    return trial.pack(.5*(f-f.T)), metadata
