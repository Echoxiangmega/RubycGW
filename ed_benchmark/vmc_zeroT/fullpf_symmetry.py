"""Exact physical symmetry projectors for the unrestricted Ruby Pfaffian.

Maps act on creation operators. Evaluating a transformed amplitude means
pulling occupied sites back WITHOUT sorting. Pfaffian antisymmetry then
incorporates the complete Fock sign. No variational parameters are tied.
"""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np

# lg_* labels refer to the actual ordinary little group at the selected q.
# Legacy c3/A1/etc remain explicit fixed-sector choices.
LG_POINTS = ('lg_A1','lg_A2','lg_B1','lg_B2','lg_E1','lg_E2') + tuple(f'lg_m{i}' for i in range(6))
POINTS = ('none', 'c3', 'c3+', 'c3-', 'A1', 'A2', 'E') + LG_POINTS + tuple('sg_'+p[3:] for p in LG_POINTS)


def momentum_vector(g, label):
    """Primitive reciprocal coordinates, positive phase in the Bloch wave."""
    if label.lower() == 'off':
        return None
    aliases = {'gamma': '0,0', 'k': '1/3,1/3', 'kp': '2/3,2/3',
               "k'": '2/3,2/3', 'm': '1/2,0'}
    fields = aliases.get(label.lower(), label).split(',')
    if len(fields) != 2:
        raise ValueError('momentum must be off, gamma, K, Kp, M, or q1,q2')
    q = np.array([float(Fraction(x.strip())) for x in fields]) % 1
    winding = g.M.T @ q
    if not np.allclose(winding, np.rint(winding), rtol=0, atol=1.e-9):
        raise ValueError(f'Momentum {label} is incompatible with torus {g.M.tolist()}')
    return np.linalg.solve(g.M.T, np.rint(winding)) % 1


def _map_key(g):
    """A geometry can be reused for many momenta and Hamiltonians."""
    return (g.Ns, np.asarray(g.M).tobytes(), np.asarray(g.reps).tobytes(),
            getattr(g.translate, '__func__', g.translate))


def translations(g):
    """Generate finite translations once per torus, never cache a wavefunction."""
    key = _map_key(g)
    cache = getattr(g, '_fullpf_translations', None)
    if cache is None or cache[0] != key:
        shifts = np.ascontiguousarray([g.translate(dr) for dr in g.reps], dtype=np.int64)
        if shifts.shape != (len(g.reps),g.Ns):
            raise ValueError('Invalid translations on this torus')
        shifts.flags.writeable = False
        g._fullpf_translations = key,shifts
    return g._fullpf_translations[1]


def _model_key(g):
    # Include the multiplicity of parallel bonds and the interaction label.
    return g.Ns,tuple((e.i,e.j,e.kind,g.t[e.kind]) for e in g.edges)


def _check_actions(g, shifts, points):
    """Validate each distinct generator once for the actual bond list."""
    key = _model_key(g)
    cache = getattr(g,'_fullpf_action_checks',None)
    if cache is None or cache[0] != key:
        edge = np.zeros((g.Ns,g.Ns,2))
        for i,j,kind,t in key[1]:
            edge[i,j] += (t,kind=='t')
        edge += edge.transpose(1,0,2).copy()
        cache = g._fullpf_action_checks = (key,edge,set())
    _,edge,checked = cache
    for group in (shifts,points):
        for p in group:
            signature = np.asarray(p,dtype=np.int64).tobytes()
            if signature in checked:
                continue
            if (not np.array_equal(np.sort(p),np.arange(g.Ns)) or
                    not np.array_equal(edge[p][:,p],edge)):
                raise ValueError('Operation does not preserve the Hamiltonian')
            checked.add(signature)


def _little_group(g, q):
    """Return rotations and optional reflection of the actual little group.

    Conjugate finite translations using permutations, not geometric labels:
    this also handles the chosen rotation origin and non-square torus.
    """
    e = np.arange(g.Ns)
    stamp = _map_key(g),_model_key(g)
    if getattr(g,'_fullpf_little_group_stamp',None) != stamp:
        pm=g.point_maps()
        shifts=translations(g)
        lookup={tuple(p):i for i,p in enumerate(shifts)}
        maps=[p for p in [pm.get(f'C{n}') for n in (6,3,2)]+list(pm['mirrors'].values()) if p is not None]
        conjugations={}
        for p in maps:
            pinv=np.argsort(p)
            conjugations[tuple(p)]=np.array([lookup.get(tuple(p[s[pinv]]),-1) for s in shifts])
        g._fullpf_little_group_cache=(pm,conjugations,{})
        g._fullpf_little_group_stamp=stamp
    pm,conjugations,cache=g._fullpf_little_group_cache
    key=None if q is None else tuple(np.round(np.asarray(q)%1,10))
    if key in cache:
        return cache[key]
    weights=np.ones(len(g.reps),complex) if q is None else np.exp(2j*np.pi*(np.asarray(g.reps)@q))
    def compatible(p):
        if p is None:
            return False
        ix=conjugations[tuple(p)]
        return np.all(ix>=0) and np.max(abs(weights[ix]-weights))<1e-9
    rotations = [e]
    for n in (6,3,2):
        r=pm.get(f'C{n}')
        if compatible(r):
            powers=[e]
            for _ in range(n-1): powers.append(r[powers[-1]])
            if np.array_equal(r[powers[-1]],e) and len({tuple(x) for x in powers})==n:
                rotations=powers
                break
    mirrors=[p for _,p in sorted(pm['mirrors'].items(),key=lambda x:int(x[0])) if compatible(p)]
    mirror=mirrors[0] if mirrors else None
    if mirror is not None:
        if not np.array_equal(mirror[mirror],e) or (len(rotations)>1 and not np.array_equal(mirror[rotations[1][mirror]],rotations[-1])):
            raise ValueError('Unsupported non-dihedral ordinary little group')
        if {tuple(r[mirror]) for r in rotations}!={tuple(m) for m in mirrors}:
            raise ValueError('Incomplete ordinary little-group reflections')
    cache[key]=(np.stack(rotations),mirror)
    return cache[key]


def little_irreps(g, q):
    """Complete central irreps of the validated cyclic/dihedral little group."""
    rot, mirror = _little_group(g,q)
    n=len(rot)
    if mirror is None:
        return ['none'] if n==1 else [f'lg_m{i}' for i in range(n)]
    return ['lg_A1','lg_A2'] + (['lg_B1','lg_B2'] if n%2==0 else []) + [f'lg_E{i}' for i in range(1,(n+1)//2)]


def _little_points(g, q, name):
    rot, mirror = _little_group(g,q)
    n=len(rot)
    if name not in little_irreps(g,q):
        raise ValueError(f'{name} is not an irrep of the actual little group')
    k=np.arange(n)
    if name.startswith('lg_m'):
        m=int(name[4:])
        return rot, np.exp(-2j*np.pi*m*k/n)/n
    if name.startswith('lg_E'):
        m=int(name[4:])
        # d=2 central character projector; reflection characters vanish.
        return rot, 2*np.cos(2*np.pi*m*k/n)/n
    m=0 if name[3]=='A' else n//2
    sign=1 if name[-1]=='1' else -1
    chars=np.exp(-2j*np.pi*m*k/n).real/(2*n)
    return np.vstack([rot,rot[:,mirror]]), np.r_[chars,sign*chars]


def _points(g, name, q=None):
    e = np.arange(g.Ns)
    if name == 'none':
        return e[None], np.ones(1, complex)
    if name not in POINTS:
        raise ValueError('Unknown point irrep')
    if name in LG_POINTS:
        return _little_points(g,q,name)
    point = g.point_maps()
    r = point.get('C3')
    if r is None or not np.array_equal(r[r[r]], e):
        raise ValueError('C3 is not an ordinary symmetry of this torus')
    rot = np.stack([e, r, r[r]])
    if name.startswith('c3'):
        # r eigenvalue exp(+2 pi i m/3).
        m = {'c3': 0, 'c3+': 1, 'c3-': -1}[name]
        return rot, np.exp(-2j*np.pi*m*np.arange(3)/3)/3
    # Select the same C3v subgroup when t1=t2 enlarges the ordinary group.
    mirror = point['mirrors'].get('0')
    if (mirror is None or not np.array_equal(mirror[mirror], e)
            or not np.array_equal(mirror[r[mirror]], r[r])):
        raise ValueError('C3v is not an ordinary symmetry of this torus')
    if name == 'E':
        # Central projector, d=2. All three reflection characters vanish.
        return rot, np.array([2., -1., -1.], complex)/3
    maps = np.vstack([rot, rot[:, mirror]])
    weights = np.ones(6, complex)/6
    if name == 'A2':
        weights[3:] *= -1
    return maps, weights


@dataclass(frozen=True)
class Sector:
    forward: np.ndarray
    inverse: np.ndarray
    coeff: np.ndarray
    real: bool
    q: object
    point: str
    angle: float

    def description(self):
        return dict(q=None if self.q is None else self.q.tolist(),
                    point=self.point, time_reversal=self.real, phase=self.angle,
                    images=len(self.coeff))

    @property
    def one_dimensional(self):
        return self.point != 'E' and not self.point.startswith('lg_E')


def projectors(g, momentum='gamma', point='none', tr=False, angle=0., nf=None):
    """Build P_q P_point. Reject point operations outside the little group."""
    if point.startswith('sg_'):
        if nf is None:nf=getattr(g,'_vmc_particle_number',None)
        if nf is None:raise ValueError('Gauge-compensated projector requires fixed even particle number')
        from fullpf_gauge_symmetry import gauge_projectors
        return gauge_projectors(g,momentum,point,nf,tr,angle)
    q = momentum_vector(g, momentum)
    points, pc = _points(g, point, q)
    if not np.isfinite(angle) or (angle and not tr):
        raise ValueError('A finite phase shift is only used with time reversal')
    if q is None:
        shifts = np.arange(g.Ns)[None]
        tc = np.ones(1, complex)
    else:
        shifts = translations(g)
        tc = np.exp(2j*np.pi*(np.asarray(g.reps) @ q))/len(shifts)
        # Check actual permutations, including any translation of the origin.
        lookup = {tuple(p): c for p, c in zip(shifts, tc)}
        for p in points[1:]:
            pinv = np.argsort(p)
            for s, w in zip(shifts, tc):
                if abs(lookup.get(tuple(p[s[pinv]]), 0) - w) > 1.e-11:
                    raise ValueError(f'{point} is not in the little group of {momentum}')
    maps = np.ascontiguousarray(shifts[:, points].reshape(-1, g.Ns), dtype=np.int64)
    if len({p.tobytes() for p in maps}) != len(maps):
        raise ValueError('Duplicate finite space-group actions')
    # A permutation must preserve both the hopping and the interaction.
    _check_actions(g,shifts,points)
    c = np.outer(tc, pc).ravel()
    if tr:
        if np.max(abs(c.imag)) > 1.e-12:
            raise ValueError('Time reversal exchanges conjugate sectors. Choose a real irrep at self-inverse momentum')
        c = c.real * np.exp(1j*angle)
    return Sector(maps, np.argsort(maps, axis=1), c, tr, q, point, angle)
