"""Exact physical symmetry projectors for the unrestricted Ruby Pfaffian.

Maps act on creation operators. Evaluating a transformed amplitude means
pulling occupied sites back WITHOUT sorting. Pfaffian antisymmetry then
incorporates the complete Fock sign. No variational parameters are tied.
"""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np

POINTS = ('none', 'c3', 'c3+', 'c3-', 'A1', 'A2', 'E')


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


def _points(g, name):
    e = np.arange(g.Ns)
    if name == 'none':
        return e[None], np.ones(1, complex)
    if name not in POINTS:
        raise ValueError('Unknown point irrep')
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
        return self.point != 'E'


def projectors(g, momentum='gamma', point='none', tr=False, angle=0.):
    """Build P_q P_point. Reject point operations outside the little group."""
    q = momentum_vector(g, momentum)
    points, pc = _points(g, point)
    if not np.isfinite(angle) or (angle and not tr):
        raise ValueError('A finite phase shift is only used with time reversal')
    if q is None:
        shifts = np.arange(g.Ns)[None]
        tc = np.ones(1, complex)
    else:
        shifts = np.stack([g.translate(dr) for dr in g.reps]).astype(np.int64)
        tc = np.exp(2j*np.pi*(np.asarray(g.reps) @ q))/len(shifts)
        # Check actual permutations, including any translation of the origin.
        lookup = {tuple(p): c for p, c in zip(shifts, tc)}
        for p in points[1:]:
            pinv = np.argsort(p)
            for s, w in zip(shifts, tc):
                if abs(lookup.get(tuple(p[s[pinv]]), 0) - w) > 1.e-11:
                    raise ValueError(f'{point} is not in the little group of {momentum}')
    maps = np.ascontiguousarray(shifts[:, points].reshape(-1, g.Ns), dtype=np.int64)
    if len(np.unique(maps, axis=0)) != len(maps):
        raise ValueError('Duplicate finite space-group actions')
    # A permutation must preserve both the hopping and the interaction.
    edge = np.zeros((g.Ns, g.Ns, 2))
    for e in g.edges:
        edge[e.i, e.j] += (g.t[e.kind], e.kind == 't')
    edge += edge.transpose(1, 0, 2).copy()
    for p in np.vstack([shifts, points]):
        if (not np.array_equal(np.sort(p), np.arange(g.Ns)) or
                not np.array_equal(edge[p][:, p], edge)):
            raise ValueError('Operation does not preserve the Hamiltonian')
    c = np.outer(tc, pc).ravel()
    if tr:
        if np.max(abs(c.imag)) > 1.e-12:
            raise ValueError('Time reversal exchanges conjugate sectors. Choose a real irrep at self-inverse momentum')
        c = c.real * np.exp(1j*angle)
    return Sector(maps, np.argsort(maps, axis=1), c, tr, q, point, angle)
