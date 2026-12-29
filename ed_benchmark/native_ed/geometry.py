"""Ruby ED geometry, PBC, elementary loops, and verified space-group maps.

Conventions: H0=sum t_ij c^dag_i c_j+h.c. (positive t); U(1) spinless;
interactions V only on red intra-triangle bonds. All orbitals are zero-based.
"""
from dataclasses import dataclass
from itertools import combinations
import math
import numpy as np

SQ3 = math.sqrt(3)
A = np.array([[-(1+SQ3)/2, -(1+SQ3)/2],
              [-(3+SQ3)/2,  (3+SQ3)/2]], dtype=float)
ORBITALS = np.array([[0,SQ3/2],[-.5,0],[.5,0],
                     [0,-1-SQ3/2],[-.5,-1],[.5,-1]], dtype=float)
# source orbital, destination orbital, primitive dx,dy, hopping label
BONDS = [(0,1,0,0,'t'),(0,2,0,0,'t'),(2,1,0,0,'t'),
         (3,4,0,0,'t'),(3,5,0,0,'t'),(4,5,0,0,'t'),
         (1,4,0,0,'t1'),(5,0,0,-1,'t1'),(2,3,-1,0,'t1'),
         (3,1,0,-1,'t2'),(2,5,0,0,'t2'),(0,4,-1,0,'t2')]
def _rect_reps(nx, ny):
    return [(i, j) for i in range(nx) for j in range(ny)]


def _quotient_reps(matrix):
    """Compact representatives of Z^2 / M Z^2 for a 2x2 integer matrix.

    Candidates are taken in increasing real-space distance from the origin.
    This is used only to construct finite tori; physical results do not depend
    on which representative is chosen for each quotient class.
    """
    M = np.asarray(matrix, dtype=int)
    det = int(round(np.linalg.det(M)))
    d = abs(det)
    if d < 1:
        raise ValueError("Supercell matrix must have nonzero determinant")
    adj = np.array([[M[1,1], -M[0,1]], [-M[1,0], M[0,0]]], dtype=int)
    # Two primitive-cell vectors r,r' are equivalent iff
    # adj(M)@(r-r') is divisible by det(M).
    radius = max(2, d)
    cand = [(i,j) for i in range(-radius, radius+1)
                  for j in range(-radius, radius+1)]
    cand.sort(key=lambda r: (
        float(np.dot(A@np.asarray(r,float), A@np.asarray(r,float))),
        abs(r[0])+abs(r[1]), r[0], r[1]
    ))
    reps = []
    seen = set()
    for r in cand:
        key = tuple(int(x % d) for x in (adj @ np.asarray(r,dtype=int)))
        if key in seen:
            continue
        seen.add(key)
        reps.append(tuple(map(int,r)))
        if len(reps) == d:
            return reps
    raise RuntimeError(f"Failed to enumerate quotient representatives for M={M.tolist()}")


def _c3_matrix(a, b):
    """C3-compatible hexagonal/triangular-lattice supercell.

    M(a,b)=[[a,b],[-b,a+b]], det=a^2+a*b+b^2.
    """
    return [[int(a), int(b)], [-int(b), int(a+b)]]


# Named finite tori.
#
# The LxL sequence is the preferred high-symmetry scaling family:
# Ns=6 L^2 = 24,54,96,150,216,... and retains the full finite-torus
# point-group compatibility of the primitive rhombus.
#
# The ringN entries are compact tilted C3-compatible tori with
# N=a^2+a*b+b^2 primitive cells. They are useful for checking boundary-shape
# dependence between the main LxL sizes.
SPECS = {
    '2x2': ([[2,0],[0,2]], _rect_reps(2,2)),
    '3x3': ([[3,0],[0,3]], _rect_reps(3,3)),
    '4x4': ([[4,0],[0,4]], _rect_reps(4,4)),
    '5x5': ([[5,0],[0,5]], _rect_reps(5,5)),
    '6x6': ([[6,0],[0,6]], _rect_reps(6,6)),
    '3x1': ([[3,0],[0,1]], _rect_reps(3,1)),
    'ring3': ([[1,1],[-1,2]], [(0,0),(1,0),(1,1)]),
}

for _name, _ab in {
    'ring7': (2,1),     # 42 sites
    'ring12': (2,2),    # 72 sites
    'ring13': (3,1),    # 78 sites
    'ring19': (3,2),    # 114 sites
    'ring21': (4,1),    # 126 sites
    'ring28': (4,2),    # 168 sites
    'ring31': (5,1),    # 186 sites
}.items():
    _M = _c3_matrix(*_ab)
    SPECS[_name] = (_M, _quotient_reps(_M))


RING3_MATRIX = np.array([[1,1],[-1,2]], dtype=int)
RING3_REPS = [(0,0),(1,0),(1,1)]


def ring3_supercell_spec(l1, l2):
    """L1 x L2 repetition of the 18-site ring3 variational supercell.

    The ring3 columns are the supercell translation vectors in primitive-cell
    coordinates.  Scaling those columns gives a torus containing
    3*l1*l2 primitive cells, i.e. 18*l1*l2 Ruby sites.
    """
    l1=int(l1); l2=int(l2)
    if l1<1 or l2<1:
        raise ValueError("ring3 supercell dimensions must be positive")
    M=RING3_MATRIX @ np.diag([l1,l2])
    reps=RING3_REPS if (l1,l2)==(1,1) else _quotient_reps(M)
    return M.tolist(), list(reps)


def make_ring3_supercell(l1, l2, t=1., t1=.5, t2=.5):
    """Return a RubyPBC torus made from L1 x L2 ring3 supercells."""
    l1=int(l1); l2=int(l2)
    name=f"ring3sc_{l1}x{l2}"
    if name not in SPECS:
        SPECS[name]=ring3_supercell_spec(l1,l2)
    return RubyPBC(name,t=t,t1=t1,t2=t2)


def ring3_supercell_layout(g, l1, l2):
    """Map every site to (supercell coordinate, internal ring3 site 0..17).

    Returns
    -------
    sc_coords : (Ns,2) integer
        Coordinates in the L1 x L2 ring3-superlattice.
    internal_sites : (Ns,) integer
        18-site index inside one ring3 variational supercell.
    """
    l1=int(l1); l2=int(l2)
    expected=18*l1*l2
    if g.Ns!=expected:
        raise ValueError(f"Geometry has Ns={g.Ns}; expected {expected}")
    sc=np.full((g.Ns,2),-1,dtype=np.int32)
    internal=np.full(g.Ns,-1,dtype=np.int32)
    seen=set()
    for s1 in range(l1):
        for s2 in range(l2):
            shift=RING3_MATRIX @ np.array([s1,s2],dtype=int)
            for rc,r in enumerate(RING3_REPS):
                cell=np.asarray(r,dtype=int)+shift
                ci,_=g.reduce(tuple(map(int,cell)))
                if ci in seen:
                    raise RuntimeError("ring3 supercell layout assigned a primitive cell twice")
                seen.add(ci)
                for orb in range(6):
                    site=6*ci+orb
                    sc[site]=(s1,s2)
                    internal[site]=6*rc+orb
    if len(seen)!=g.num_cells or np.any(internal<0):
        raise RuntimeError("Incomplete ring3 supercell layout")
    return sc,internal


def ring3_supercell_momenta(l1, l2):
    """Allowed momenta in reciprocal units of the ring3 superlattice."""
    l1=int(l1); l2=int(l2)
    return [(n1/l1,n2/l2) for n1 in range(l1) for n2 in range(l2)]
# A physical hexagon center. Its 60-degree rotations exchange t1 and t2.
POINT_CENTER = np.array([0., -2.-SQ3/2])

@dataclass(frozen=True)
class Edge:
    i: int
    j: int
    kind: str
    delta: tuple
    winding: tuple


def _int_solution(M, d):
    v = np.linalg.solve(M, d)
    if np.max(np.abs(v-np.rint(v))) < 1e-8:
        return tuple(np.rint(v).astype(int))
    return None


class RubyPBC:
    def __init__(self, name, t=1., t1=.5, t2=.5):
        if name not in SPECS:
            raise ValueError(f'Unknown cluster: {name}')
        matrix,reps = SPECS[name]
        self.name=name
        self.M=np.array(matrix,dtype=int)
        self.reps=list(reps)
        self.num_cells=len(reps)
        self.Ns=6*len(reps)
        self.t={'t':float(t), 't1':float(t1), 't2':float(t2)}
        self.B=A@self.M
        self.positions=np.array([A@np.array(R)+ORBITALS[o]
                                 for R in reps for o in range(6)])
        self.edges=[]
        for cell,R in enumerate(reps):
            for a,b,dx,dy,kind in BONDS:
                target=(R[0]+dx,R[1]+dy)
                cell2, winding = self.reduce(target)
                self.edges.append(Edge(6*cell+a, 6*cell2+b,kind,(dx,dy),winding))
        self.check()

    def reduce(self, cell):
        for i,r in enumerate(self.reps):
            w=_int_solution(self.M,np.array(cell,dtype=int)-r)
            if w is not None: return i,w
        raise ValueError(f'No representative for {cell}')

    def translations(self):
        return [self.translate((1,0)),self.translate((0,1))]

    def translate(self, dr):
        p=np.empty(self.Ns,dtype=np.int32)
        for ci,R in enumerate(self.reps):
            cj,_=self.reduce((R[0]+dr[0], R[1]+dr[1]))
            p[6*ci:6*ci+6]=np.arange(6*cj,6*cj+6)
        return p

    def check(self):
        deg=np.zeros(self.Ns,dtype=int)
        for e in self.edges: deg[e.i]+=1;deg[e.j]+=1
        assert np.all(deg==4)
        assert len(self.edges)==2*self.Ns
        assert len({tuple(sorted((e.i,e.j))) for e in self.edges})==len(self.edges)
        from collections import Counter
        c=Counter(e.kind for e in self.edges)
        assert c=={'t':6*self.num_cells,'t1':3*self.num_cells,'t2':3*self.num_cells}

    def site_map(self, matrix, center=POINT_CENTER):
        """Geometric site permutation, irrespective of t1/t2 amplitudes.

        A candidate is valid only if it maps the finite torus into itself.
        """
        p=np.empty(self.Ns,dtype=np.int32)
        for i,r in enumerate(self.positions):
            q=center+matrix@(r-center)
            # All targets share the same 2x2 torus basis. Solve their
            # right-hand sides together, with only O(Ns) scratch space.
            d=np.linalg.solve(self.B,(q-self.positions).T)
            gap=np.max(np.abs(d-np.rint(d)),axis=0)
            # Keep the scalar tolerance convention even at its boundary.
            for j in np.flatnonzero(np.abs(gap-1.e-8)<1.e-12):
                v=np.linalg.solve(self.B,q-self.positions[j])
                gap[j]=np.max(np.abs(v-np.rint(v)))
            candidates=np.flatnonzero(gap<1.e-8)
            if len(candidates)!=1:return None
            p[i]=candidates[0]
        if len(set(map(int,p)))!=self.Ns:return None
        return p

    def check_signed_map(self,p,signs=None):
        """Test c_i -> signs[i]*c_{p[i]} against ALL independent edges.

        This check tests the actual hopping numbers and the interaction
        (intra-triangle) bonds, not a guessed geometric point-group label.
        """
        if p is None:return False
        if signs is None:signs=np.ones(self.Ns,dtype=np.int8)
        if len(signs)!=self.Ns:return False
        edges={}
        for e in self.edges:
            key=tuple(sorted((e.i,e.j)))
            edges[key]=(self.t[e.kind],e.kind=='t')
        for e in self.edges:
            key=tuple(sorted((int(p[e.i]),int(p[e.j]))))
            value=edges.get(key)
            if value is None:return False
            target_t,target_v=value
            if target_v != (e.kind=='t'):return False
            if not np.isclose(self.t[e.kind]*signs[e.i]*signs[e.j],target_t,
                              atol=1.e-11,rtol=1.e-11):return False
        return True

    def symmetry(self,matrix,center=POINT_CENTER):
        """Plain geometric symmetry suitable for QuSpin site permutations."""
        p=self.site_map(matrix,center)
        return p if self.check_signed_map(p) else None

    def signed_symmetry(self,matrix,center=POINT_CENTER):
        """Gauge-compensated rotation/reflection for t1=-t2.

        A and B triangle orbitals receive relative sign (-1). This is
        a NUMBER-CONSERVING phase gauge, NOT QuSpin negative-site mapping
        (which represents particle-hole conjugation instead).
        Returns (permutation, source-site signs) when the test succeeds.
        """
        p=self.site_map(matrix,center)
        if p is None:return None
        signs=np.array([1 if (i%6)<3 else -1 for i in range(self.Ns)],
                       dtype=np.int8)
        return (p,signs) if self.check_signed_map(p,signs) else None

    @staticmethod
    def _rotation(degrees):
        a=math.radians(degrees)
        return np.array([[math.cos(a),-math.sin(a)],
                         [math.sin(a),math.cos(a)]])

    @staticmethod
    def _mirror(degrees):
        a=math.radians(degrees)
        return np.array([[math.cos(2*a),math.sin(2*a)],
                         [math.sin(2*a),-math.cos(2*a)]])

    def point_maps(self):
        """All validated *plain* point group maps of the finite torus.

        Generic t1/t2: 2x2 and ring3 have C3 and 3 mirrors, while
        3x1 retains one mirror but breaks C3 by its boundary conditions.
        When t1=t2, C6 and the additional mirrors are ordinary symmetries.
        """
        out={f'C{n}':self.symmetry(self._rotation(360/n)) for n in (6,3,2)}
        out['mirrors']={str(a):p for a in range(0,180,30)
                        if (p:=self.symmetry(self._mirror(a))) is not None}
        # Keep legacy key, but choose a verified mirror, not an assumed axis.
        out['mirror']=next(iter(out['mirrors'].values()),None)
        return out

    def gauge_point_maps(self):
        """Validated gauge-compensated symmetries, NOT ordinary QuSpin blocks.

        In particular, (G*C6)^6=(-1)^N on the fixed-N Fock space,
        because C6 exchanges A and B triangles and G changes the B sign.
        The point map and fermion phases are returned separately.
        """
        out={f'C{n}':self.signed_symmetry(self._rotation(360/n)) for n in (6,3,2)}
        out['mirrors']={str(a):op for a in range(0,180,30)
                        if (op:=self.signed_symmetry(self._mirror(a))) is not None}
        return out

    def _directed_edge(self,i,j):
        for e in self.edges:
            if e.i==i and e.j==j: return e,1
            if e.i==j and e.j==i: return e,-1
        return None,0

    def cycles(self, lengths=(3,4,6)):
        """Contractible elementary geometrical loops, CCW by convention.
        Winding is tracked in *primitive lattice* units; non-contractible
        PBC loops are excluded. Non-elementary cycles with enclosed sites
        or incorrect polygon area are discarded.
        """
        adj={i:set() for i in range(self.Ns)}
        for e in self.edges: adj[e.i].add(e.j);adj[e.j].add(e.i)
        def normalize(seq):
            seq=list(seq);rots=[tuple(seq[i:]+seq[:i]) for i in range(len(seq))]
            rev=seq[::-1];rots+= [tuple(rev[i:]+rev[:i]) for i in range(len(seq))]
            return min(rots)
        candidates=set()
        for k in lengths:
            for start in range(self.Ns):
                def visit(path):
                    if len(path)==k:
                        if start in adj[path[-1]]: candidates.add(normalize(path))
                        return
                    for x in adj[path[-1]]:
                        if x not in path and x>=start:visit(path+[x])
                visit([start])
        loops=[]
        expected={3:SQ3/4,4:1.,6:3*SQ3/2}
        for cyc in sorted(candidates):
            k=len(cyc)
            co=[self.positions[cyc[0]]]
            shift=np.array([0,0],dtype=int)
            for i,j in zip(cyc,cyc[1:]+cyc[:1]):
                e,sgn=self._directed_edge(i,j)
                if e is None:raise AssertionError('Broken graph')
                # canonical primitive-cell coordinate difference for hopping
                Ri=np.array(self.reps[i//6]);Rj=np.array(self.reps[j//6])
                ds=(np.array(e.delta) if sgn>0 else -np.array(e.delta)) + (Ri-Rj if sgn>0 else Ri-Rj)
                shift+=ds
                co.append(self.positions[j]+A@shift)
            if not np.all(shift==0) or np.linalg.norm(co[-1]-co[0])>1e-7: continue
            xy=np.array(co[:-1]);area=.5*np.sum(xy[:,0]*np.roll(xy[:,1],-1)-xy[:,1]*np.roll(xy[:,0],-1))
            if abs(abs(area)-expected.get(k,1.e100))>1e-6:continue
            if area<0:cyc=tuple([cyc[0]]+list(cyc[:0:-1]))
            loops.append(cyc)
        return loops

    def permitted_momenta(self):
        """k1,k2 in units of reciprocal primitive lattice vectors.

        M^T q must be integral. Generate the grid by adding the two
        columns of adj(M^T) modulo |det M|. Both determinant signs give
        the same group. Integer residues keep the boundary unique and
        avoid rounding thirds before applying Fourier phases.
        """
        (a,b),(c,d)=self.M.tolist()
        count=abs(a*d-b*c)
        if count==0:
            raise ValueError("Singular torus")
        generators=((d,-b),(-c,a))
        seen={(0,0)}
        pending=[(0,0)]
        while pending:
            i,j=pending.pop()
            for u,v in generators:
                key=((i+u)%count,(j+v)%count)
                if key not in seen:
                    seen.add(key)
                    pending.append(key)
        if len(seen)!=count:
            raise RuntimeError(f"Expected {count} momenta for M={self.M.tolist()}, got {len(seen)}")
        return [(i/count,j/count) for i,j in sorted(seen)]

    def metadata(self):
        return {'name':self.name,'Ns':self.Ns,'M':self.M.tolist(),
                'reps':self.reps,'t':self.t,'primitive_vectors':A.tolist(),
                'orbitals':ORBITALS.tolist(), 'momenta':self.permitted_momenta(),
                'edges':[vars(e) for e in self.edges]}


def twisted_c6_gauge(g):
    """Gauge d_i=z_i c_i in which the t1=-t2 twisted C6 is plain C6.

    For U c_i U^-1 = s_i c_{p(i)} and a six-cycle with product(s)=-1,
    choose lambda=exp(i*pi/6) and z_{p(i)}=lambda*s_i*z_i. Then
    H'_{ij}=z_i*H_{ij}*conj(z_j) is invariant under site permutation p.
    Return (site_permutation, phases z), or None when unavailable.
    """
    signed=g.gauge_point_maps()['C6']
    if signed is None:return None
    p,signs=signed
    lam=np.exp(1j*np.pi/6)
    z=np.zeros(g.Ns,dtype=np.complex128)
    for a in range(g.Ns):
        if abs(z[a])>0:continue
        z[a]=1.
        i=a
        while True:
            j=int(p[i]);next_z=lam*signs[i]*z[i]
            if abs(z[j])>0:
                if abs(z[j]-next_z)>1.e-9:
                    raise RuntimeError('Inconsistent C6 orbit phase gauge')
                break
            z[j]=next_z
            i=j
    if not np.allclose(np.abs(z),1.,atol=1.e-9):raise AssertionError('nonunitary gauge')
    # Verify actual transformed H' rather than assuming signed symmetry alone.
    hopp={tuple(sorted((e.i,e.j))):g.t[e.kind] for e in g.edges}
    for e in g.edges:
        i,j=e.i,e.j
        ref=hopp[tuple(sorted((int(p[i]),int(p[j]))))]
        amp=z[i]*g.t[e.kind]*np.conj(z[j])
        target=z[int(p[i])]*ref*np.conj(z[int(p[j])])
        if abs(amp-target)>1.e-9:raise AssertionError('twisted gauge does not restore ordinary C6')
    return p,z