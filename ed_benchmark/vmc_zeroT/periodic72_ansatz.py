"""72-site translation-encoded, number-projected Pfaffian/Jastrow/backflow.

The physical torus contains L1*L2 cells of 72 sites. Only simultaneous
translations of both indices of F are identified; all relative separations
and all internal matrix entries remain free, subject to antisymmetry.
This invariant pair matrix selects zero many-body momentum under these
translations. In particular, a determinant with odd occupancy of a self-inverse
supercell momentum block need not belong to this pair-product family. Covariant
Jastrow/backflow preserves the total momentum, although block occupations are
not fixed once correlations are included.
"""
from __future__ import annotations

import hashlib
import re
import numpy as np
from scipy.sparse import csr_matrix

from unrestricted_ansatz import FullSpaceTrial
from geometry import ring3_supercell_layout
from vmc_ansatz import one_body_seed_hamiltonian
from ruby_did_vmc import hopping_matrix, pairing_source
from quarter_sdw_vmc import local_fields

PRESET_SEEDS = ['normal','sd','isd','ps_co_even','ps_co_odd','lc_same',
                'lc_opposite','sdw','pf_s','pf_dplus','random_normal','random_pair']
RANDOM_PATTERN = re.compile(r'random_(\d{4,})$')


def seed_candidates(presets, count):
    if count < 0:
        raise ValueError('--random-seeds must be nonnegative')
    if count > 100000:
        raise ValueError('--random-seeds exceeds 100000')
    names = list(dict.fromkeys(presets))
    return list(dict.fromkeys(names+[f'random_{i:04d}' for i in range(count)]))


def branch_rng_seed(base, name):
    """Stable across Python processes, V ordering and array partitions."""
    if not RANDOM_PATTERN.fullmatch(name):
        return int(base)
    digest = hashlib.sha256(f'periodic72:{base}:{name}'.encode()).digest()
    return int.from_bytes(digest[:4], 'little')


class Periodic72Trial(FullSpaceTrial):
    def __init__(self, g, nf, l1, l2, backflow=True, shells=4, star=None,
                 amplitude_kernel='cached', random_kind='mixed', random_amplitude=.5,kernel_backend='auto'):
        super().__init__(g,nf,'pfaffian',backflow,shells,star,amplitude_kernel,kernel_backend)
        if min(l1,l2)<1 or g.Ns != 72*l1*l2:
            raise ValueError('Periodic72Trial requires Ns=72*L1*L2, L1,L2 >= 1')
        self.l1,self.l2,self.random_kind = l1,l2,random_kind
        if not np.isfinite(random_amplitude) or random_amplitude <= 0:
            raise ValueError('--random-amplitude must be finite and positive')
        self.random_amplitude = random_amplitude
        sc18,internal18 = ring3_supercell_layout(g,2*l1,2*l2)
        self.sc = sc18//2
        self.internal = (2*(sc18[:,0]%2)+sc18[:,1]%2)*18+internal18
        self.kgrid = np.array([(i,j) for i in range(l1) for j in range(l2)],int)
        i,j = self.upper
        displacement = (self.sc[j]-self.sc[i])%[l1,l2]
        reverse = (-displacement)%[l1,l2]
        direct = ((displacement[:,0]*l2+displacement[:,1])*72+self.internal[i])*72+self.internal[j]
        opposite = ((reverse[:,0]*l2+reverse[:,1])*72+self.internal[j])*72+self.internal[i]
        valid = direct != opposite  # self-inverse diagonal components vanish
        keys,inverse = np.unique(np.minimum(direct[valid],opposite[valid]),return_inverse=True)
        self.norb = len(keys)
        self.nparam = 2*self.norb+self.nj+2*self.nb
        self.orbit_index = np.full(len(i),-1,int); self.orbit_index[valid] = inverse
        self.orbit_sign = np.zeros(len(i)); self.orbit_sign[valid] = np.where(direct[valid]<opposite[valid],1.,-1.)
        self.expand = csr_matrix((self.orbit_sign[valid],(np.flatnonzero(valid),inverse)),
                                 shape=(len(i),self.norb))
        self.orbit_counts = np.bincount(inverse,minlength=self.norb)
        self.signed_orbit = np.zeros((g.Ns,g.Ns),np.int64)
        self.signed_orbit[i[valid],j[valid]] = (inverse+1)*self.orbit_sign[valid].astype(np.int64)
        expected = (l1*l2*72**2-np.gcd(l1,2)*np.gcd(l2,2)*72)//2
        if self.norb != expected:
            raise RuntimeError('Incorrect antisymmetric translation orbit count')
        # These channels are shared globally, hence also invariant under 72-site
        # translations. Check the actual matrices rather than assuming this.
        for shift in ((2,-2),(2,4)):
            p = g.translate(shift)
            for mats in (self.jmats,self.bmats):
                if not np.allclose(mats[:,p[:,None],p[None,:]],mats,atol=1e-12):
                    raise ValueError('Jastrow/backflow channels violate supercell translation')

    def pack(self, matrix, v=None, eta=None):
        z = (self.expand.T@np.asarray(matrix)[self.upper])/self.orbit_counts
        v = np.zeros(self.nj) if v is None else np.asarray(v)
        eta = np.zeros(self.nb,complex) if eta is None else np.asarray(eta)
        return np.r_[z.real,z.imag,v,eta.real,eta.imag].astype(float)

    def unpack(self, theta):
        if len(theta) != self.nparam:
            raise ValueError('Wrong periodic72 real parameter vector length')
        m = self.norb
        z = theta[:m]+1j*theta[m:2*m]
        f = np.zeros(self.shape,complex)
        f[self.upper] = self.expand@z
        f[self.upper[1],self.upper[0]] = -f[self.upper]
        off = 2*m+self.nj
        return f,theta[2*m:off],theta[off:off+self.nb]+1j*theta[off+self.nb:]

    def _chain_derivative(self,c,r,dn,matrix,features,base_factor):
        # Sum derivatives over tied F entries BEFORE storing the sample Jacobian.
        if self.kernel_backend=='numba':
            from unrestricted_compiled import kernels
            z = kernels()[5](c,r,self._current_occ,self.btargets,self.bvalid,self.signed_orbit,self.norb)
        else:
            full = (r.swapaxes(1,2)@c@r)[:,self.upper[0],self.upper[1]]
            z = (self.expand.T@full.T).T
        eta = np.empty((len(r),self.nb),complex)
        for k,b in enumerate(self.bmats):
            dr = b[self._current_occ]*dn[:,None,:]
            da = (dr@matrix)@r.swapaxes(1,2)
            eta[:,k] = np.einsum('bij,bij->b',c,da)
        return np.concatenate([z,1j*z,features*base_factor[:,None],eta,1j*eta],axis=1)

    def _embedding(self,k):
        phase = np.exp(2j*np.pi*(self.sc@(np.asarray(k)/[self.l1,self.l2])))/np.sqrt(self.l1*self.l2)
        u = np.zeros((self.g.Ns,72),complex)
        u[np.arange(self.g.Ns),self.internal] = phase
        return u

    def initialize(self,seed='normal',amplitude=.09,jitter=.01,rng_seed=2026):
        match = RANDOM_PATTERN.fullmatch(seed)
        if match:
            index = int(match[1])
            kind = ('normal' if index%2==0 else 'pair') if self.random_kind=='mixed' else self.random_kind
            seed = 'random_'+kind
            amplitude = self.random_amplitude
        form = {'pf_s':'s','pf_dplus':'d+','pf_dminus':'d-',
                'pf_dxy':'dxy','pf_dx2y2':'dx2y2',
                'pf_f_ab':'f_ab','pf_f_nnn':'f_nnn'}.get(seed)
        rng = np.random.default_rng(rng_seed)
        if seed == 'sdw':
            h = hopping_matrix(self.g,0.)+local_fields(self.g,amplitude,amplitude,'tetra',1)
        elif seed in ('ps_co_even','ps_co_odd'):
            h = hopping_matrix(self.g,0.)
            pattern = np.r_[np.array([1.,-.5,-.5]),(1 if seed=='ps_co_even' else -1)*np.array([1.,-.5,-.5])]
            h[np.diag_indices(self.g.Ns)] += amplitude*np.tile(pattern,self.g.num_cells)
        else:
            source = 'normal' if seed in ('random','random_normal','random_pair') or form else seed
            h = one_body_seed_hamiltonian(self.g,source,amplitude,self.star)
        # A normal determinant embedded in a zero-COM Pfaffian must pair k with
        # -k and have even occupancy in self-inverse blocks. Select whole pairs
        # by their summed one-body energies; never project a generic Q J Q.T,
        # which can erase occupied modes and create a zero Pfaffian.
        blocks = {}
        for k in map(tuple,self.kgrid):
            u = self._embedding(k)
            e,v = np.linalg.eigh(u.conj().T@h@u)
            strength = np.hypot(amplitude,jitter) if seed in ('random','random_normal','random_pair') else jitter
            if strength:
                noise = rng.normal(size=v.shape)+1j*rng.normal(size=v.shape)
                v = np.linalg.qr(v+strength*noise/np.sqrt(144))[0]
            blocks[k] = (e,u@v)
        levels = []
        for k,(e,q) in blocks.items():
            opposite = tuple((-np.array(k))%[self.l1,self.l2])
            if k > opposite: continue
            if k == opposite:
                levels.extend((float(e[a]+e[a+1]),k,opposite,a,a+1) for a in range(0,72,2))
            else:
                other = blocks[opposite][0]
                levels.extend((float(e[a]+other[a]),k,opposite,a,a) for a in range(72))
        levels.sort(key=lambda entry:(entry[0],entry[1],entry[3]))
        count = self.nf//2
        selected = levels[:count]
        cutoff = levels[count-1][0]
        tolerance = 1e-9*max(1.,abs(cutoff))
        lower = [entry for entry in levels if entry[0]<cutoff-tolerance]
        shell = [entry for entry in levels if abs(entry[0]-cutoff)<=tolerance]
        remaining = count-len(lower)
        random_shell = seed in ('random','random_normal','random_pair') and 0<remaining<len(shell)
        if random_shell:
            chosen = rng.choice(len(shell),size=remaining,replace=False)
            selected = lower+[shell[int(index)] for index in chosen]
        occupations = {k:0 for k in blocks}
        for _,k,kminus,a,b in selected:
            occupations[k] += 1; occupations[kminus] += 1
        self.seed_diagnostics = dict(
            initialization_only=True,pair_shell_randomized=bool(random_shell),
            pair_total_supercell_momentum=[0.,0.],
            self_inverse_blocks_paired_even=True,
            pair_shell_available=len(shell),pair_shell_selected=remaining,
            pair_shell_energy_tolerance=tolerance,
            kgrid=self.kgrid.tolist(),initial_occupations_per_k=[occupations[tuple(k)] for k in self.kgrid],
            note='Initial determinant occupations only; periodic F has no fixed occupation mask during optimization, '
                 'but invariant F and covariant Jastrow/backflow preserve zero total 72-cell momentum. '
                 'Some Slater determinants with other momenta or blocked modes are excluded.')
        f = np.zeros(self.shape,complex); occupied = []
        for _,k,kminus,a,b in selected:
            qa,qb = blocks[k][1][:,a],blocks[kminus][1][:,b]
            f += np.outer(qa,qb)-np.outer(qb,qa)
            occupied.extend([qa,qb])
        q = np.column_stack(occupied)
        if seed == 'random_pair':
            if amplitude <= 0: raise ValueError('random_pair requires positive --seed-amplitude')
            z = rng.normal(size=self.norb)+1j*rng.normal(size=self.norb)
            random_theta = np.r_[z.real,z.imag,np.zeros(self.nj+2*self.nb)]
            source = self.unpack(random_theta)[0]
            virtual = np.eye(self.g.Ns)-q@q.conj().T
            source = virtual@source@virtual.T
            norm = np.linalg.norm(source)
            if norm < 1e-12: raise ValueError('random_pair needs at least two virtual modes')
            f += amplitude*np.sqrt(self.nf)*source/norm
        if form:
            if not np.isclose(self.g.t['t1'],-self.g.t['t2']):
                raise ValueError('The pf_* seeds currently assume t1=-t2')
            source = pairing_source(self.g,1.,form)
            norm = np.linalg.norm(source)
            if norm < 1e-12: raise ValueError(f'{seed} pairing source vanishes')
            f += amplitude*np.sqrt(self.nf)*source/norm
        if jitter and seed != 'random_normal':
            z = rng.normal(size=self.norb)+1j*rng.normal(size=self.norb)
            f += jitter*self.unpack(np.r_[z.real,z.imag,np.zeros(self.nj+2*self.nb)])[0]/np.sqrt(self.g.Ns)
        return self.pack(f)
