"""Full-real-space spinless Slater/Pfaffian VMC, with analytic derivatives.

No Bloch blocks, fixed orbital occupations per k, or spatial projection are
imposed. L1,L2 count SIX-site primitive cells, unlike the older ring3 drivers.
Only NumPy/SciPy and the existing native Ruby geometry are required.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import comb
from pathlib import Path
import sys
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO/'ed_benchmark/native_ed'), str(REPO/'research')]
from geometry import RubyPBC, SPECS  # noqa: E402
from core import FixedHamiltonian  # noqa: E402
from vmc_ansatz import jastrow_channels, bond_backflow_channels, one_body_seed_hamiltonian  # noqa: E402
from benchmark_observables import ruby_star_formfactor  # noqa: E402
from ruby_did_vmc import pairing_source, hopping_matrix  # noqa: E402
from quarter_sdw_vmc import local_fields  # noqa: E402


def primitive_geometry(l1, l2, t=1., t1=-.5, t2=.5):
    if l1 < 2 or l2 < 2:
        raise ValueError('Require L1,L2 >= 2: smaller tori alias distinct graph bonds')
    name = f'primitive_{l1}x{l2}'
    SPECS[name] = ([[l1, 0], [0, l2]], [(x,y) for x in range(l1) for y in range(l2)])
    return RubyPBC(name, t=t, t1=t1, t2=t2)


def particle_number(g, filling='1/4', nf=None):
    n = Fraction(str(filling))*g.Ns if nf is None else Fraction(nf)
    if n.denominator != 1 or not 0 < int(n) < g.Ns:
        raise ValueError(f'Ns={g.Ns}, filling={filling}: require an integer 0<Nf<Ns (got {n})')
    return int(n)


def logpf_batch(matrix):
    """Pivoted skew elimination, including exact zeros; never use sqrt(det)."""
    a = np.array(matrix, complex, copy=True)
    batch, n, _ = a.shape
    if n % 2:
        raise ValueError('Pfaffian requires even dimension')
    out = np.zeros(batch, complex)
    alive = np.ones(batch, bool)
    rows = np.arange(batch)
    for k in range(0, n, 2):
        p = k+1+np.argmax(np.abs(a[:, k, k+1:]), axis=1)
        swap = p != k+1
        tmp = a[:, k+1, :].copy()
        a[:, k+1, :] = a[rows, p, :]
        a[rows, p, :] = tmp
        tmp = a[:, :, k+1].copy()
        a[:, :, k+1] = a[rows, :, p]
        a[rows, :, p] = tmp
        pivot = a[:, k, k+1]
        good = np.abs(pivot) > np.finfo(float).tiny
        alive &= good
        safe = np.where(good, pivot, 1.+0j)
        out += np.log(safe)+1j*np.pi*swap
        if k+2 < n:
            u, v = a[:, k, k+2:].copy(), a[:, k+1, k+2:].copy()
            a[:, k+2:, k+2:] += (v[:,:,None]*u[:,None,:]-u[:,:,None]*v[:,None,:])/safe[:,None,None]
    out[~alive] = -np.inf+0j
    return out


class FullSpaceTrial:
    def __init__(self, g, nf, ansatz='pfaffian', backflow=True, shells=4, star=None,
                 amplitude_kernel='cached',kernel_backend='auto',derivative_kernel='auto',
                 random_kind='mixed',random_amplitude=.5):
        if ansatz not in ('slater', 'pfaffian'):
            raise ValueError(ansatz)
        if ansatz == 'pfaffian' and nf % 2:
            raise ValueError('This number-projected Pfaffian requires even Nf; use Slater for odd Nf')
        self.g, self.nf, self.ansatz = g, nf, ansatz
        if derivative_kernel not in ('auto','dense'):
            raise ValueError('derivative kernel must be auto or dense')
        self.derivative_kernel = derivative_kernel
        if random_kind not in ('mixed','normal','pair','stratified') or not np.isfinite(random_amplitude) or random_amplitude <= 0:
            raise ValueError('Invalid full-space random seed configuration')
        self.random_kind,self.random_amplitude = random_kind,random_amplitude
        self.derivative_fallbacks = 0
        self.fused_pf = False
        self.pf_threads = 1
        if amplitude_kernel not in ('cached','full'):
            raise ValueError(amplitude_kernel)
        self.amplitude_kernel = amplitude_kernel
        from unrestricted_compiled import resolve_backend,kernels
        self.requested_kernel_backend = kernel_backend
        self.kernel_backend = resolve_backend(kernel_backend)
        self.pfaffian_log = kernels()[0] if self.kernel_backend=='numba' else logpf_batch
        self.star = ruby_star_formfactor(g) if star is None else np.asarray(star, float)
        self.jlabels, _, self.jmats, _ = jastrow_channels(g, 'bond_aware', shells)
        self.blabels, bf, _ = bond_backflow_channels(g)
        self.bmats = bf if backflow else bf[:0]
        self.blabels = self.blabels if backflow else []
        self.upper = np.triu_indices(g.Ns, 1)
        self.shape = (g.Ns, nf) if ansatz == 'slater' else (g.Ns, g.Ns)
        self.norb = g.Ns*nf if ansatz == 'slater' else len(self.upper[0])
        self.nj, self.nb = len(self.jmats), len(self.bmats)
        self.jrows = self.jmats.sum(axis=2)
        self.jconstants = .5*(nf/g.Ns)**2*self.jrows.sum(axis=1)
        self.nparam = 2*self.norb+self.nj+2*self.nb
        self.eye = np.eye(g.Ns)
        self.edge_i = np.array([e.i for e in g.edges])
        self.edge_j = np.array([e.j for e in g.edges])
        self.edge_t = np.array([g.t[e.kind] for e in g.edges])
        # Fixed sparse support of T(n): self plus graph neighbours.
        pattern = np.any(self.bmats != 0,axis=0) if self.nb else np.zeros((g.Ns,g.Ns),bool)
        np.fill_diagonal(pattern,False)
        width = 1+int(pattern.sum(axis=1).max())
        self.btargets = np.repeat(np.arange(g.Ns)[:,None],width,axis=1)
        self.bvalid = np.zeros((g.Ns,width),bool); self.bvalid[:,0] = True
        for i in range(g.Ns):
            neighbours = np.flatnonzero(pattern[i])
            self.btargets[i,1:1+len(neighbours)] = neighbours
            self.bvalid[i,1:1+len(neighbours)] = True

    def pack(self, matrix, v=None, eta=None):
        z = matrix.ravel() if self.ansatz == 'slater' else matrix[self.upper]
        v = np.zeros(self.nj) if v is None else np.asarray(v)
        eta = np.zeros(self.nb, complex) if eta is None else np.asarray(eta)
        return np.r_[z.real, z.imag, v, eta.real, eta.imag].astype(float)

    def unpack(self, theta):
        if len(theta) != self.nparam:
            raise ValueError('Wrong real parameter vector length')
        m = self.norb
        z = theta[:m]+1j*theta[m:2*m]
        if self.ansatz == 'slater':
            matrix = z.reshape(self.shape)
        else:
            matrix = np.zeros(self.shape, complex)
            matrix[self.upper] = z
            matrix[(self.upper[1], self.upper[0])] = -z
        v = theta[2*m:2*m+self.nj]
        off = 2*m+self.nj
        eta = theta[off:off+self.nb]+1j*theta[off+self.nb:]
        return matrix, v, eta

    def initialize(self, seed='random', amplitude=.09, jitter=.01, rng_seed=2026):
        if self.random_kind == 'stratified':
            if self.ansatz != 'pfaffian':
                raise ValueError('Stratified starts require the full Pfaffian ansatz')
            from fullpf_seeds import stratified
            theta,self.seed_diagnostics = stratified(self, seed, amplitude, jitter, rng_seed,
                getattr(self,'shell_index',0), getattr(self,'pair_window',.15))
            return theta
        from periodic72_ansatz import RANDOM_PATTERN
        match = RANDOM_PATTERN.fullmatch(seed)
        if match:
            kind = ('normal' if int(match[1]) % 2 == 0 else 'pair') if self.random_kind == 'mixed' else self.random_kind
            seed = 'random_'+kind
            amplitude = self.random_amplitude
        rng = np.random.default_rng(rng_seed)
        form = {'pf_s':'s', 'pf_dplus':'d+', 'pf_dminus':'d-',
                'pf_dxy':'dxy','pf_dx2y2':'dx2y2',
                'pf_f_ab':'f_ab', 'pf_f_nnn':'f_nnn'}.get(seed)
        if (form or seed == 'random_pair') and self.ansatz != 'pfaffian':
            raise ValueError('pf_* initializers require --ansatz pfaffian')
        if seed == 'sdw':
            if np.any(self.g.M % 2):
                raise ValueError('The three-M SDW initializer requires even L1,L2')
            h = hopping_matrix(self.g, 0.)+local_fields(self.g, amplitude, amplitude, 'tetra', 1)
        elif seed in ('ps_co_even', 'ps_co_odd'):
            h = hopping_matrix(self.g, 0.)
            pattern = np.array([1., -.5, -.5])
            sign = 1 if seed == 'ps_co_even' else -1
            for c in range(self.g.num_cells):
                h[np.arange(6*c,6*c+6),np.arange(6*c,6*c+6)] += amplitude*np.r_[pattern,sign*pattern]
        else:
            source = 'normal' if seed in ('random', 'random_normal', 'random_pair') or form else seed
            h = one_body_seed_hamiltonian(self.g, source, amplitude, self.star)
        _, u = np.linalg.eigh(h)
        q = u[:, :self.nf]
        noise = rng.normal(size=q.shape)+1j*rng.normal(size=q.shape)
        orbital_noise = np.hypot(amplitude, jitter) if seed in ('random_normal', 'random_pair') else jitter
        q = np.linalg.qr(q+orbital_noise*noise/np.sqrt(self.g.Ns))[0]
        if self.ansatz == 'slater':
            return self.pack(q)
        j = np.zeros((self.nf,self.nf))
        for k in range(0,self.nf,2):
            j[k,k+1], j[k+1,k] = 1., -1.
        f = q@j@q.T
        if seed == 'random_pair':
            if amplitude <= 0:
                raise ValueError('random_pair requires positive --seed-amplitude')
            # Virtual-virtual pairing cannot be absorbed into a rotation of
            # the occupied Slater orbitals. It survives even at jitter=0.
            z = rng.normal(size=f.shape)+1j*rng.normal(size=f.shape)
            projector = np.eye(self.g.Ns)-q@q.conj().T
            source = projector@(z-z.T)@projector.T
            if np.linalg.norm(source) < 1e-12:
                raise ValueError('random_pair requires at least two unoccupied orbitals')
            f += amplitude*source*np.sqrt(self.nf)/np.linalg.norm(source)
        if form:
            if not np.isclose(self.g.t['t1'], -self.g.t['t2']):
                raise ValueError('The projected pf_* initializers assume t1=-t2')
            source = pairing_source(self.g, 1., form)
            norm = np.linalg.norm(source)
            if norm < 1e-10:
                raise ValueError(f'{seed} vanishes on this torus (oriented bonds alias); choose a larger torus')
            f += amplitude*source*np.sqrt(self.nf)/norm
        z = rng.normal(size=f.shape)+1j*rng.normal(size=f.shape)
        if seed != 'random_normal':
            f += jitter*(z-z.T)/np.sqrt(2*self.g.Ns)
        return self.pack(f)

    def _parts(self, occ, theta):
        occ = np.asarray(occ, int).reshape(-1, self.nf)
        matrix, v, eta = self.unpack(theta)
        dn = np.full((len(occ),self.g.Ns), -self.nf/self.g.Ns)
        dn[np.arange(len(occ))[:,None],occ] += 1.
        features = .5*np.einsum('bi,kij,bj->bk',dn,self.jmats,dn,optimize=True)
        r = self.eye[occ].astype(complex)
        if self.nb:
            r += np.einsum('k,kbij,bj->bij',eta,self.bmats[:,occ,:],dn,optimize=True)
        right = matrix if self.ansatz == 'slater' else matrix@r.swapaxes(1,2)
        a = r@right
        if self.ansatz == 'slater':
            sign, ab = np.linalg.slogdet(a)
            logs = ab+1j*np.angle(sign)
        else:
            logs = self.pfaffian_log(a)
        return logs+features@v, a, r, dn, features, matrix

    def logpsi(self, occ, theta):
        return self._parts(occ, theta)[0]

    def prepare(self, theta):
        """Snapshot fixed parameters for repeated exact amplitude evaluations."""
        return PreparedTrial(self,theta)

    def _chain_derivative(self, c, r, dn, matrix, features, base_factor):
        if self.ansatz == 'slater':
            z = (r.swapaxes(1,2)@c).reshape(len(r),-1)
        else:
            z = (r.swapaxes(1,2)@c@r)[:,self.upper[0],self.upper[1]]
        eta = np.empty((len(r),self.nb),complex)
        for k, b in enumerate(self.bmats):
            # dT_occ/deta = B_occ diag(n-nu).
            dr = b[self._current_occ]*dn[:,None,:]
            da = dr@matrix
            if self.ansatz == 'pfaffian':
                da = da@r.swapaxes(1,2)
            eta[:,k] = np.einsum('bij,bij->b',c,da)
        return np.concatenate([z,1j*z,features*base_factor[:,None],eta,1j*eta],axis=1)

    def logderivatives(self, occ, theta, compact=False):
        def dense():
            out = self.dense_logderivatives(occ, theta)
            if not compact:
                return out
            j = 2*self.norb
            return out[:, :self.norb], out[:, j:j+self.nj], out[:, j+self.nj:j+self.nj+self.nb]
        if (type(self) is FullSpaceTrial and self.ansatz=='pfaffian'
                and self.kernel_backend=='numba' and self.derivative_kernel!='dense'):
            from unrestricted_compiled import kernels
            occ = np.asarray(occ,int).reshape(-1,self.nf)
            prepared = self.prepare(theta)
            bweights = (prepared.bweights if prepared.has_backflow else
                        np.zeros(self.btargets.shape,complex))
            projected,a = kernels()[4](prepared.matrix,self.btargets,bweights,prepared.nu,occ)
            try:
                c = np.linalg.inv(a).swapaxes(1,2)
            except np.linalg.LinAlgError:
                self.derivative_fallbacks += len(occ)
                return dense()
            # Reordered contractions can amplify roundoff near nodes. Use
            # the same conservative condition threshold as the ratio cache.
            condition = abs(a).sum(axis=2).max(axis=1)*abs(c).sum(axis=1).max(axis=1)
            bad = ~np.all(np.isfinite(c),axis=(1,2)) | (condition>1e10)
            if np.all(bad):
                self.derivative_fallbacks += len(occ)
                return dense()
            c[bad] = 0.
            z,features,eta = kernels()[6](c,projected,occ,self.btargets,bweights,prepared.nu,
                self.bmats,self.jmats,self.jrows,self.jconstants)
            if compact:
                if np.any(bad):
                    self.derivative_fallbacks += int(bad.sum())
                    return dense()
                return z, features, eta
            result = np.concatenate([z,1j*z,features,eta,1j*eta],axis=1)
            if np.any(bad):
                self.derivative_fallbacks += int(bad.sum())
                result[bad] = self.dense_logderivatives(occ[bad],theta)
            return result
        return dense()

    def dense_logderivatives(self, occ, theta):
        """Independent dense reference, also used for Slater/tied subclasses."""
        self._current_occ = np.asarray(occ,int).reshape(-1,self.nf)
        logs,a,r,dn,features,matrix = self._parts(occ,theta)
        c = np.linalg.inv(a).swapaxes(1,2)
        return self._chain_derivative(c,r,dn,matrix,features,np.ones(len(r)))

    def amplitude_derivatives(self, occ, theta, psi, logscale):
        """Derivative of unnormalized amplitudes times a fixed global scale.

        Cofactors handle exact nodes, where psi*grad(log psi) is undefined.
        This matters for exact-enumeration gradients of embedded Slater states.
        """
        occ = np.asarray(occ,int).reshape(-1,self.nf)
        self._current_occ = occ
        logs,a,r,dn,features,matrix = self._parts(occ,theta)
        good = np.isfinite(logs.real) & (np.abs(psi)>1e-280)
        c = np.zeros_like(a)
        try:
            c[good] = psi[good,None,None]*np.linalg.inv(a[good]).swapaxes(1,2)
            failed = np.flatnonzero(~good)
        except np.linalg.LinAlgError:
            failed = range(len(a))
        for b in failed:
            try:
                if not good[b]:
                    raise np.linalg.LinAlgError()
                c[b] = psi[b]*np.linalg.inv(a[b]).T
            except np.linalg.LinAlgError:
                c[b] = self._cofactors(a[b])*np.exp(float(features[b]@self.unpack(theta)[1])+logscale)
        return self._chain_derivative(c,r,dn,matrix,features,psi)

    def _cofactors(self, a):
        n = len(a)
        c = np.zeros_like(a)
        if self.ansatz == 'slater':
            for i in range(n):
                for j in range(n):
                    c[i,j] = (-1)**(i+j)*np.linalg.det(np.delete(np.delete(a,i,0),j,1))
        else:
            for i in range(n):
                for j in range(i+1,n):
                    ids = [k for k in range(n) if k not in (i,j)]
                    val = np.exp(self.pfaffian_log(a[np.ix_(ids,ids)][None])[0])
                    c[i,j] = (-1)**(i+j+1)*val
                    c[j,i] = -c[i,j]
        return c

    def local_energies(self, occ, theta, V, chunk=64, hop_observer=None, progress=None):
        """Exact cached low-rank hops, including all changed backflow rows."""
        occ = np.asarray(occ,int)
        if self.fused_pf:
            from fullpf_kernels import local_energies
            return local_energies(self, theta, occ, V, chunk, hop_observer, progress)
        prepared = self.prepare(theta)
        out = np.empty(len(occ),complex)
        if progress: progress(0,len(occ),'local energy / hopping ratios')
        for start in range(0,len(occ),chunk):
            x = occ[start:start+chunk]
            n = np.zeros((len(x),self.g.Ns),bool)
            n[np.arange(len(x))[:,None],x] = True
            tri = n.reshape(len(x),-1,3).sum(axis=2)
            energy = (V*(tri*(tri-1)//2).sum(axis=1)).astype(complex)
            rows,edges = np.nonzero(n[:,self.edge_i] != n[:,self.edge_j])
            src = np.where(n[rows,self.edge_i[edges]],self.edge_i[edges],self.edge_j[edges])
            dst = np.where(n[rows,self.edge_i[edges]],self.edge_j[edges],self.edge_i[edges])
            cache = prepared.root_cache(x) if self.amplitude_kernel == 'cached' else None
            if cache is None:
                base = prepared.logpsi(x)
            hops = np.zeros((len(x),len(self.g.edges),2),complex) if hop_observer else None
            for a in range(0,len(rows),chunk):
                rr = slice(a,a+chunk)
                if cache is not None:
                    ratio = cache.propose(rows[rr],src[rr],dst[rr],need_update=False).ratio
                else:
                    target = x[rows[rr]].copy()
                    target[np.arange(len(target)),np.argmax(target==src[rr,None],axis=1)] = dst[rr]
                    target.sort(axis=1)
                    between = ((x[rows[rr]]>np.minimum(src[rr],dst[rr])[:,None]) &
                               (x[rows[rr]]<np.maximum(src[rr],dst[rr])[:,None])).sum(axis=1)
                    ratio = (1-2*(between%2))*np.exp(prepared.logpsi(target)-base[rows[rr]])
                np.add.at(energy,rows[rr],self.edge_t[edges[rr]]*ratio)
                if hops is not None:
                    hops[rows[rr],edges[rr],(src[rr] != self.edge_i[edges[rr]]).astype(int)] = ratio
                if progress:
                    done = start+len(x)*min(a+chunk,len(rows))/len(rows)
                    detail = f'root batch {start}:{start+len(x)}, hops {min(a+chunk,len(rows))}/{len(rows)}, kernel={self.amplitude_kernel}'
                    if cache is not None:detail += f', full fallbacks={cache.fallback_count}/{cache.ratio_count}'
                    progress(done,len(occ),detail)
            out[start:start+chunk] = energy
            if hop_observer: hop_observer(start,n.astype(float),hops)
        if progress: progress(len(occ),len(occ),'local energy complete')
        if not np.all(np.isfinite(out)):
            raise FloatingPointError('Nonfinite local energy; check nodes/conditioning or reduce step size')
        return out


class PreparedTrial:
    """Exact sparse evaluation of R F R^T or R Q at fixed theta.

    Low-rank updates use the same exact matrix rows without a cutoff.
    Dense _parts remains the independent analytic-derivative reference.
    """
    def __init__(self, trial, theta):
        self.trial = trial
        matrix,v,eta = trial.unpack(theta)
        self.matrix = matrix.copy()
        self.nu = trial.nf/trial.g.Ns
        self.jmat = np.einsum('k,kij->ij',v,trial.jmats,optimize=True)
        self.jrows = self.jmat.sum(axis=1)
        self.jconstant = .5*self.nu**2*self.jmat.sum()
        self.has_jastrow = bool(np.any(v))
        self.has_backflow = bool(np.any(eta))
        if self.has_backflow:
            b = np.einsum('k,kij->ij',eta,trial.bmats,optimize=True)
            self.bmatrix = b
            self.bweights = b[np.arange(trial.g.Ns)[:,None],trial.btargets]*trial.bvalid

    def sparse_rows(self,occ):
        t = self.trial
        occ = np.asarray(occ,int).reshape(-1,t.nf)
        if not self.has_backflow:
            return occ[:,:,None],np.ones((*occ.shape,1),complex)
        ids = t.btargets[occ]
        filled = np.zeros((len(occ),t.g.Ns),float)
        filled[np.arange(len(occ))[:,None],occ] = 1.
        coeff = self.bweights[occ]*(filled[np.arange(len(occ))[:,None,None],ids]-self.nu)
        coeff[:,:,0] += 1.
        return ids,coeff

    def matrix_rows(self,occ,selected=None):
        """Selected rows of the exact configuration matrix, in given order."""
        if not self.has_backflow:
            rows = occ if selected is None else occ[np.arange(len(occ))[:,None],selected]
            if self.trial.ansatz == 'slater':return self.matrix[rows]
            return self.matrix[rows[:,:,None],occ[:,None,:]]
        if selected is None and self.trial.ansatz=='pfaffian' and self.trial.kernel_backend=='numba':
            from unrestricted_compiled import kernels
            return kernels()[3](self.matrix,self.trial.btargets,self.bweights,self.nu,occ)
        ids,coeff = self.sparse_rows(occ)
        if selected is None:
            ri,rc = ids,coeff
        else:
            ri = ids[np.arange(len(ids))[:,None],selected]
            rc = coeff[np.arange(len(ids))[:,None],selected]
        if self.trial.ansatz == 'slater':
            a = np.einsum('bip,bipa->bia',rc,self.matrix[ri],optimize=True)
        else:
            a = np.zeros((len(ids),ri.shape[1],self.trial.nf),complex)
            for p in range(ri.shape[2]):
                block = self.matrix[ri[:,:,p,None,None],ids[:,None,:,:]]
                a += rc[:,:,p,None]*np.einsum('bijk,bjk->bij',block,coeff,optimize=True)
            if selected is None:
                a = .5*(a-a.swapaxes(1,2))
        return a

    def matrix_logs(self,a):
        if self.trial.ansatz == 'slater':
            sign,ab = np.linalg.slogdet(a)
            return ab+1j*np.angle(sign)
        return self.trial.pfaffian_log(a)

    def jastrow(self,occ):
        if not self.has_jastrow:return np.zeros(len(occ))
        sub = self.jmat[occ[:,:,None],occ[:,None,:]]
        return .5*sub.sum(axis=(1,2))-self.nu*self.jrows[occ].sum(axis=1)+self.jconstant

    def hop_jastrow_delta(self,occ,src,dst):
        if not self.has_jastrow:return np.zeros(len(occ))
        return ((self.jmat[dst[:,None],occ]-self.jmat[src[:,None],occ]).sum(axis=1)
            -self.nu*(self.jrows[dst]-self.jrows[src])
            +.5*(self.jmat[src,src]+self.jmat[dst,dst]-2*self.jmat[src,dst]))

    def logpsi(self,occ):
        occ = np.asarray(occ,int).reshape(-1,self.trial.nf)
        return self.matrix_logs(self.matrix_rows(occ))+self.jastrow(occ)

    def logabspsi(self,occ):
        """Probability-only path: log|Pf(A)| = log|det(A)|/2 exactly.

        Never reconstruct a complex Pfaffian/sign from a determinant. The
        hopping amplitudes and accepted-state phase caches still use Pf(A).
        """
        occ = np.asarray(occ,int).reshape(-1,self.trial.nf)
        _,logabs = np.linalg.slogdet(self.matrix_rows(occ))
        return logabs*(.5 if self.trial.ansatz=='pfaffian' else 1.)+self.jastrow(occ)

    def root_cache(self,occ):
        from unrestricted_fast_updates import RootCache
        return RootCache(self,occ,self.trial.pfaffian_log)


class Metropolis:
    def __init__(self, trial, theta, rng_seed=2026, chains=16, sweep_size=None):
        self.trial, self.rng = trial, np.random.default_rng(rng_seed)
        self.sweep_size = trial.nf if sweep_size is None else int(sweep_size)
        if self.sweep_size < 1 or (sweep_size is not None and self.sweep_size != sweep_size):
            raise ValueError('sweep_size must be a positive integer, or None for Nf')
        self.occ = np.array([np.sort(self.rng.choice(trial.g.Ns,trial.nf,replace=False)) for _ in range(chains)])
        for _ in range(100):
            bad = ~np.isfinite(trial.logpsi(self.occ,theta).real)
            if not np.any(bad):
                break
            self.occ[bad] = [np.sort(self.rng.choice(trial.g.Ns,trial.nf,replace=False)) for _ in range(bad.sum())]
        else:
            raise ValueError('Could not find nonzero initial Markov states')

    def draw(self, theta, samples, burn=32, thin=2, progress=None):
        if getattr(self.trial, 'fused_pf', False):
            from fullpf_kernels import draw
            return draw(self, theta, samples, burn, thin, progress)
        chains = len(self.occ)
        frames = (samples+chains-1)//chains
        prepared = self.trial.prepare(theta)
        cache = prepared.root_cache(self.occ) if self.trial.amplitude_kernel == 'cached' else None
        logp = prepared.logabspsi(self.occ) if cache is None else cache.logs.real.copy()
        total = (burn+frames*thin)*self.sweep_size
        if progress: progress(0,total,f'{chains} chains, {samples} retained samples, burn={burn}, thin={thin}, sweep-size={self.sweep_size}, kernel={self.trial.amplitude_kernel}')
        saved, accepted, attempted = [], 0, 0
        for sweep in range(burn+frames*thin):
            for _ in range(self.sweep_size):
                proposal = self.occ.copy()
                occupied = np.zeros((chains,self.trial.g.Ns),bool)
                occupied[np.arange(chains)[:,None],self.occ] = True
                global_move = np.zeros(chains,bool)
                src,dst = np.empty(chains,int),np.empty(chains,int)
                # A symmetric mixture of single hops and uniform whole-state
                # proposals permits moves across disconnected nodal sectors.
                for b in range(chains):
                    if self.rng.random() < getattr(self.trial,'global_probability',.05):
                        global_move[b] = True
                        proposal[b] = np.sort(self.rng.choice(self.trial.g.Ns,self.trial.nf,replace=False))
                    else:
                        # Same sorted empty-site list and RNG calls as before,
                        # without repeatedly running set membership per chain.
                        empty = np.flatnonzero(~occupied[b])
                        slot = self.rng.integers(self.trial.nf)
                        src[b],dst[b] = proposal[b,slot],self.rng.choice(empty)
                        proposal[b,slot] = dst[b]
                        proposal[b].sort()
                if cache is None:
                    lp = prepared.logabspsi(proposal)
                    delta_logp = lp-logp
                else:
                    local = np.flatnonzero(~global_move)
                    update = cache.propose(local,src[local],dst[local]) if len(local) else None
                    delta_logp = np.empty(chains)
                    if update is not None:
                        with np.errstate(divide='ignore'):
                            delta_logp[local] = np.log(abs(update.ratio))
                    global_ids = np.flatnonzero(global_move)
                    if len(global_ids):
                        delta_logp[global_ids] = prepared.logabspsi(proposal[global_ids])-cache.logs[global_ids].real
                take = np.log(self.rng.random(chains)) < 2*delta_logp
                if cache is None:
                    self.occ[take],logp[take] = proposal[take],lp[take]
                else:
                    if update is not None:cache.accept(update,take[local])
                    replaced = np.flatnonzero(global_move & take)
                    if len(replaced):cache.replace(replaced,proposal[replaced])
                    self.occ = cache.occ
                accepted += int(take.sum()); attempted += chains
                if progress: progress(attempted/chains,total,f'acceptance={accepted/attempted:.3f}, retained={len(saved)*chains}/{samples}')
            if sweep >= burn and (sweep-burn)%thin == 0:
                saved.append(self.occ.copy())
        self.last_kernel_stats = dict(kernel=self.trial.amplitude_kernel,
            ratios=0 if cache is None else cache.ratio_count,
            full_fallbacks=0 if cache is None else cache.fallback_count,
            root_rebuilds=0 if cache is None else cache.rebuild_count)
        if progress: progress(total,total,f'complete: retained={min(len(saved)*chains,samples)}/{samples}, acceptance={accepted/attempted:.3f}, {self.last_kernel_stats}')
        return np.concatenate(saved)[:samples], accepted/attempted


@dataclass
class Evaluation:
    occ: np.ndarray
    logs: np.ndarray
    weights: np.ndarray
    energy: float
    local: np.ndarray
    variance: float
    error: float = 0.
    psi: np.ndarray | None = None
    residual: np.ndarray | None = None
    logscale: float = 0.
    ess: float = 0.


def block_error(values, chains=1):
    # Independent chains and contiguous time blocks; do not treat correlated
    # configurations as independent samples. Keep enough frames per block.
    a = np.asarray(values).real
    frames = len(a)//chains
    a = a[:frames*chains].reshape(frames,chains)
    blocks = min(16,max(1,frames//16))
    means = np.concatenate([part.mean(axis=0) for part in np.array_split(a,blocks,axis=0)])
    return float(means.std(ddof=1)/np.sqrt(len(means))) if len(means)>1 else float('nan')


class InsufficientESS(FloatingPointError):
    def __init__(self,ess,minimum):
        self.ess,self.minimum = ess,minimum
        super().__init__(f'Correlated-sampling ESS {ess:g} below {minimum:g}')


def mc_evaluation(trial, theta, occ, V, chunk, reference=None, chains=1, hop_observer=None, progress=None, min_ess=0., joint=None):
    prepared = trial.prepare(theta)
    if getattr(trial,'fused_pf',False):
        from fullpf_kernels import root_logs
        logs = root_logs(prepared,occ,chunk)
    else:
        logs = np.concatenate([prepared.logpsi(occ[a:a+chunk]) for a in range(0,len(occ),chunk)])
    if reference is None:
        weights = np.full(len(occ),1/len(occ))
    else:
        ratio = 2*(logs.real-reference.logs.real)
        weights = np.exp(ratio-np.max(ratio))
        weights /= weights.sum()
    ess = float(1/np.dot(weights,weights))
    if reference is not None and ess < min_ess:
        # The line search must reject this proposal regardless of its energy.
        # Avoid millions of target amplitudes for a known unusable MC pool.
        raise InsufficientESS(ess,min_ess)
    if joint is None:
        local = trial.local_energies(occ,theta,V,chunk,hop_observer=hop_observer,progress=progress)
    else:
        if (reference is not None or joint.trial is not trial or joint.chunk!=chunk
                or (joint.packed and joint.capacity!=min(len(occ),chunk*trial.pf_threads))
                or not np.array_equal(theta,joint.theta)):
            raise ValueError('A joint derivative pool requires its original unweighted state')
        from fullpf_kernels import local_energies
        local = local_energies(trial,theta,occ,V,chunk,hop_observer,progress,joint=joint)
    energy = float(np.dot(weights,local).real)
    var = float(np.dot(weights,abs(local-energy)**2))
    return Evaluation(occ,logs,weights,energy,local,var,
                      block_error(local,chains) if reference is None else float('nan'),
                      ess=ess)


class ExactProblem:
    def __init__(self, g, nf, V, max_states=200000, hamiltonian=None):
        if comb(g.Ns,nf) > max_states:
            raise ValueError(f'Exact dimension {comb(g.Ns,nf)} exceeds --max-exact-states={max_states}')
        self.H = FixedHamiltonian(g,nf,V,method='sparse') if hamiltonian is None else hamiltonian
        bits = ((self.H.states[:,None] >> np.arange(g.Ns-1,-1,-1,dtype=np.uint64))&1).astype(bool)
        self.occ = np.nonzero(bits)[1].reshape(-1,nf)

    def evaluate(self, trial, theta, chunk=64):
        logs = np.concatenate([trial.logpsi(self.occ[a:a+chunk],theta) for a in range(0,len(self.occ),chunk)])
        shift = float(np.max(logs.real))
        psi = np.exp(logs-shift)
        norm = np.linalg.norm(psi)
        if not np.isfinite(norm) or norm == 0:
            raise FloatingPointError('Zero/nonfinite exact wavefunction')
        psi /= norm
        hp = self.H.operator@psi
        energy = float(np.vdot(psi,hp).real)
        residual = hp-energy*psi
        local = np.zeros(len(psi),complex)
        np.divide(hp,psi,out=local,where=abs(psi)>0)
        return Evaluation(self.occ,logs,abs(psi)**2,energy,local,float(np.vdot(residual,residual).real),
                          psi=psi,residual=residual,logscale=-shift-np.log(norm),
                          ess=float(1/np.sum(abs(psi)**4)))


def energy_gradient(trial, theta, ev, chunk=64, store_jacobian=False, max_jacobian_mib=4096, progress=None,real_jacobian=False):
    """BFGS streams O(chunk*P); SR explicitly stores O(samples*P).

    Stored SR columns are normalized amplitude derivatives (exact mode) or
    sqrt(weight) times centered log derivatives (MC mode). Both give Re D^H D.
    """
    shape = (len(ev.occ),trial.nparam)
    nbytes = int(np.prod(shape))*16
    if store_jacobian and nbytes > max_jacobian_mib*2**20:
        raise MemoryError(f'SR Jacobian needs {nbytes/2**20:.1f} MiB; increase --max-jacobian-mib or reduce samples')
    jac = (np.empty((2*shape[0],shape[1]),float) if real_jacobian else np.empty(shape,complex)) if store_jacobian else None
    grad = np.zeros(trial.nparam)
    mean = np.zeros(trial.nparam,complex)
    peak_block = 0
    # Center the complex MC local energy, including its finite-pool imaginary
    # mean. Otherwise an arbitrary global wavefunction phase acquires a force.
    local_mean = ev.weights@ev.local if ev.psi is None else ev.energy
    if progress: progress(0,len(ev.occ),'analytic derivatives')
    for a in range(0,len(ev.occ),chunk):
        sl = slice(a,min(a+chunk,len(ev.occ)))
        if ev.psi is not None:
            d = trial.amplitude_derivatives(ev.occ[sl],theta,ev.psi[sl],ev.logscale)
            grad += 2*np.real(d.conj().T@ev.residual[sl])
            mean += ev.psi[sl].conj()@d
        else:
            o = trial.logderivatives(ev.occ[sl],theta)
            grad += 2*np.real(o.conj().T@(ev.weights[sl]*(ev.local[sl]-local_mean)))
            mean += ev.weights[sl]@o
            d = np.sqrt(ev.weights[sl,None])*o
        peak_block = max(peak_block,d.nbytes)
        if jac is not None:
            if real_jacobian:
                jac[sl] = d.real
                jac[a+shape[0]:min(a+chunk,shape[0])+shape[0]] = d.imag
            else:jac[sl] = d
        if progress: progress(min(a+chunk,len(ev.occ)),len(ev.occ),'analytic derivatives')
    if jac is not None:
        # Center in blocks: avoid a second full samples-by-parameters array.
        for a in range(0,len(ev.occ),chunk):
            sl = slice(a,min(a+chunk,len(ev.occ)))
            factor = ev.psi[sl] if ev.psi is not None else np.sqrt(ev.weights[sl])
            correction = factor[:,None]*mean
            if real_jacobian:
                jac[sl] -= correction.real
                jac[a+shape[0]:min(a+chunk,shape[0])+shape[0]] -= correction.imag
            else:jac[sl] -= correction
    return grad,jac,{'jacobian_bytes':0 if jac is None else jac.nbytes,
                     'derivative_block_bytes':peak_block,'gradient_bytes':grad.nbytes}


def _wide_pf_sample_pilot(jac,p,rows):
    """Conservative region where a large complex Gram may be wasteful."""
    from fullpf_sr import PfDesign
    return isinstance(jac,PfDesign) and p>=40000 and rows>=8192 and p>=2.5*rows


def sr_direction(jac, gradient, shift=.05, tol=1e-6, maxiter=100, adaptive=True,
                 solver='cg',dual_max_rows=2048,progress=None,sample_force=None,
                 preconditioner='auto',precondition_rank=64,mixed_until=0,mixed_max_mib=None,
                 parameter_row_rank=0,mixed_dual=False):
    """Solve SR with checked residuals and, on failure, stronger damping.

    A fixed absolute shift can disappear numerically when rare near-node
    samples produce very large log derivatives. Relative diagonal damping
    regularizes the corresponding correlation matrix without a dense metric.
    Every change is reported; the requested CG tolerance is never relaxed.
    """
    finite = jac.finite() if hasattr(jac, 'finite') else np.all(np.isfinite(jac))
    if not finite or not np.all(np.isfinite(gradient)):
        raise FloatingPointError('Nonfinite SR derivatives/force; checkpoint is preserved')
    if solver not in ('cg','auto','woodbury'):raise ValueError(solver)
    if getattr(jac,'cg_only',False):
        if solver=='woodbury':
            raise ValueError('Packed derivatives support checked CG only')
        solver = 'cg'
    if not isinstance(mixed_until,(int,np.integer)) or not 0<=mixed_until<=3*maxiter:
        raise ValueError('Early mixed SR iterations must be in [0,3*maxiter]')
    if not isinstance(parameter_row_rank,(int,np.integer)) or not 0<=parameter_row_rank<=512:
        raise ValueError('Parameter-row SR rank must be between 0 and 512')
    if preconditioner not in ('auto','diagonal','sample-lowrank') or precondition_rank < 1:
        raise ValueError('Invalid SR preconditioner/rank')
    p = len(gradient)
    real_design = not np.iscomplexobj(jac)
    rows = len(jac) if real_design else 2*len(jac)
    compact = hasattr(jac, 'primal_direction')
    use_dual = solver=='woodbury' or (solver=='auto' and rows<=dual_max_rows
                                      and (rows<p if compact else 4*rows<p))
    fallback_reason = None
    if compact and solver=='auto' and p <= min(rows, 2*dual_max_rows, 8192):
        # The holomorphic representation needs only a half-width complex
        # factor. Avoid hundreds of badly conditioned parameter CG iterations.
        try:
            direction,info=jac.primal_direction(gradient,shift,tol,progress)
            if mixed_until:info.update(sr_mixed_iterations_requested=mixed_until,sr_mixed_iterations_used=0,
                                       sr_mixed_skip_reason='direct_primal_solver')
            if mixed_dual:info.update(sr_mixed_dual_used=False,sr_mixed_dual_fallback='direct_primal_solver')
            return direction,info
        except (np.linalg.LinAlgError,FloatingPointError) as error:
            fallback_reason = str(error)
            if progress:progress(0,1,'Compact Cholesky guard: falling back to checked CG')
    if use_dual:
        from unrestricted_sr import woodbury_direction
        design = jac if real_design else np.concatenate([jac.real,jac.imag])
        try:
            direction,info=woodbury_direction(design,gradient,shift,tol,progress,sample_force=sample_force)
            if mixed_until:info.update(sr_mixed_iterations_requested=mixed_until,sr_mixed_iterations_used=0,
                                       sr_mixed_skip_reason='direct_woodbury_solver')
            if mixed_dual:info.update(sr_mixed_dual_used=False,sr_mixed_dual_fallback='direct_woodbury_solver')
            return direction,info
        except (np.linalg.LinAlgError,FloatingPointError) as error:
            fallback_reason = str(error)
            if progress:progress(0,1,'Woodbury accuracy guard: falling back to parameter CG')
    mixed_dual_fallback = 'not_eligible_for_sample_factor' if mixed_dual else None
    if mixed_dual and sample_force is not None and rows<p and rows>dual_max_rows:
        from unrestricted_sr import mixed_dual_direction,sample_cg_direction
        # A wide holomorphic Jacobian can have a very well-conditioned
        # sample-space system. Building its entire Gram would then cost
        # far more than solving it. Try a bounded exact CG pilot only
        # for this layout; the same original residual is mandatory.
        wide_pilot=_wide_pf_sample_pilot(jac,p,rows)
        if wide_pilot:
            try:
                direction,info=sample_cg_direction(jac,gradient,sample_force,shift,tol,maxiter,
                    precondition_rank,progress,iteration_limit=min(96,maxiter))
                info.update(sr_mixed_dual_used=False,sr_mixed_dual_fallback='wide_holomorphic_exact_pilot',
                    sr_mixed_iterations_requested=mixed_until,sr_mixed_iterations_used=0,
                    sr_mixed_skip_reason='wide_holomorphic_exact_pilot')
                return direction,info
            except (ValueError,MemoryError,np.linalg.LinAlgError,FloatingPointError,TypeError):
                if progress:progress(0,1,'Wide exact SR pilot did not converge; trying mixed factor')
        try:
            return mixed_dual_direction(jac,gradient,sample_force,shift,tol,mixed_max_mib,
                                        progress=progress)
        except (ValueError,MemoryError,np.linalg.LinAlgError,FloatingPointError,TypeError) as error:
            mixed_dual_fallback=str(error)
            if progress:progress(0,1,'Mixed direct SR guard: using original checked CG')
    sample_fallback = None
    mixed_retry = None
    sample_initial = None
    sample_initial_residual = None
    sample_iterations_before_fallback = None
    if (preconditioner != 'diagonal' and sample_force is not None and rows < p
            and (rows >= 4096 or (solver == 'auto' and rows > dual_max_rows)
                 or preconditioner == 'sample-lowrank' or getattr(jac,'cg_only',False))):
        from unrestricted_sr import sample_cg_direction,SampleSRConvergenceError
        design = jac if real_design else np.concatenate([jac.real,jac.imag])
        try:
            if mixed_until:
                try:
                    direction,info=sample_cg_direction(design,gradient,sample_force,shift,tol,
                        maxiter,precondition_rank,progress,mixed_until,mixed_max_mib)
                except (ValueError,np.linalg.LinAlgError,FloatingPointError,MemoryError,TypeError) as error:
                    # A failed inexact attempt is never permission to modify
                    # the physical damping. Retry the original exact sample
                    # solver at precisely the same requested shift.
                    mixed_retry=str(error)
                    if progress:progress(0,1,'Mixed SR accuracy guard: retrying exact sample CG')
                    direction,info=sample_cg_direction(design,gradient,sample_force,shift,tol,
                        maxiter,precondition_rank,progress)
                    info.update(sr_mixed_iterations_requested=mixed_until,sr_mixed_iterations_used=0,
                                sr_mixed_retry_exact=mixed_retry)
            else:
                direction,info=sample_cg_direction(design,gradient,sample_force,shift,tol,
                    maxiter,precondition_rank,progress)
            info['sr_woodbury_fallback'] = fallback_reason
            if mixed_dual:info.update(sr_mixed_dual_used=False,sr_mixed_dual_fallback=mixed_dual_fallback)
            return direction,info
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as error:
            sample_fallback = str(error)
            if isinstance(error,SampleSRConvergenceError):
                sample_iterations_before_fallback = error.iterations
            if (isinstance(error,SampleSRConvergenceError)
                    and np.isfinite(error.residual) and error.residual<1.
                    and error.direction.shape==gradient.shape and np.isfinite(error.direction).all()):
                sample_initial = error.direction
                sample_initial_residual = error.residual
            if progress:
                progress(0,1,'Sample CG accuracy guard: continuing in parameter CG' if sample_initial is not None
                         else 'Sample CG accuracy guard: falling back to parameter CG')
    row_fallback = None
    row_initial = None
    if parameter_row_rank and real_design:
        from unrestricted_sr import parameter_row_cg_direction, SampleSRConvergenceError
        try:
            direction,info=parameter_row_cg_direction(jac,gradient,shift,tol,maxiter,
                parameter_row_rank,mixed_max_mib,progress,x0=sample_initial,mixed_until=mixed_until)
            info.update(sr_parameter_row_rank_requested=parameter_row_rank,
                        sr_sample_fallback=sample_fallback,sr_woodbury_fallback=fallback_reason)
            if mixed_dual:info.update(sr_mixed_dual_used=False,sr_mixed_dual_fallback=mixed_dual_fallback)
            return direction,info
        except (ValueError,MemoryError,np.linalg.LinAlgError,FloatingPointError,TypeError) as error:
            row_fallback=str(error)
            if (isinstance(error,SampleSRConvergenceError) and np.isfinite(error.residual)
                    and error.residual<1. and error.direction.shape==gradient.shape
                    and np.isfinite(error.direction).all()):
                row_initial=error.direction
            if progress:progress(0,1,'Parameter-row accuracy guard: continuing at requested shift')
    count = [0]
    def callback(_):
        count[0] += 1
        if progress:progress(count[0],float('inf'),f'SR CG iterations={count[0]}')
    if hasattr(jac, 'norms'):
        metric_diagonal = jac.norms(0)
    else:
        metric_diagonal = np.einsum('ij,ij->j',jac,jac) if real_design else (
            np.einsum('ij,ij->j',jac.real,jac.real)+np.einsum('ij,ij->j',jac.imag,jac.imag))
    if not np.all(np.isfinite(metric_diagonal)):
        raise FloatingPointError('SR metric diagonal overflow; checkpoint is preserved')
    target = tol*(1+1e-3)+1e-12
    attempts = [(shift,0.,maxiter),(shift,0.,3*maxiter)]
    if adaptive:
        attempts += [(shift*10**k,10.**(k-4),max(3*maxiter,min(100,2*p)))
                     for k in range(1,5)]
    direction, first_info, first_residual, fixed_residual = None, None, None, None
    for attempt,(effective_shift,relative_shift,budget) in enumerate(attempts):
        regularizer = effective_shift+relative_shift*metric_diagonal
        diagonal = metric_diagonal+regularizer
        # Re(D^H z)=Re(D^T z*) avoids copying/conjugating the full Jacobian.
        def mv(v):
            return (jac.T@(jac@v) if real_design else np.real(jac.T@np.conj(jac@v)))+regularizer*v
        op = LinearOperator((p,p),matvec=mv,dtype=float)
        pre = LinearOperator((p,p),matvec=lambda v:v/np.maximum(diagonal,1e-15),dtype=float)
        # Reuse the original solve only when its regularization is unchanged.
        x0 = (row_initial if row_initial is not None else sample_initial) if attempt == 0 else direction if attempt == 1 else None
        direction,info = cg(op,gradient,M=pre,x0=x0,rtol=tol,atol=0.,
                            maxiter=budget,callback=callback)
        if first_info is None:
            first_info = int(info)
        residual = float(np.linalg.norm(mv(direction)-gradient)/max(1e-30,np.linalg.norm(gradient)))
        if first_residual is None:
            first_residual = residual
        if attempt <= 1:
            fixed_residual = residual
        # SciPy can report maxiter despite convergence on the final iteration.
        if info >= 0 and np.isfinite(residual) and residual <= target:
            if progress:progress(1,1,f'SR CG complete: iterations={count[0]}, residual={residual:.3g}')
            info_out=dict(cg_iterations=count[0],cg_info=0,cg_solver_info=int(info),
                sr_solver_used='cg',sr_cg_space='parameter',sr_preconditioner='diagonal',
                sr_sample_fallback=sample_fallback,sr_woodbury_fallback=fallback_reason,
                sr_sample_warm_start=sample_initial is not None,
                sr_sample_initial_relative_residual=sample_initial_residual,
                sr_sample_iterations_before_fallback=sample_iterations_before_fallback,
                cg_first_info=first_info,cg_retried=attempt>0,cg_relative_residual=residual,
                cg_first_relative_residual=first_residual,sr_fixed_shift_relative_residual=fixed_residual,
                sr_regularization_retries=max(0,attempt-1),sr_shift_effective=effective_shift,
                sr_relative_shift=relative_shift,sr_shift_requested=shift)
            if parameter_row_rank:
                info_out.update(sr_parameter_row_rank_requested=parameter_row_rank,sr_parameter_row_fallback=row_fallback,
                                sr_parameter_row_warm_start=row_initial is not None)
            if mixed_until:
                info_out.update(sr_mixed_iterations_requested=mixed_until,sr_mixed_iterations_used=0,
                                sr_mixed_skip_reason='exact_parameter_solver',
                                sr_mixed_retry_exact=mixed_retry)
            if mixed_dual:info_out.update(sr_mixed_dual_used=False,sr_mixed_dual_fallback=mixed_dual_fallback)
            return direction,info_out
    raise RuntimeError(f'SR CG failed after adaptive damping: info={info}, '
                       f'relative residual={residual:g}; checkpoint is preserved; '
                       'resume with larger --cg-maxiter or --sr-shift')


class FiniteDepthBFGS:
    """Identity-initialized BFGS, restarted every depth accepted steps.

    Two-loop recursion stores vectors, never a P-by-P matrix. This is a
    finite-cycle restart, matching the paper, rather than a sliding window.
    Secants are computed on the SAME sample pool to limit MC difference noise.
    """
    def __init__(self, depth):
        if depth < 1:
            raise ValueError('BFGS depth must be >=1')
        self.depth,self.history,self.steps = int(depth),[],0
        self.step_scale,self.reject_streak = 1.,0
        self.validation_fraction = 0.

    def record_step(self,accepted,used_scale,restart_after=3):
        """Remember a usable line-search scale; preserve history on one miss."""
        if accepted:
            self.step_scale = min(1.,max(1e-12,used_scale*1.5))
            self.reject_streak = 0
            return False
        self.step_scale = min(1.,max(1e-12,used_scale*.5))
        self.reject_streak += 1
        if self.reject_streak>=restart_after:
            self.history.clear();self.steps = 0;self.reject_streak = 0
            return True
        return False

    @property
    def nbytes(self):
        return sum(s.nbytes+y.nbytes for s,y in self.history)

    def direction(self, gradient):
        q = gradient.copy()
        alpha = []
        for s,y in reversed(self.history):
            rho = 1/np.dot(s,y)
            a = rho*np.dot(s,q)
            q -= a*y
            alpha.append(a)
        for (s,y),a in zip(self.history,reversed(alpha)):
            q += s*(a-np.dot(y,q)/np.dot(s,y))
        return q

    def update(self, s, y):
        curvature = float(np.dot(s,y))
        valid = curvature > max(1e-14,1e-8*np.linalg.norm(s)*np.linalg.norm(y))
        if valid:
            self.history.append((s.copy(),y.copy()))
        self.steps += 1
        peak_bytes = self.nbytes
        reset = self.steps % self.depth == 0
        if reset:
            self.history.clear()
        return {'bfgs_curvature':curvature,'bfgs_secant_accepted':bool(valid),
                'bfgs_reset':reset,'bfgs_history_bytes':peak_bytes}
