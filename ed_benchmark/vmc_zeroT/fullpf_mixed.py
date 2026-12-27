"""Number-projected pair order without a single center-of-mass momentum.

Retain each ket origin until projection. A separate set of entire chains
evaluates the mode chosen on the discovery set. The operator basis can
cover a list of momenta or every translated bond on the physical torus.
"""
from fractions import Fraction
from pathlib import Path
import hashlib

import numpy as np
from scipy.linalg import eigh

from fullpf_order import _errors,distances
from fullpf_seeds import K,KP,M,spectrum
from fullpf_vertex import vertex


def momenta(g,names):
    allowed = spectrum(g)[0]
    if list(names)==['all']:
        return allowed.copy()
    choices = dict(gamma=(0.,0.),k=K,kprime=KP,m1=M[0],m2=M[1],m3=M[2])
    ids = []
    for name in names:
        if name in choices:
            q = np.asarray(choices[name])
        else:
            try:
                q = np.asarray([float(Fraction(x)) for x in name.split(',')])
                if q.shape!=(2,):
                    raise ValueError
            except (ValueError,ZeroDivisionError,OverflowError) as exc:
                raise ValueError(f'Unknown mixed pairing momentum {name!r}') from exc
        d = allowed-q
        indices = np.flatnonzero(np.max(abs(d-np.rint(d)),axis=1)<1.e-10)
        if len(indices)!=1:
            raise ValueError(f'Pairing momentum {name!r} not on this physical torus')
        if indices[0] in ids:
            raise ValueError('Duplicate pairing momentum')
        ids.append(indices[0])
    if not ids:
        raise ValueError('Choose at least one momentum or all')
    return allowed[ids]


def _top(h):
    h = .5*(h+h.conj().T)
    eig,vec = eigh(h,subset_by_index=(len(h)-1,len(h)-1),overwrite_a=True)
    v = vec[:,0]
    v *= np.exp(-1j*np.angle(v[np.argmax(abs(v))]))
    return float(eig[0]),v


def discover(raw,phase):
    """raw[R,a,T,b] is an unbiased estimate of the pair matrix divided by Nc."""
    nc,nb = raw.shape[:2]
    nq = len(phase)
    if nq==nc:
        # A unitary Fourier transformation cannot change the eigenvalues.
        value,vec = _top(nc*raw.reshape(nc*nb,-1))
        profile = np.sqrt(nc)*vec.reshape(nc,nb)
        coeff = (phase@profile)/nc
    else:
        # H[(p,a),(q,b)] = sum exp(i p.R-i q.T) raw[R,a,T,b].
        left = (phase@raw.reshape(nc,-1)).reshape(nq*nb,nc,nb)
        h = (phase.conj()@left).reshape(nq*nb,nq*nb)
        value,vec = _top(h)
        coeff = vec.reshape(nq,nb)
        profile = phase.conj().T@coeff
    if not np.isclose(np.linalg.norm(profile)**2,nc,atol=1.e-9,rtol=1.e-9):
        raise ValueError('Bad normalization in the mixed pairing basis')
    return value,coeff,profile


def curve(raw,profile,dr):
    """Sum over ket origins, with translated bra and ket form factors."""
    tmp = np.einsum('ratb,tb->rat',raw,profile)
    values = np.einsum('ra,rat->rt',profile.conj(),tmp)
    out = np.zeros(len(profile),complex)
    np.add.at(out,dr.ravel(),values.ravel())
    return out


def mode_digest(signature,q,coeff,labels):
    digest = hashlib.sha256()
    for data in (signature,q,coeff,labels):
        digest.update(np.ascontiguousarray(data).tobytes())
    return digest.hexdigest()


class MixedOrder:
    def __init__(self,g,bonds,dr,labels,chains,threads,settings):
        self.g,self.bonds,self.dr = g,bonds,dr
        self.nc,self.nb = bonds.shape[:2]
        self.labels = np.asarray(labels)
        self.independent = bool(settings.get('independent',False))
        self.sampling_seed = settings.get('sampling_seed')
        if self.independent and (not settings.get('reference') or self.sampling_seed is None):
            raise ValueError('Independent chains require a frozen reference and a fresh seed')
        self.discovery_seed = None if self.sampling_seed is None else str(self.sampling_seed)
        self.split = 0 if self.independent else chains//2
        self.workers = min(threads,chains if self.independent else self.split)
        self.signature = np.asarray(settings['signature'],float)
        self.peak = None
        self.profile = None
        self.coeff = None
        self.reference = settings.get('reference')
        self.valid = np.empty((chains-self.split,self.nc),complex)
        self.shape = (self.nc,self.nb,self.nc,self.nb)
        # Limit extra matrices. This budget excludes the standard single-Q
        # analysis and eigensolver/BLAS workspaces.
        row_bytes = (self.nc*self.nb)**2*np.dtype(complex).itemsize
        budget = settings.get('max_mib',2048)*2**20
        if budget<=0 or not np.isfinite(budget):
            raise ValueError('Set a positive mixed matrix budget')
        self.workers = min(self.workers,max(0,int(budget//row_bytes)-2))
        if self.workers<1 or 6*row_bytes>budget:
            raise MemoryError(f'Mixed pair matrices require about {6*row_bytes/2**20:.1f} MiB')
        if self.reference:
            with np.load(self.reference,allow_pickle=False) as z:
                self.q,self.coeff = z['q'].copy(),z['coeff'].copy()
                self.discovery_seed = str(z['discovery_seed']) if 'discovery_seed' in z else ''
                if self.independent and (not self.discovery_seed or
                                         self.discovery_seed==str(self.sampling_seed)):
                    raise ValueError('Independent projection needs a known, distinct discovery seed')
                if (not np.array_equal(z['labels'],self.labels) or z['signature'].shape!=self.signature.shape
                        or not np.allclose(z['signature'],self.signature,rtol=0.,atol=1.e-12)):
                    raise ValueError('Mixed mode has different bond labels or physical parameters')
            if (self.q.ndim!=2 or self.q.shape[1]!=2 or self.coeff.shape!=(len(self.q),self.nb)
                    or not np.isfinite(self.q).all() or not np.isfinite(self.coeff).all()
                    or not np.isclose(np.linalg.norm(self.coeff),1.,rtol=1.e-10,atol=1.e-10)):
                raise ValueError('Invalid reference pair mode')
            # A frozen reference may be reused at a different size only
            # if every momentum is still allowed. No remapping or pruning.
            momenta(g,[f'{x},{y}' for x,y in self.q])
        else:
            self.q = momenta(g,settings['momenta'])
        self.phase = np.exp(2j*np.pi*self.q@np.asarray(g.reps).T)
        if self.reference:
            self.profile = self.phase.conj().T@self.coeff

    def accumulate(self,run,chains):
        from fullpf_kernels import _map
        discovery = None if self.reference else np.zeros(self.shape,complex)
        regular = []
        def batch(i):
            raw = None if self.reference and i<self.split else np.zeros(self.shape,complex)
            normal = run(i,raw)
            return normal,raw
        for lo,hi in ((0,self.split),(self.split,chains)):
            for start in range(lo,hi,self.workers):
                ids = list(range(start,min(start+self.workers,hi)))
                group = _map(batch,ids,self.workers)
                for i,(normal,raw) in zip(ids,group):
                    regular.append(normal)
                    if i < self.split:
                        if discovery is not None:
                            discovery += raw
                    else:
                        self.valid[i-self.split] = curve(raw,self.profile,self.dr)
                del group,raw
            if lo==0 and discovery is not None:
                discovery /= self.split
                self.peak,self.coeff,self.profile = discover(discovery,self.phase)
                discovery = None
        return regular

    def write(self,out,spatial):
        from run_unrestricted_vmc import write_csv
        radial,far = distances(self.g,self.bonds)
        tail = self.valid
        if not np.isfinite(tail).all():
            raise FloatingPointError('Nonfinite held-out mixed pairing curve')
        values = tail.real.sum(axis=1)
        vals_far = tail.real[:,far].mean(1) if far.any() else None
        wk,normal,conn = vertex(spatial[self.split:],self.bonds,self.dr,self.profile,
                                np.ones(self.nc),tail,far)
        weights = np.linalg.norm(self.coeff,axis=1)**2
        digest = mode_digest(self.signature,self.q,self.coeff,self.labels)
        summary = dict(sc_mixed_lambda_train=self.peak,sc_mixed_lambda_cv=float(values.mean()),
                       sc_mixed_lambda_cv_error=float(_errors(values)),
                       sc_mixed_m2_cv=float(values.mean()/self.nc),
                       sc_mixed_m2_cv_error=float(_errors(values)/self.nc),
                       sc_mixed_far_cv=None if vals_far is None else float(vals_far.mean()),
                       sc_mixed_far_cv_error=None if vals_far is None else float(_errors(vals_far)),
                       sc_mixed_heldout_chains=len(values),sc_mixed_dimension=int(self.coeff.size),
                       sc_mixed_reference=self.reference is not None,
                       sc_mixed_independent=self.independent,
                       sc_mixed_discovery_seed=self.discovery_seed,
                       sc_mixed_sampling_seed=self.sampling_seed,
                       sc_mixed_mode_sha256=digest,sc_mixed_q=self.q.tolist(),
                       sc_mixed_q_weights=weights.tolist(),sc_mixed_status='finite_size_only')
        summary.update({name.replace('sc_','sc_mixed_',1):value for name,value in wk.items()})
        write_csv(Path(out)/'mixed_pair_spectrum.csv',[
            dict(q1=a,q2=b,weight=w) for (a,b),w in zip(self.q,weights)])
        write_csv(Path(out)/'mixed_pair_distance.csv',[
            dict(d1=a,d2=b,distance=radial[i],far=far[i],real=tail[:,i].real.mean(),
                 error=_errors(tail[:,i].real),wick_real=normal[i],vertex_real=conn[i])
            for i,(a,b) in enumerate(self.g.reps)])
        np.savez_compressed(Path(out)/'mixed_pair_mode.npz',q=self.q,coeff=self.coeff,labels=self.labels,
                            discovery_seed='' if self.discovery_seed is None else str(self.discovery_seed),
                            profile=self.profile,reps=self.g.reps,heldout=tail,signature=self.signature)
        return summary
