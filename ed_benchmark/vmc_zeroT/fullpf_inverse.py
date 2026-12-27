"""Low-memory real SR with an exact inverse per sampled configuration.

The F derivative is upper(R.T @ inv.T @ R). The spinless bond backflow
map R has at most five coefficients per particle. Keep that map and the
strict upper triangle of inv.T, then reconstruct one row at a time.
No reduced precision, rank truncation, amplitude cutoff or new shift.
"""
import numpy as np
from fullpf_kernels import _map,jit
from fullpf_packed import PackedDesign
from fullpf_sr import PfDesign,_design_array


@jit
def _expand(z, c, x, sites, coef, tmp):
    """Recover the analytic F block. Inputs are in original particle order."""
    ns,n = len(sites),len(x)
    z[:] = 0.
    if coef.shape[1]==1:
        pos = 0
        for i in range(n):
            a = x[i]
            for j in range(i+1,n):
                b = x[j]
                if a < b:
                    z[a*(2*ns-a-1)//2+b-a-1] = c[pos]
                else:
                    z[b*(2*ns-b-1)//2+a-b-1] = -c[pos]
                pos += 1
        return
    for i in range(n):
        tmp[:] = 0.
        base = i*(2*n-i-1)//2-i-1
        for j in range(n):
            if i == j:
                continue
            value = c[base+j] if i<j else -c[j*(2*n-j-1)//2+i-j-1]
            for t in range(coef.shape[1]):
                tmp[sites[x[j],t]] += value*coef[j,t]
        for t in range(coef.shape[1]):
            v = coef[i,t]
            if v != 0.:
                a = sites[x[i],t]
                k = a*(2*ns-a-1)//2-a-1
                for j in range(a+1,ns):
                    z[k+j] += v*tmp[j]


@jit
def _apply(occ,sites,coef,c,first,stop,x,transpose):
    ns = len(sites)
    n = ns*(ns-1)//2
    out = np.zeros(n if transpose else stop-first,np.complex128)
    tmp,z = np.empty(ns,np.complex128),np.empty(n,np.complex128)
    for b in range(first,stop):
        _expand(z,c[b],occ[b],sites,coef[b],tmp)
        if transpose:
            v = x[b]
            for k in range(n):
                out[k] += v*z[k]
        else:
            out[b-first] = np.dot(z,x)
    return out


@jit
def _decode(occ,sites,coef,c,start,z):
    tmp = np.empty(len(sites),np.complex128)
    for i in range(len(z)):
        b = start+i
        _expand(z[i],c[b],occ[b],sites,coef[b],tmp)


class InverseDesign(PackedDesign):
    """Share centering, real parameter ordering, scaling and checked CG."""

    def __init__(self,trial,theta,ev,chunk,max_mib,scratch):
        m,nf = ev.occ.shape
        self.n = n = trial.norb
        self.shape = (2*m,trial.nparam)
        self.threads = trial.pf_threads if m*n >= 2**18 else 1
        self.ranges = [(int(a[0]),int(a[-1])+1) for a in np.array_split(np.arange(m),min(8,m))]
        self.chunk = chunk
        self.occ = np.array(ev.occ,dtype=np.int64,order='C',copy=True)
        self.sites = trial.btargets.copy()
        width = self.sites.shape[1] if trial.prepare(theta).has_backflow else 1
        self.sqrtw = np.sqrt(ev.weights)
        self.mean = np.zeros(n,complex)
        self.scale = np.ones(trial.nparam)
        self.small = PfDesign(np.empty((m,trial.nb),complex),np.empty((m,trial.nj)),0)
        self.max_bytes = max_mib*2**20
        ntri = nf*(nf-1)//2
        self.nbytes = self.small.nbytes + sum(v.nbytes for v in
            (self.occ,self.sites,self.sqrtw,self.mean,self.scale)) + 16*m*(nf*width+ntri)
        if self.nbytes>self.max_bytes:
            raise MemoryError(f'Inverse Jacobian needs {self.nbytes/2**20:.1f} MiB')
        self.factors = _design_array(m,ntri,scratch)
        self.coef = np.empty((m,nf,width),complex)
        self.dense = {}

    def save_fallback(self,b,row):
        """Unsafe roots use full dense derivatives even during replay."""
        if self.nbytes+row.nbytes>self.max_bytes:
            raise MemoryError('Inverse SR dense fallback exceeded the Jacobian memory budget')
        self.nbytes += row.nbytes
        self.factors[b] = 0.
        self.coef[b] = 0.
        self.dense[b] = row.copy()

    def finite(self):
        return (self.small.finite() and np.isfinite(self.mean).all()
                and all(np.isfinite(v).all() for v in self.dense.values())
                and all(np.isfinite(self.factors[a:a+128]).all() and
                        np.isfinite(self.coef[a:a+128]).all()
                        for a in range(0,len(self.occ),128)))

    def _partial(self,x,transpose):
        def work(bounds):
            return _apply(self.occ,self.sites,self.coef,self.factors,*bounds,x,transpose)
        blocks = _map(work,self.ranges,self.threads)
        result = sum(blocks) if transpose else np.concatenate(blocks)
        for i,z in self.dense.items():
            if transpose:
                result += z*x[i]
            else:
                result[i] = z@x
        return result

    def _blocks(self):
        for start in range(0,len(self.occ),self.chunk):
            sl = slice(start,min(start+self.chunk,len(self.occ)))
            z = np.empty((sl.stop-start,self.n+self.small.z.shape[1]),complex)
            _decode(self.occ,self.sites,self.coef,self.factors,start,z[:,:self.n])
            for i,row in self.dense.items():
                if start <= i < sl.stop:
                    z[i-start,:self.n] = row
            z[:,:self.n] -= self.mean
            z[:,:self.n] *= self.sqrtw[sl,None]
            z[:,self.n:] = self.small.z[sl]
            yield sl,PfDesign(z,self.small.j[sl].copy(),self.n)
