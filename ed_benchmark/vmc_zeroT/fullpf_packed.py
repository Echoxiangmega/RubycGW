"""Exact structural-zero compression for CG on large Pfaffian pools.

For a configuration X the F derivative is upper(R_X.T C_X R_X). Thus a
column of R_X that has no support cannot contribute to either leg. Keep the
entire upper triangle on the active sites, even when some entries vanish.
Subtract the dense mean during matvecs. No magnitude threshold or change
to the variational coordinates is involved.
"""
import numpy as np
from scipy.sparse.linalg import LinearOperator
from fullpf_kernels import jit, _map
from fullpf_sr import PfDesign, _design_array


@jit
def _transfer(sites, sizes, ptr, values, start, z, packing):
    ns = sites.shape[1]
    for r in range(len(z)):
        b = start+r
        pos = ptr[b]
        for i in range(sizes[b]):
            a = sites[b,i]
            base = a*(2*ns-a-1)//2-a-1
            for j in range(i+1,sizes[b]):
                k = base+sites[b,j]
                if packing:
                    values[pos] = z[r,k]
                else:
                    z[r,k] = values[pos]
                pos += 1
        if pos != ptr[b+1]:
            raise RuntimeError('Invalid Pfaffian derivative row length')


@jit
def _apply(sites, sizes, ptr, values, first, stop, x, transpose):
    ns = sites.shape[1]
    out = np.zeros(ns*(ns-1)//2 if transpose else stop-first,np.complex128)
    for b in range(first,stop):
        pos = ptr[b]
        y = 0j
        for i in range(sizes[b]):
            a = sites[b,i]
            base = a*(2*ns-a-1)//2-a-1
            if transpose:
                for j in range(i+1,sizes[b]):
                    out[base+sites[b,j]] += x[b]*values[pos]
                    pos += 1
            else:
                for j in range(i+1,sizes[b]):
                    y += x[base+sites[b,j]]*values[pos]
                    pos += 1
        if not transpose:
            out[b-first] = y
    return out


class PackedDesign:
    dtype = np.dtype(float)
    cg_only = True

    def __init__(self, trial, theta, ev, chunk, max_mib, scratch):
        m, ns = len(ev.occ), trial.g.Ns
        n = self.n = trial.norb
        self.shape = (2*m,trial.nparam)
        self.chunk = chunk
        self.threads = getattr(trial,'pf_threads',1)
        self.ranges = [(int(x[0]),int(x[-1])+1) for x in
                       np.array_split(np.arange(m),min(m,8))]
        self.sites = np.empty((m,ns),np.int32)
        self.sizes = np.empty(m,np.int64)
        prepared = trial.prepare(theta)
        for k,x in enumerate(ev.occ):
            # Include every possible target of a nonzero backflow channel.
            ids = np.unique(trial.btargets[x]) if prepared.has_backflow else np.unique(x)
            self.sites[k,:len(ids)] = ids
            self.sizes[k] = len(ids)
        self.ptr = np.r_[0,np.cumsum(self.sizes*(self.sizes-1)//2)]
        if self.ptr[-1] < 2**20:
            # Below 16 MiB, launching a thread pool per CG matvec dominates.
            self.threads = 1
        self.sqrtw = np.sqrt(ev.weights)
        self.mean = np.zeros(n,dtype=complex)
        self.scale = np.ones(trial.nparam)
        self.small = PfDesign(np.empty((m,trial.nb),complex),np.empty((m,trial.nj)),0)
        self.nbytes = int(self.ptr[-1])*16+self.small.nbytes+sum(x.nbytes for x in
            (self.sites,self.sizes,self.ptr,self.sqrtw,self.mean,self.scale))
        if self.nbytes > max_mib*2**20:
            raise MemoryError(f'Packed Jacobian needs {self.nbytes/2**20:.1f} MiB')
        self.values = _design_array(int(self.ptr[-1]),1,scratch).reshape(-1)

    def __len__(self):
        return self.shape[0]

    @property
    def T(self):
        return LinearOperator(self.shape[::-1],matvec=self.transpose_product,dtype=float)

    def finite(self):
        return self.small.finite() and np.isfinite(self.mean).all() and all(
            np.isfinite(self.values[i:i+2**20]).all() for i in range(0,len(self.values),2**20))

    def _partial(self, x, transpose):
        def work(bounds):
            return _apply(self.sites,self.sizes,self.ptr,self.values,*bounds,x,transpose)
        parts = _map(work,self.ranges,self.threads)
        return sum(parts) if transpose else np.concatenate(parts)

    def __matmul__(self, v):
        v = v*self.scale
        x = v[:self.n]+1j*v[self.n:2*self.n]
        z = self.sqrtw*(self._partial(x,False)-self.mean@x)
        return np.concatenate((z.real,z.imag))+self.small@v[2*self.n:]

    def transpose_product(self, v):
        a,b = np.split(v,2)
        x = self.sqrtw*(a-1j*b)
        z = self._partial(x,True)-self.mean*x.sum()
        return np.concatenate((z.real,-z.imag,self.small.transpose_product(v)))*self.scale

    def __itruediv__(self, v):
        self.scale /= v
        return self

    def __imul__(self, v):
        self.scale *= v
        return self

    def _blocks(self):
        m = len(self.sqrtw)
        for start in range(0,m,self.chunk):
            sl = slice(start,min(start+self.chunk,m))
            z = np.zeros((sl.stop-start,self.n+self.small.z.shape[1]),complex)
            _transfer(self.sites,self.sizes,self.ptr,self.values,start,z,False)
            z[:,:self.n] -= self.mean
            z[:,:self.n] *= self.sqrtw[sl,None]
            z[:,self.n:] = self.small.z[sl]
            yield sl,PfDesign(z,self.small.j[sl].copy(),self.n)

    def columns(self, ids):
        m = len(self.sqrtw)
        selected = np.empty((2*m,len(ids)))
        for sl,block in self._blocks():
            cols = block.columns(ids)*self.scale[ids]
            selected[sl],selected[m+sl.start:m+sl.stop] = np.split(cols,2)
        return selected

    def norms(self, axis):
        m = len(self.sqrtw)
        out = np.zeros(self.shape[1-axis])
        if axis == 0:
            for _,block in self._blocks():
                out += block.norms(0)
            return out*self.scale**2
        if axis != 1:
            raise ValueError('Expected axis 0 or 1')
        for sl,block in self._blocks():
            block *= self.scale
            out[sl],out[m+sl.start:m+sl.stop] = np.split(block.norms(1),2)
        return out


def packed_gradient(trial, theta, ev, chunk, max_mib, progress=None, scratch=None):
    if ev.psi is not None or trial.ansatz!='pfaffian' or trial.norb!=trial.g.Ns*(trial.g.Ns-1)//2:
        raise ValueError('Packed derivatives require unrestricted Pfaffian MC')
    op = PackedDesign(trial,theta,ev,chunk,max_mib,scratch)
    m = len(ev.occ)
    peak = 0
    for start in range(0,m,chunk):
        sl = slice(start,min(start+chunk,m))
        z,j,eta = trial.logderivatives(ev.occ[sl],theta,compact=True)
        if np.any(j.imag):
            raise ValueError('Jastrow derivatives must be real')
        _transfer(op.sites,op.sizes,op.ptr,op.values,start,z,True)
        packed = op.values[op.ptr[start]:op.ptr[sl.stop]]
        if np.count_nonzero(packed) != np.count_nonzero(z):
            raise RuntimeError('Active sites do not cover all nonzero F derivatives')
        op.mean += ev.weights[sl]@z
        op.small.j[sl] = j.real
        op.small.z[sl] = eta
        peak = max(peak,z.nbytes+j.nbytes+eta.nbytes)
        if progress:
            progress(sl.stop,m,'packed analytic derivatives')
    for block in (op.small.z,op.small.j):
        block -= ev.weights@block
        block *= op.sqrtw[:,None]
    force = 2*op.sqrtw*(ev.local-ev.weights@ev.local)
    gradient = op.transpose_product(np.concatenate((force.real,force.imag)))
    return gradient,op,dict(jacobian_bytes=op.nbytes,derivative_block_bytes=peak,
        gradient_bytes=gradient.nbytes,jacobian_storage='packed' if scratch is None else 'packed_mapped',
        active_F_fraction=float(op.ptr[-1]/(m*op.n)))
