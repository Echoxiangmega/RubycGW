"""Lossless real SR operator for holomorphic F, eta and real Jastrow.

For real parameter ordering [Re F, Im F, v, Re eta, Im eta] the centered
complex design is [Z_F, i Z_F, J, Z_eta, i Z_eta]. Store Z only once.
J is real for logarithmic derivatives on a nonzero Monte Carlo pool.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import zherk, dsyrk
from scipy.sparse.linalg import LinearOperator


def _norms_once_impl(z):
    """Both axes of a real/complex compact design in one contiguous pass."""
    cols = np.zeros(z.shape[1])
    rows = np.empty(z.shape[0])
    for i in range(z.shape[0]):
        total = 0.
        for j in range(z.shape[1]):
            a = z[i,j]
            norm = a.real*a.real+a.imag*a.imag
            cols[j] += norm
            total += norm
        rows[i] = total
    return cols,rows


_norms_once_compiled = None


def _norms_once(z):
    # Keep the non-Numba compact solver functional on machines using the
    # original NumPy-only unrestricted implementation.
    global _norms_once_compiled
    if _norms_once_compiled is None:
        try:
            from numba import njit
        except ImportError:
            def fallback(array):
                def reduce(axis):
                    pattern = 'ij,ij->j' if axis==0 else 'ij,ij->i'
                    value = np.einsum(pattern,array.real,array.real)
                    if np.iscomplexobj(array):
                        value += np.einsum(pattern,array.imag,array.imag)
                    return value
                return reduce(0),reduce(1)
            _norms_once_compiled = fallback
        else:
            _norms_once_compiled = njit(cache=True,nogil=True,fastmath=False)(_norms_once_impl)
    return _norms_once_compiled(z)


def _mapped_column_gather_impl(z,j,codes,jids,out):
    """Gather selected columns by resident row, avoiding repeated mmap jumps."""
    nr=len(z)
    for i in range(nr):
        for c in range(len(codes)):
            k=codes[c]
            if k>0:
                v=z[i,k-1]
                out[i,c]=v.real
                out[nr+i,c]=v.imag
            elif k<0:
                v=z[i,-k-1]
                out[i,c]=-v.imag
                out[nr+i,c]=v.real
            else:
                out[i,c]=j[i,jids[c]]
                out[nr+i,c]=0.


_mapped_column_gather_compiled=None


def _mapped_columns(z,j,codes,jids):
    global _mapped_column_gather_compiled
    if _mapped_column_gather_compiled is None:
        try:
            from numba import njit
        except ImportError:
            return None
        _mapped_column_gather_compiled=njit(cache=True,nogil=True,fastmath=False)(_mapped_column_gather_impl)
    out=np.empty((2*len(z),len(codes)),float)
    _mapped_column_gather_compiled(z,j,codes,jids,out)
    return out


class PfDesign:
    dtype = np.dtype(float)

    def __init__(self, z, j, norb):
        self.z, self.j, self.n = z, j, norb
        self.shape = (2*len(z), 2*z.shape[1]+j.shape[1])
        self.nbytes = z.nbytes+j.nbytes

    def __len__(self):
        return self.shape[0]

    def finite(self):
        return np.isfinite(self.j).all() and all(
            np.isfinite(self.z[i:i+128]).all() for i in range(0, len(self.z), 128))

    def _parts(self, v):
        n, m, k = self.n, self.j.shape[1], self.z.shape[1]-self.n
        return v[:n], v[n:2*n], v[2*n:2*n+m], v[2*n+m:2*n+m+k], v[2*n+m+k:]

    def _pack(self, a, b, j):
        return np.concatenate((a[:self.n], b[:self.n], j, a[self.n:], b[self.n:]))

    def __matmul__(self, v):
        a, b, j, c, d = self._parts(v)
        u = self.z @ np.concatenate((a+1j*b, c+1j*d))
        return np.concatenate((u.real+self.j@j, u.imag))

    def transpose_product(self, v):
        a, b = np.split(v, 2)
        # Conjugate the small vector, never copy/conjugate the tall design.
        u = self.z.T @ (a-1j*b)
        return self._pack(u.real, -u.imag, self.j.T@a)

    # A cached LinearOperator would hold a bound method of self, retaining the
    # entire Jacobian until Python's cyclic collector runs in a later SR step.
    @property
    def T(self):
        return LinearOperator(self.shape[::-1], matvec=self.transpose_product, dtype=float)

    def norms(self, axis):
        def norm(x):
            return np.einsum('ij,ij->j' if axis == 0 else 'ij,ij->i', x, x)
        a, j = norm(self.z.real)+norm(self.z.imag), norm(self.j)
        if axis == 0:
            return self._pack(a, a, j)
        return np.concatenate((a+j, a))

    def preconditioner_norms(self):
        # The complex coordinates contribute equal norms to Re/Im
        # parameter columns, but split across the two real sample blocks.
        cols,rows = _norms_once(self.z)
        jc,jr = _norms_once(self.j)
        return self._pack(cols,cols,jc),np.concatenate((rows+jr,rows))

    def columns(self, ids):
        # Positive encodes Z, negative i Z, zero the real J block.
        a = np.arange(1, self.z.shape[1]+1)
        code = self._pack(a, -a, np.zeros(self.j.shape[1], int))[ids]
        # Mapped full-space derivatives can be larger than RAM. A separate
        # strided scan for each column can reread the same pages repeatedly.
        # Row-oriented gathering selects exactly the same columns/signs,
        # without altering the preconditioner or the original SR operator.
        indices=np.asarray(ids)
        if (isinstance(self.z,np.memmap) and self.z.nbytes>=256*2**20
                and indices.ndim==1 and indices.dtype.kind in 'iu'
                and len(indices)>=8 and np.all(indices>=0)):
            out=_mapped_columns(self.z,self.j,code,indices-2*self.n)
            if out is not None:
                return out
        selected = np.empty((len(self.z), len(ids)), complex)
        for col, k in enumerate(code):
            if k == 0:
                selected[:, col] = self.j[:, ids[col]-2*self.n]
            elif k > 0:
                selected[:, col] = self.z[:, k-1]
            else:
                selected[:, col] = 1j*self.z[:, -k-1]
        return np.vstack((selected.real, selected.imag))

    def _scale(self, v, op):
        a, b, j, c, d = self._parts(v)
        if not np.array_equal(a, b) or not np.array_equal(c, d):
            raise ValueError('Real and imaginary parameter scales must match')
        op(self.z, np.concatenate((a, c)), out=self.z)
        op(self.j, j, out=self.j)
        return self

    def __itruediv__(self, v):
        return self._scale(v, np.divide)

    def __imul__(self, v):
        return self._scale(v, np.multiply)

    def primal_direction(self, gradient, shift, tol, progress=None):
        """Solve directly in the smaller parameter space on small lattices.

        Use the complex Hermitian F/eta normal matrix and eliminate the real
        Jastrow coordinates with a real Schur complement. The shift is exactly
        the requested one. The full real normal equation is checked below.
        """
        from time import perf_counter
        start = perf_counter()
        if progress:
            progress(0,1,'compact parameter-space SR Cholesky')
        a, b, j, c, d = self._parts(gradient)
        g = np.concatenate((a+1j*b, c+1j*d))
        # The stored lower triangle is conjugate to Z^dagger Z.
        gram = zherk(1., self.z.T, trans=0, lower=1)
        gram.flat[::len(gram)+1] += shift
        cf = cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)
        cross = (self.z.T@self.j).conj()
        rhs = np.column_stack((g,cross))
        sol = cho_solve(cf,rhs.conj(),check_finite=False).conj()
        u, v = sol[:,0], sol[:,1:]
        schur = self.j.T@self.j - (cross.conj().T@v).real
        schur.flat[::len(schur)+1] += shift
        cj = cho_factor(schur,lower=True,check_finite=False)
        dv = cho_solve(cj, j-(cross.conj().T@u).real, check_finite=False)
        x = u-v@dv
        result = self._pack(x.real,x.imag,dv)
        residual = self.T@(self@result)+shift*result-gradient
        error = float(np.linalg.norm(residual)/max(1.e-30,np.linalg.norm(gradient)))
        if not np.isfinite(error) or error > tol*(1.+1.e-3)+1.e-12:
            raise np.linalg.LinAlgError(f'Compact primal SR residual {error:g}')
        if progress:
            progress(1,1,f'compact parameter-space residual={error:.3g}')
        return result, dict(sr_solver_used='compact_primal',sr_primal_seconds=perf_counter()-start,
            cg_iterations=0,cg_info=0,cg_solver_info=0,cg_first_info=0,cg_retried=False,
            cg_relative_residual=error,cg_first_relative_residual=error,
            sr_fixed_shift_relative_residual=error,sr_regularization_retries=0,
            sr_shift_effective=shift,sr_relative_shift=0.,sr_shift_requested=shift)

    def dual_solver(self, shift):
        # BLAS sees the contiguous transpose. H = conj(Z Z^dagger) + shift I.
        # The real Jastrow adds [J;0] [J;0].T to the real representation.
        gram = zherk(1., self.z.T, trans=2, lower=1)
        gram.flat[::len(gram)+1] += shift
        cf = cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)
        def solve(x):
            return cho_solve(cf, x.conj(), check_finite=False).conj()
        u = solve(self.j)
        jc = cho_factor(np.eye(self.j.shape[1])+self.j.T@u.real, check_finite=False)
        def apply(v):
            a, b = np.split(v, 2)
            y = solve(a+1j*b)
            y -= u @ cho_solve(jc, self.j.T@y.real, check_finite=False)
            return np.concatenate((y.real, y.imag))
        return apply



class RealTRDesign:
    """Exact real TR-projected design backed by the original complex buffer.

    Its interleaved [Re Z, Im Z] storage is already contiguous in memory;
    map vectors and selected columns into physical parameter ordering instead
    of allocating a duplicate samples-by-parameters real Jacobian.
    """
    dtype=np.dtype(float)
    def __init__(self,z,j,norb):
        if z.dtype!=np.complex128 or not z.flags.c_contiguous:
            raise ValueError('Expect C-contiguous complex128 derivative buffer')
        self.x=z.view(np.float64)
        self.j=np.ascontiguousarray(j.real)
        self.n=norb
        self.b=z.shape[1]-norb
        self.k=self.j.shape[1]
        self.shape=(len(z),2*(norb+self.b)+self.k)
        self.nbytes=self.x.nbytes+self.j.nbytes
        zidx=np.arange(norb+self.b)
        self.codes=np.r_[2*zidx[:norb],2*zidx[:norb]+1,-1-np.arange(self.k),
                         2*zidx[norb:],2*zidx[norb:]+1]
        self.sign=np.r_[np.ones(norb),-np.ones(norb),np.ones(self.k),
                        np.ones(self.b),-np.ones(self.b)]
    def __len__(self):
        return self.shape[0]
    def finite(self):
        return np.isfinite(self.j).all() and all(np.isfinite(self.x[i:i+64]).all() for i in range(0,len(self.x),64))
    def _parts(self,v):
        n,b,k=self.n,self.b,self.k
        z=np.empty(2*(n+b),float)
        z[:2*n:2]=v[:n];z[1:2*n:2]=-v[n:2*n]
        z[2*n::2]=v[2*n+k:2*n+k+b];z[2*n+1::2]=-v[2*n+k+b:]
        return z,v[2*n:2*n+k]
    def _pack(self,v,j,sign=-1):
        n=self.n
        return np.r_[v[:2*n:2],sign*v[1:2*n:2],j,v[2*n::2],sign*v[2*n+1::2]]
    def __matmul__(self,v):
        z,j=self._parts(v)
        return self.x@z+self.j@j
    def transpose_product(self,v):
        return self._pack(self.x.T@v,self.j.T@v)
    @property
    def T(self):
        return LinearOperator(self.shape[::-1], matvec=self.transpose_product,dtype=float)
    def norms(self,axis):
        if axis==0:
            return self._pack(np.einsum('ij,ij->j',self.x,self.x),
                              np.einsum('ij,ij->j',self.j,self.j),sign=1)
        return np.einsum('ij,ij->i',self.x,self.x)+np.einsum('ij,ij->i',self.j,self.j)
    def preconditioner_norms(self):
        cols,rows = _norms_once(self.x)
        jc,jr = _norms_once(self.j)
        return self._pack(cols,jc,sign=1),rows+jr
    def columns(self,ids):
        out=np.empty((len(self),len(ids)),float)
        for c,i in enumerate(ids):
            k=self.codes[i]
            out[:,c]=self.sign[i]*self.x[:,k] if k>=0 else self.j[:,-1-k]
        return out
    def dual_solver(self,shift):
        gram=dsyrk(1.,self.x.T,trans=1,lower=1)
        if self.k:
            gram=dsyrk(1.,self.j.T,beta=1.,c=gram,trans=1,lower=1,overwrite_c=True)
        gram.flat[::len(gram)+1]+=shift
        factor=cho_factor(gram,lower=True,overwrite_a=True,check_finite=False)
        return lambda v:cho_solve(factor,v,check_finite=False)

def _design_array(m, n, scratch, dtype=complex):
    if scratch is None:
        return np.empty((m,n),dtype)
    # Anonymous file on the chosen scratch filesystem. The mapping owns its
    # lifetime after close. Unlink on creation also handles preempted jobs.
    import errno
    import os
    import shutil
    import tempfile
    size = m*n*np.dtype(dtype).itemsize
    if shutil.disk_usage(scratch).free < size:
        raise OSError(errno.ENOSPC, f'Need {size} bytes for mapped SR matrix', scratch)
    with tempfile.TemporaryFile(dir=scratch,prefix='pf_sr_') as tmp:
        if hasattr(os,'posix_fallocate'):
            try:
                os.posix_fallocate(tmp.fileno(),0,size)
            except OSError as error:
                if error.errno not in (errno.ENOSYS,errno.EOPNOTSUPP):
                    raise
        tmp.truncate(size)
        return np.memmap(tmp,dtype=dtype,mode='r+',shape=(m,n))


def compact_gradient(trial, theta, ev, chunk, max_jacobian_mib, progress=None, scratch=None):
    if trial.ansatz != 'pfaffian' or ev.psi is not None:
        raise ValueError('Compact SR requires unrestricted Pfaffian MC')
    m, n, b, j = len(ev.occ), trial.norb, trial.nb, trial.nj
    size = m * (16*(n+b)+8*j)
    if size > max_jacobian_mib*2**20:
        raise MemoryError(f'Compact Jacobian needs {size/2**20:.1f} MiB')
    z, real = _design_array(m,n+b,scratch), np.empty((m, j))
    peak = 0
    for a in range(0, m, chunk):
        sl = slice(a, min(a+chunk, m))
        values = trial.logderivatives(ev.occ[sl], theta, compact=True)
        zz, jj, eta = values
        if np.any(jj.imag):
            raise ValueError('Jastrow logarithmic derivative must be real')
        peak = max(peak, sum(v.nbytes for v in values))
        z[sl, :n], z[sl, n:], real[sl] = zz, eta, jj.real
        if progress:
            progress(sl.stop, m, 'compact analytic derivatives')
    for block in (z, real):
        block -= ev.weights @ block
        block *= np.sqrt(ev.weights)[:, None]
    design = PfDesign(z, real, n)
    force = 2*np.sqrt(ev.weights)*(ev.local-ev.weights@ev.local)
    grad = design.transpose_product(np.concatenate((force.real, force.imag)))
    return grad, design, dict(jacobian_bytes=size, derivative_block_bytes=peak,
                              jacobian_storage='ram' if scratch is None else 'mapped',
                              gradient_bytes=grad.nbytes)
