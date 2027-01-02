"""Analytic SR derivatives from local-energy roots on unrestricted Pfaffians.

The same inverse and F R.T contraction are needed by hopping ratios and
d log(Pf)/d eta. Write the compact rows as each root is visited. Only
bounded scratch arrays are needed even for an out-of-core packed design.
"""
import numpy as np
from numba import njit
from fullpf_columns import _add_tail


@njit(cache=True, nogil=True, fastmath=False)
def jastrow_features(x,jmat,jrows,jc,nu,out):
    # Shared by the raw derivative and symmetry-invariant feature path.
    # Occupation slots need not be sorted; every unordered pair is counted once.
    for k in range(len(jmat)):
        value = jc[k]
        for i, site in enumerate(x):
            value -= nu*jrows[k,site]
            value += .5*jmat[k,site,site]
            for j in range(i):
                value += jmat[k,site,x[j]]
        out[k] = value


@njit(cache=True, nogil=True, fastmath=False)
def write_root(buffers, b, x, filled, r, inv, product, from_right=False, orbit=None):
    """Use C=A^{-T}, gt=C@(F R.T).T. Transposes are algebraic.

    Supply gt for a joint evaluation. If from_right, supply only (F R.T).T
    and calculate the sparse subset of gt needed for the eta derivatives.
    """
    z, features, eta, valid, targets, mask, bmat, jmat, jrows, jc, nu, factors, coeff = buffers
    if factors.shape[1]:
        pos = 0
        for i in range(len(x)):
            for j in range(i+1,len(x)):
                factors[b,pos] = inv[j,i]
                pos += 1
            for j in range(r.shape[1]):
                coeff[b,i,j] = r[i,j]
    ns = len(targets)
    width = targets.shape[1]
    row = np.empty(ns,np.complex128)
    z[b,:] = 0.
    eta[b,:] = 0.
    # An initially vanishing eta does not remove its derivative. r may
    # therefore be narrower than targets. Keep the two loops separate.
    for i, site in enumerate(x):
        for t in range(width):
            if not mask[site,t]:
                continue
            u = targets[site,t]
            if from_right:
                # The derivative basis can be wider than the active R.
                value = 0j
                for k in range(len(x)):
                    value -= inv[i,k]*product[k,u]
            else:
                value = product[i,u]
            h = value*((1. if filled[u] >= 0 else 0.)-nu)
            for k in range(len(bmat)):
                eta[b,k] += bmat[k,site,u]*h
        if r.shape[1] == 1:
            base = site*(2*ns-site-1)//2-site-1
            for j, v in enumerate(x):
                if v > site:
                    if orbit is None:
                        z[b,base+v] = inv[j,i]
                    else:
                        code=orbit[site,v]
                        if code:
                            z[b,abs(code)-1] += (1 if code>0 else -1)*inv[j,i]
            continue
        # One row of C R, followed by a sparse-row outer product. Avoid
        # materializing R or differentiating each pair of backflow legs.
        row[:] = 0.
        # The inverse was explicitly antisymmetrized. Read one contiguous
        # row and specialize the five entries of the Ruby bond map.
        if r.shape[1] == 5:
            for j,src in enumerate(x):
                value = -inv[i,j]
                for t in range(5):
                    row[targets[src,t]] += value*r[j,t]
        else:
            for j,src in enumerate(x):
                value = -inv[i,j]
                for t in range(r.shape[1]):
                    row[targets[src,t]] += value*r[j,t]
        for t in range(r.shape[1]):
            if r[i,t] != 0.:
                u = targets[site,t]
                base = u*(2*ns-u-1)//2-u-1
                v = r[i,t]
                if orbit is None:
                    _add_tail(z[b,base+u+1:base+ns],row[u+1:],v)
                else:
                    for j in range(u+1,ns):
                        code=orbit[u,j]
                        if code:
                            z[b,abs(code)-1] += (1 if code>0 else -1)*v*row[j]
    if len(jmat):
        jastrow_features(x,jmat,jrows,jc,nu,features[b])
    valid[b] = True


@njit(cache=True, nogil=True, fastmath=False)
def add_projected_row(data, row, weight, z, j, n):
    """Reduce one valid image row in the original summation order."""
    pairing,features,eta = data[0],data[1],data[2]
    _add_tail(z, pairing[row,:n], weight)
    for k in range(eta.shape[1]):
        z[n+k] += weight*eta[row,k]
    for k in range(features.shape[1]):
        j[k] += weight*features[row,k]


class JointDerivatives:
    """One writer per disjoint chunk. Reduction order is independent of workers."""

    def __init__(self, trial, theta, occ, chunk, max_mib, packed=False, scratch=None, layout='active'):
        from fullpf_sr import PfDesign, _design_array
        from unrestricted_ansatz import FullSpaceTrial
        if (type(trial) is not FullSpaceTrial or not trial.fused_pf or trial.ansatz!='pfaffian'
                or trial.derivative_kernel!='auto'):
            raise ValueError('Joint evaluation requires full-space compiled analytic Pfaffian MC')
        if not np.array_equal(trial.jmats,trial.jmats.transpose(0,2,1)):
            raise ValueError('Expected symmetric Jastrow channels')
        self.trial, self.theta, self.occ = trial,theta,occ
        self.chunk, self.packed, self.scratch = chunk,packed,scratch
        self.n = trial.norb
        self.count = 0
        self.peak = 0
        self.fallbacks = 0
        m = len(occ)
        self.weights = np.full(m,1./m)
        if layout not in ('active','inverse'):
            raise ValueError('Unknown packed derivative layout')
        self.inverse = packed and layout=='inverse'
        # Packed kernels issue a single block per worker and then drain
        # all results in sample order. Reuse those exact disjoint slots.
        # Allocating tens of MiB in every new thread can retain allocator
        # arenas well beyond the lifetime of a block.
        self.capacity = min(m,chunk*trial.pf_threads) if packed else 0
        if self.inverse:
            from fullpf_inverse import InverseDesign
            self.op = InverseDesign(trial,theta,self,chunk,max_mib,scratch)
        elif packed:
            from fullpf_packed import PackedDesign
            self.op = PackedDesign(trial,theta,self,chunk,max_mib,scratch)
        else:
            size = m*(16*(self.n+trial.nb)+8*trial.nj)
            if size > max_mib*2**20:
                raise MemoryError(f'Compact Jacobian needs {size/2**20:.1f} MiB')
            self.op = PfDesign(_design_array(m,self.n+trial.nb,scratch),
                               np.empty((m,trial.nj)),self.n)

        if packed:
            self.work = np.empty((self.capacity,self.n),complex)

    def block(self, offset, length):
        trial, op = self.trial, self.op
        sl = slice(offset,offset+length)
        if self.packed:
            begin = offset % self.capacity
            if begin+length > self.capacity:
                raise ValueError('Derivative block crosses a workspace boundary')
            z = self.work[begin:begin+length]
            eta, features = op.small.z[sl],op.small.j[sl]
        else:
            z = op.z[sl,:self.n]
            eta, features = op.z[sl,self.n:],op.j[sl]
        if self.inverse:
            factors,coeff = op.factors[sl],op.coef[sl]
        else:
            factors,coeff = np.empty((0,0),complex),np.empty((0,0,0),complex)
        return (z,features,eta,np.zeros(length,bool), trial.btargets,trial.bvalid,
                trial.bmats,trial.jmats,trial.jrows,trial.jconstants,trial.nf/trial.g.Ns,
                factors,coeff)

    def receive(self, start, data, occ):
        if start != self.count or not np.array_equal(self.occ[start:start+len(occ)],occ):
            raise RuntimeError('Inconsistent derivative root order')
        z,j,eta,ok = data[:4]
        if not ok.all():
            # No shared writes from the dense fallback in worker threads.
            ids = np.flatnonzero(~ok)
            dense = self.trial.dense_logderivatives(occ[ids],self.theta)
            cut = 2*self.n
            z[ids] = dense[:,:self.n]
            j[ids] = dense[:,cut:cut+self.trial.nj].real
            eta[ids] = dense[:,cut+self.trial.nj:cut+self.trial.nj+self.trial.nb]
            if self.inverse:
                for b in ids:
                    self.op.save_fallback(start+b,z[b])
            self.fallbacks += len(ids)
            self.trial.derivative_fallbacks += len(ids)
        self.count += len(occ)
        self.peak = max(self.peak,z.nbytes+j.nbytes+eta.nbytes)
        if self.inverse:
            self.op.mean += self.weights[start:self.count]@z
        elif self.packed:
            from fullpf_packed import _transfer
            op = self.op
            _transfer(op.sites,op.sizes,op.ptr,op.values,start,z,True)
            stored = op.values[op.ptr[start]:op.ptr[self.count]]
            if np.count_nonzero(stored) != np.count_nonzero(z):
                raise RuntimeError('Active sites do not cover all nonzero F derivatives')
            op.mean += self.weights[start:self.count]@z

    def finish(self, ev):
        """Center the exact design only once the full sample pool is available."""
        if (self.count != len(ev.occ) or not np.array_equal(ev.occ,self.occ)
                or not np.array_equal(ev.weights,self.weights)):
            raise ValueError('Joint derivatives require the original uniform MC pool')
        op = self.op
        del self.op
        if self.packed:
            del self.work
        small = op.small if self.packed else op
        root = np.sqrt(self.weights)
        for block in (small.z,small.j):
            block -= self.weights@block
            block *= root[:,None]
        force = 2*root*(ev.local-self.weights@ev.local)
        grad = op.transpose_product(np.concatenate((force.real,force.imag)))
        storage = ('packed' if self.scratch is None else 'packed_mapped') if self.packed else (
            'ram' if self.scratch is None else 'mapped')
        info = dict(jacobian_bytes=op.nbytes,gradient_bytes=grad.nbytes,
                    derivative_block_bytes=self.peak,jacobian_storage=storage,
                    joint_derivatives=True,joint_derivative_fallbacks=self.fallbacks)
        if self.packed:
            info['derivative_workspace_bytes'] = 16*self.capacity*self.n
        if self.inverse:
            info['jacobian_storage'] = 'inverse' if self.scratch is None else 'inverse_mapped'
            info['inverse_factor_bytes'] = op.factors.nbytes
        elif self.packed:
            info['active_F_fraction'] = float(op.ptr[-1]/(self.count*self.n))
        return grad,op,info

@njit(cache=True,nogil=True,fastmath=False)
def accumulate_weighted_root(buffers,x,filled,r,inv,product,from_right,weight,z,jac):
    """Stream weighted full-space gradient directly into the coherent sum.

    Only used for multi-image full rows (not the raw path or tied orbit
    scatter). Multiplication is associated with each sparse outer product
    instead of the completed derivative row.
    """
    _, features, eta, valid, targets, mask, bmat, jmat, jrows, jc, nu, factors, coeff = buffers
    ns=len(targets)
    width=targets.shape[1]
    norb=ns*(ns-1)//2
    row=np.empty(ns,np.complex128)
    eta[0,:]=0.
    for i,site in enumerate(x):
        for t in range(width):
            if not mask[site,t]:
                continue
            u=targets[site,t]
            if from_right:
                value=0j
                for k in range(len(x)):
                    value-=inv[i,k]*product[k,u]
            else:
                value=product[i,u]
            h=value*((1. if filled[u]>=0 else 0.)-nu)
            for k in range(len(bmat)):
                eta[0,k]+=bmat[k,site,u]*h
        row[:]=0.
        if r.shape[1]==5:
            for j,src in enumerate(x):
                value=-inv[i,j]
                for t in range(5):
                    row[targets[src,t]]+=value*r[j,t]
        else:
            for j,src in enumerate(x):
                value=-inv[i,j]
                for t in range(r.shape[1]):
                    row[targets[src,t]]+=value*r[j,t]
        for t in range(r.shape[1]):
            if r[i,t]!=0.:
                u=targets[site,t]
                base=u*(2*ns-u-1)//2-u-1
                _add_tail(z[base+u+1:base+ns],row[u+1:],weight*r[i,t])
    for k in range(eta.shape[1]):
        z[norb+k]+=weight*eta[0,k]
    if len(jmat):
        jastrow_features(x,jmat,jrows,jc,nu,features[0])
        for k in range(features.shape[1]):
            jac[k]+=weight*features[0,k]
    valid[0]=True
