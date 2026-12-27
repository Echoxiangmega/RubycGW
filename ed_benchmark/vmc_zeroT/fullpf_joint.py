"""Analytic SR derivatives from local-energy roots on unrestricted Pfaffians.

The same inverse and F R.T contraction are needed by hopping ratios and
d log(Pf)/d eta. Write the compact rows as each root is visited. Only
bounded scratch arrays are needed even for an out-of-core packed design.
"""
import numpy as np
from numba import njit


@njit(cache=True, nogil=True, fastmath=False)
def write_root(buffers, b, x, filled, r, inv, gt):
    """Use C=A^{-T}, gt=C@(F R.T).T. Transposes are algebraic."""
    z, features, eta, valid, targets, mask, bmat, jmat, jrows, jc, nu = buffers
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
            h = gt[i,u]*((1. if filled[u] >= 0 else 0.)-nu)
            for k in range(len(bmat)):
                eta[b,k] += bmat[k,site,u]*h
        if r.shape[1] == 1:
            base = site*(2*ns-site-1)//2-site-1
            for j, v in enumerate(x):
                if v > site:
                    z[b,base+v] = inv[j,i]
            continue
        # One row of C R, followed by a sparse-row outer product. Avoid
        # materializing R or differentiating each pair of backflow legs.
        row[:] = 0.
        for j, src in enumerate(x):
            value = inv[j,i]
            for t in range(r.shape[1]):
                row[targets[src,t]] += value*r[j,t]
        for t in range(r.shape[1]):
            if r[i,t] != 0.:
                u = targets[site,t]
                base = u*(2*ns-u-1)//2-u-1
                v = r[i,t]
                for j in range(u+1,ns):
                    z[b,base+j] += v*row[j]
    for k in range(len(jmat)):
        value = jc[k]
        for i, site in enumerate(x):
            value -= nu*jrows[k,site]
            value += .5*jmat[k,site,site]
            for j in range(i):
                value += jmat[k,site,x[j]]
        features[b,k] = value
    valid[b] = True


class JointDerivatives:
    """One writer per disjoint chunk. Reduction order is independent of workers."""

    def __init__(self, trial, theta, occ, chunk, max_mib, packed=False, scratch=None):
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
        if packed:
            from fullpf_packed import PackedDesign
            self.op = PackedDesign(trial,theta,self,chunk,max_mib,scratch)
        else:
            size = m*(16*(self.n+trial.nb)+8*trial.nj)
            if size > max_mib*2**20:
                raise MemoryError(f'Compact Jacobian needs {size/2**20:.1f} MiB')
            self.op = PfDesign(_design_array(m,self.n+trial.nb,scratch),
                               np.empty((m,trial.nj)),self.n)

    def block(self, offset, length):
        trial, op = self.trial, self.op
        sl = slice(offset,offset+length)
        if self.packed:
            z = np.empty((length,self.n),np.complex128)
            eta, features = op.small.z[sl],op.small.j[sl]
        else:
            z = op.z[sl,:self.n]
            eta, features = op.z[sl,self.n:],op.j[sl]
        return (z,features,eta,np.zeros(length,bool), trial.btargets,trial.bvalid,
                trial.bmats,trial.jmats,trial.jrows,trial.jconstants,trial.nf/trial.g.Ns)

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
            self.fallbacks += len(ids)
            self.trial.derivative_fallbacks += len(ids)
        self.count += len(occ)
        self.peak = max(self.peak,z.nbytes+j.nbytes+eta.nbytes)
        if self.packed:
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
            info['active_F_fraction'] = float(op.ptr[-1]/(self.count*self.n))
        return grad,op,info
