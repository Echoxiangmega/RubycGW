"""One- and two-body transition estimators on coherent Pfaffian states."""
import numpy as np
from fullpf_kernels import (jit, _row_data, _matrix, _pair_products,
                            _jastrow, _root_logpf)
from fullpf_projected import probe_weights
from fullpf_projected_sampler import _parts, _gauge_parity
from fullpf_measure_kernels import _ratio
from fullpf_transitions import incoming, workspace, jastrow_field


@jit
def _weighted(s, reverse, work, index, x, r, a, inv, gt, h, field, safe, i,k,j,l,
              weight, node, shift):
    """Bra over ket. Coefficients and hopping ratios are BOTH conjugated."""
    if node:
        y = x.copy()
        y[index[i]] = k
        if j >= 0:
            y[index[j]] = l
        log = _root_logpf(_matrix(s,y,_row_data(s,y)))+_jastrow(s,y)+shift
        return weight*np.conj(np.exp(log))
    return weight*_ratio(s,reverse,work,index,x,r,a,inv,gt,h,field,safe,i,k,j,l)


@jit
def _operator_gauge_sign(i,k,j=-1,l=-1):
    """Gauge ratio between the operator's target and root configuration.

    One signed image contributes (-1) ** N_B. For a number-conserving
    product, a pulled-back A/B exchange leaves the parity difference
    invariant. Slots remain unsorted, so this is separate from Fock sign.
    """
    parity = int(i%6>=3)+int(k%6>=3)
    if j>=0:parity+=int(j%6>=3)+int(l%6>=3)
    return -1 if parity%2 else 1


@jit
def _add_order_image(s,reverse,work,index,x,r,a,inv,gt,h,field,safe,p,
                     weight,node,shift,tr,origins,bonds,differences,spatial,
                     pair,rho,resolved,signed=False):
    """Accumulate one image using the same inverse as the LC/CO operators."""
    nc,nb = bonds.shape[:2]
    contact = 0j if node else weight
    for t in origins:
        for c in range(nc):
            dr = differences[c,t]
            for col in range(6):
                i = p[6*t+col]
                if index[i] < 0:
                    continue
                for row in range(6):
                    k = p[6*c+row]
                    if k==i:
                        value = contact
                    elif index[k] < 0:
                        value = _weighted(s,reverse,work,index,x,r,a,inv,gt,h,
                            field,safe,i,k,-1,-1,weight,node,shift)
                    else:
                        continue
                    if signed:value *= _operator_gauge_sign(i,k)
                    if tr:
                        value = complex(value.real,0.)
                    rho[dr,row,col] += value
                    spatial[6*c+row,6*t+col] += value
            for col in range(nb):
                i,j = p[bonds[t,col,0]],p[bonds[t,col,1]]
                if index[i] < 0 or index[j] < 0:
                    continue
                for row in range(nb):
                    k,l = p[bonds[c,row,0]],p[bonds[c,row,1]]
                    if index[k]>=0 and k!=i and k!=j:
                        continue
                    if index[l]>=0 and l!=i and l!=j:
                        continue
                    if i==k and j==l:
                        value = contact
                    else:
                        value = _weighted(s,reverse,work,index,x,r,a,inv,gt,h,
                            field,safe,i,k,j,l,weight,node,shift)
                    if signed:value *= _operator_gauge_sign(i,k,j,l)
                    if tr:
                        value = complex(value.real,0.)
                    pair[dr,row,col] += value
                    if resolved is not None:
                        resolved[c,row,t,col] += value


@jit
def projected_accumulate(s, samples, origins, bonds, differences, spatial, resolved,
                         logs, inverse, coeff, tr, constant, probes, offsets, gauge_mask=None):
    """Map physical operators back to every image in the same particle slots."""
    nc, nb = bonds.shape[:2]
    rho = np.zeros((nc,6,6),np.complex128)
    pair = np.zeros((nc,nb,nb),np.complex128)
    index = np.empty(len(s[0]),np.int64)
    reverse = incoming(s)
    work = workspace(s,reverse)
    pt = np.empty((samples.shape[1],len(s[0])),np.complex128)
    for b, physical in enumerate(samples):
        amp, den, scale, _ = _parts(logs[b],coeff,tr)
        if den == 0:
            raise ValueError('Projected node in order estimator')
        w = probe_weights(amp,probes,offsets[b])
        gp=_gauge_parity(physical) if gauge_mask is not None else 1
        for op, p in enumerate(inverse):
            signed=gauge_mask is not None and gauge_mask[op]
            node = not np.isfinite(logs[b,op].real)
            if w[op]==0 and not node:
                continue
            coef0=coeff[op]*(-1 if signed and gp<0 else 1)
            weight = np.conj((coef0 if node else w[op])/den)
            x = p[physical]
            index[:] = -1
            for slot,i in enumerate(x):
                index[i] = slot
            r = _row_data(s,x)
            a = _matrix(s,x,r,pt)
            inv,safe,gt,h = _pair_products(s,x,r,a,pt)
            field = jastrow_field(s,x)
            _add_order_image(s,reverse,work,index,x,r,a,inv,gt,h,field,safe,p,
                             weight,node,constant-scale,tr,origins[b],bonds,
                             differences,spatial,pair,rho,resolved,signed)
    return pair/origins.size,rho/origins.size


class ProjectedObservables:
    def __init__(self, sector, logs, chains, seed, probes=0):
        self.sector,self.logs,self.chains,self.probes = sector,logs,chains,probes
        self.offsets = np.random.default_rng(seed).random(len(logs))

    def accumulate(self,i,constant,*args):
        sec = self.sector
        return projected_accumulate(*args,self.logs[i::self.chains].copy(),sec.inverse,
                                     sec.coeff,sec.real,constant,self.probes,
                                     self.offsets[i::self.chains].copy(),getattr(sec,'gauge_mask',None))
