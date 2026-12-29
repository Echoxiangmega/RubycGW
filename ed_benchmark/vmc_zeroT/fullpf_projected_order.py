"""One- and two-body transition estimators on coherent Pfaffian states."""
import numpy as np
from fullpf_kernels import (jit, _row_data, _matrix, _pair_products,
                            _jastrow, _root_logpf)
from fullpf_projected import probe_weights
from fullpf_projected_sampler import _parts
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
def _add_order_image(s,reverse,work,index,x,r,a,inv,gt,h,field,safe,p,
                     weight,node,shift,tr,origins,bonds,differences,spatial,
                     pair,rho,resolved):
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
                    if tr:
                        value = complex(value.real,0.)
                    pair[dr,row,col] += value
                    if resolved is not None:
                        resolved[c,row,t,col] += value


@jit
def projected_accumulate(s, samples, origins, bonds, differences, spatial, resolved,
                         logs, inverse, coeff, tr, constant, probes, offsets):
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
        for op, p in enumerate(inverse):
            node = not np.isfinite(logs[b,op].real)
            if w[op]==0 and not node:
                continue
            weight = np.conj((coeff[op] if node else w[op])/den)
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
                             differences,spatial,pair,rho,resolved)
    return pair/origins.size,rho/origins.size


class ProjectedObservables:
    def __init__(self, sector, logs, chains, seed, probes=0):
        self.sector,self.logs,self.chains,self.probes = sector,logs,chains,probes
        self.offsets = np.random.default_rng(seed).random(len(logs))

    def accumulate(self,i,constant,*args):
        sec = self.sector
        return projected_accumulate(*args,self.logs[i::self.chains].copy(),sec.inverse,
                                     sec.coeff,sec.real,constant,self.probes,
                                     self.offsets[i::self.chains].copy())
