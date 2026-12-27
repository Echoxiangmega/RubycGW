"""Spatial PAV at fixed (N_up,N_down) for the two-species kernel interface.

This module takes prepared orbital arrays and explicit Hamiltonian terms.
It implements neither spin rotations nor a spinful parameter optimizer.
Orbital order is up[0:L], down[L:2L]. Spinless TR is deliberately rejected.
"""
from dataclasses import replace
import numpy as np
from fullpf_sectors import _check_sector, _edges, _sector_values, sector_proposals
from fullpf_kernels import _map, _root_logs
from fullpf_projected_sampler import _walk, _images, _parts, correction_schedule


def spin_maps(sector,sites):
    if sector.real or sector.inverse.shape[1]!=sites:
        raise ValueError('Use a spatial sector of the physical sites without spinless TR')
    p = np.hstack([sector.forward,sector.forward+sites])
    return replace(sector,forward=p,inverse=np.argsort(p,axis=1))


def check_hamiltonian(sec,sites,hopping,density):
    """Include complex phases, double-counted entries and onsite potentials."""
    i,j,t = _edges(hopping,2*sites,True)
    a,b,v = _edges(density,2*sites,False)
    h = np.zeros((2*sites,2*sites),complex)
    d = np.zeros(h.shape)
    np.add.at(h,(i,j),t)
    np.add.at(h,(j,i),t.conj())
    np.add.at(d,(a,b),v)
    d += d.T.copy()
    for p in sec.forward:
        if (not np.allclose(h,h[p][:,p],rtol=1.e-12,atol=1.e-13)
                or not np.allclose(d,d[p][:,p],rtol=1.e-12,atol=1.e-13)):
            raise ValueError('Requested operation changes a supplied spin-orbital coupling')
    return (i,j,t),(a,b,v)


def projected_spin_draw(s, starts, n_up, sector, rng, frames, burn=16, thin=2,
                        threads=1, global_probability=.01, micro=None, global_filter=False,
                        correction_span=1, local_filter=False):
    """Use nonzero projected starts. Never move a slot across spin sectors."""
    s,x,l,u,d = _check_sector(s,starts,n_up)
    return _spin_walk(s,x,l,u,d,spin_maps(sector,l),rng,frames,burn,thin,threads,global_probability,
                      micro,global_filter,correction_span,local_filter)[:3]


def _spin_walk(s,x,l,u,d,sec,rng,frames,burn,thin,threads,global_probability,
               micro,global_filter,correction_span,local_filter):
    steps = burn+thin*frames
    micro = u+d if micro is None else micro
    if min(threads,frames,thin,micro)<1 or burn<0:
        raise ValueError('Invalid projected chain settings')
    bounds,warm,stride = correction_schedule(burn,thin,frames,micro,correction_span)
    tests = len(bounds)-1
    slots,empty,gi,repl,logu = sector_proposals(rng,len(x),steps*micro,l,u,d,global_probability)
    pick = rng.random((len(x),tests))
    outer = np.log(rng.random((len(x),tests)))
    def run(i):
        log = _images(s,0.,sec.inverse,x[i:i+1])[0]
        return _walk(s,0.,sec.inverse,sec.forward,sec.coeff,False,x[i],log,
                     slots[i],empty[i],gi[i],repl,logu[i],np.empty(0),pick[i],outer[i],
                     bounds,warm,stride,frames,False,global_filter,local_filter)
    results = _map(run,list(range(len(x))),threads)
    occ = np.stack([v[0] for v in results],axis=1).reshape(-1,u+d)
    if not np.all((occ<l).sum(1)==u):
        raise RuntimeError('Broken spin-sector conservation')
    acc,moved,inner,nodes,cost,screened = np.sum([v[2] for v in results],axis=0).tolist()
    total = tests*len(x)
    attempts = steps*len(x)*micro
    stats = dict(acceptance=acc/total,moved=moved/total,raw_hops=attempts,
                 local_screened=screened,correction_span=correction_span,outer_steps=total,
                 inner_acceptance=inner/attempts,nodes=nodes,projected_endpoints=cost)
    return occ,occ[-len(x):].copy(),stats,[v[1] for v in results]


def _node(s,x,hop,scale):
    """Only off-diagonal terms can contribute at a zero of one image."""
    i,j,t = hop
    index = np.full(len(s[0]),-1)
    index[x] = np.arange(len(x))
    keep = (index[i]>=0)!=(index[j]>=0)
    i,j,t = i[keep],j[keep],t[keep]
    y = np.tile(x,(len(i),1))
    y[np.arange(len(y)),np.maximum(index[i],index[j])] = np.where(index[i]>=0,j,i)
    return np.where(index[i]>=0,t,t.conj())@np.exp(_root_logs(s,y,0.)-scale)


def projected_spin_energy(s,occ,n_up,sector,hopping,density=None,threads=1,chunk=32):
    """Exact coherent H Phi/Phi for a spin-conserving spatial symmetry."""
    s,x,l,u,d = _check_sector(s,occ,n_up)
    sec = spin_maps(sector,l)
    hop,den = check_hamiltonian(sec,l,hopping,density)
    return _spin_energy(s,x,sec,hop,den,threads,chunk)


def projected_spin_draw_energy(s,starts,n_up,sector,rng,frames,hopping,density=None,
                               burn=16,thin=2,threads=1,global_probability=.01,micro=None,
                               global_filter=False,correction_span=1,local_filter=False,chunk=32):
    """Fixed-spin spatial PAV. Return (occ, final, stats, local) in chain order.

    Keep full complex image amplitudes inside this call only. The local
    energy is evaluated once per distinct snapshot. Retain every repeat
    when assembling the time series for error and correlation estimates.
    """
    if chunk<1:
        raise ValueError('Invalid projected energy batch')
    s,x,l,u,d = _check_sector(s,starts,n_up)
    sec = spin_maps(sector,l)
    hop,den = check_hamiltonian(sec,l,hopping,density)
    occ,final,stats,saved = _spin_walk(s,x,l,u,d,sec,rng,frames,burn,thin,threads,
        global_probability,micro,global_filter,correction_span,local_filter)
    roots,first,index = np.unique(occ,axis=0,return_index=True,return_inverse=True)
    # Gather only unique frames without stacking a second full history.
    chain,frame = first%len(x),first//len(x)
    logs = np.empty((len(roots),len(sec.coeff)),np.complex128)
    for i,history in enumerate(saved):
        select = np.flatnonzero(chain==i)
        logs[select] = history[frame[select]]
    del saved
    stats['unique'] = len(roots)
    local = _spin_energy(s,roots,sec,hop,den,threads,chunk,logs)
    return occ,final,stats,local[index.reshape(-1)]


def _spin_energy(s,x,sec,hop,den,threads,chunk,cache=None):
    if min(threads,chunk,len(x))<1:
        raise ValueError('Invalid projected energy batch')
    def run(start):
        rows = x[start:start+chunk]
        logs = _images(s,0.,sec.inverse,rows) if cache is None else cache[start:start+chunk]
        roots = sec.inverse[:,rows].transpose(1,0,2).copy()
        active = np.isfinite(logs.real)
        local = np.zeros(logs.shape,complex)
        if active.any():
            local[active] = _sector_values(s,roots[active],hop,den,1,chunk)
        out = np.empty(len(rows),complex)
        for i,log in enumerate(logs):
            w,norm,scale,_ = _parts(log,sec.coeff,False)
            if norm==0:
                raise ValueError('Projected node in spin energy pool')
            value = w@local[i]
            for h in np.flatnonzero(~active[i]):
                value += sec.coeff[h]*_node(s,roots[i,h],hop,scale)
            out[i] = value/norm
        if not np.isfinite(out).all():
            raise FloatingPointError('Nonfinite spinful projected energy')
        return out
    return np.concatenate(_map(run,list(range(0,len(x),chunk)),threads))
