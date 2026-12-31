"""Spatial PAV at fixed (N_up,N_down) for the two-species kernel interface.

This module takes prepared orbital arrays and explicit Hamiltonian terms.
It implements neither spin rotations nor a spinful parameter optimizer.
Orbital order is up[0:L], down[L:2L]. Spinless TR is deliberately rejected.
"""
from dataclasses import replace
import numpy as np
from fullpf_sectors import _check_sector, _edges, _sector_values, sector_proposals
from fullpf_kernels import _map, _root_logs, image_table
from fullpf_projected_sampler import (_walk, _images, _parts, correction_schedule,
                                      apply_gauge_logs, intrinsic_log_and_coeff)


def spin_maps(sector,sites):
    if sector.real or sector.inverse.shape[1]!=sites:
        raise ValueError('Use a spatial sector of the physical sites without spinless TR')
    mask = getattr(sector,'gauge_mask',None)
    if mask is not None and np.any(mask):
        # Both species carry the same Ruby B parity. The down-spin
        # offset preserves the sublattice index only on complete cells.
        if sites%6 or np.shape(mask)!=(len(sector.forward),):
            raise ValueError('Signed sectors need complete Ruby cells and one sign per map')
        b = np.arange(sites)%6 >= 3
        change = b[sector.forward]^b
        if np.any(change != change[:,:1]):
            raise ValueError('Spatial map mixes the two triangle sublattices')
    p = np.hstack([sector.forward,sector.forward+sites])
    return replace(sector,forward=p,inverse=np.argsort(p,axis=1))


def _check_couplings(sec, matrix, gauge=False):
    """Compare on the union of the original and permuted nonzeros.

    The inverse pass also checks a zero that maps to a nonzero, with
    the same asymmetric allclose tolerance as the full dense comparison.
    """
    i,j = np.nonzero(matrix)
    if not len(i):
        return
    value = matrix[i,j]
    mask = getattr(sec,'gauge_mask',None) if gauge else None
    signed = mask is not None and np.any(mask)
    if signed:
        parity = np.where(np.arange(len(matrix))%6 >= 3,-1,1)
    block = max(1,131072//len(i))
    for start in range(0,len(sec.forward),block):
        sl = slice(start,start+block)
        p,q = sec.forward[sl],sec.inverse[sl]
        a,b = p[:,i],p[:,j]
        target = matrix[a,b]
        back = matrix[q[:,i],q[:,j]]
        if signed:
            use = mask[sl,None]
            target *= np.where(use,parity[a]*parity[b],1)
            back *= np.where(use,parity[i]*parity[j],1)
        if (not np.allclose(value,target,rtol=1.e-12,atol=1.e-13)
                or not np.allclose(back,value,rtol=1.e-12,atol=1.e-13)):
            raise ValueError('Requested operation changes a supplied spin-orbital coupling')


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
    _check_couplings(sec,h,gauge=True)
    _check_couplings(sec,d)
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
    table = image_table(s,len(x)*(1+tests)*len(sec.coeff))
    def run(i):
        rows = x[i:i+1]
        log = apply_gauge_logs(_images(s,0.,sec.inverse,rows,table),sec,rows)[0]
        return _walk(s,0.,sec.inverse,sec.forward,sec.coeff,False,x[i],log,
                     slots[i],empty[i],gi[i],repl,logu[i],np.empty(0),pick[i],outer[i],
                     bounds,warm,stride,frames,False,global_filter,local_filter,
                     getattr(sec,'gauge_mask',None),u+d >= 40,table)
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
    # A rejected endpoint has identical image amplitudes and local energy.
    # Preserve the input slot order (including fermionic signs) within rows.
    if len(x)>1:
        roots,index = np.unique(x,axis=0,return_inverse=True)
        if len(roots)<len(x):
            local = _spin_energy(s,roots,sec,hop,den,threads,chunk)
            return local[index.reshape(-1)]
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
    # Each row expands into a whole spatial orbit. Keep the inner image
    # batch size even when there are fewer configurations than one batch.
    span = min(chunk,(len(x)+threads-1)//threads)
    # For a few unevenly distributed rows, parallelize the existing
    # image chunks within each pool instead. Keep the same boundaries
    # even for complex hoppings and at nodes. Never nest worker teams.
    inside = (threads>1 and len(x)<4*threads and len(x)%threads!=0
              and len(hop[0]) and len(sec.coeff)>=threads*chunk)
    outer,inner = (1,threads) if inside else (threads,1)
    visits = len(x)*len(sec.coeff) if cache is None or len(hop[0]) else 0
    table = image_table(s,visits)
    def run(start):
        rows = x[start:start+span]
        roots = sec.inverse[:,rows].transpose(1,0,2).copy()
        if cache is None and len(hop[0]) and 40 <= x.shape[1] <= 192:
            # Capture log Pf from the energy sweep before summing images.
            logs = np.empty(roots.shape[:2],complex)
            local = _sector_values(s,roots.reshape(-1,x.shape[1]),hop,den,inner,chunk,
                                   logs.ravel(),table).reshape(logs.shape)
            apply_gauge_logs(logs,sec,rows)
            active = np.isfinite(logs.real)
            local[~active] = 0.
        else:
            logs = (apply_gauge_logs(_images(s,0.,sec.inverse,rows,table),sec,rows)
                    if cache is None else cache[start:start+span])
            active = np.isfinite(logs.real)
            local = np.zeros(logs.shape,complex)
            if active.any():
                local[active] = _sector_values(s,roots[active],hop,den,inner,chunk,table=table)
        out = np.empty(len(rows),complex)
        for i,log in enumerate(logs):
            w,norm,scale,_ = _parts(log,sec.coeff,False)
            if norm==0:
                raise ValueError('Projected node in spin energy pool')
            value = w@local[i]
            for h in np.flatnonzero(~active[i]):
                _,factor = intrinsic_log_and_coeff(sec,rows[i],h,log[h])
                value += factor*_node(s,roots[i,h],hop,scale)
            out[i] = value/norm
        if not np.isfinite(out).all():
            raise FloatingPointError('Nonfinite spinful projected energy')
        return out
    return np.concatenate(_map(run,list(range(0,len(x),span)),outer))
