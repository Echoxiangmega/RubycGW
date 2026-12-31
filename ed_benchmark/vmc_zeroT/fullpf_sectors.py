"""Fixed (N_up,N_down) proposal layer for a two-species Pfaffian.

Orbital order is up[0:L], down[L:2L]. All pairing blocks may be nonzero
and backflow can couple the species. No spin Hamiltonian is assumed.
"""
import operator
import numpy as np


def _sizes(sites, n_up, n_down):
    l,u,d = (operator.index(v) for v in (sites,n_up,n_down))
    if l <= 0 or not (0 <= u <= l and 0 <= d <= l) or (u+d)%2 or u+d == 0:
        raise ValueError('Need positive site count and a positive even total in allowed spin sectors')
    if u in (0,l) and d in (0,l):
        raise ValueError('There is only one configuration in this sector')
    return l,u,d


def random_sector(rng, count, sites, n_up, n_down):
    """Uniform unordered configurations, independent between sectors."""
    l,u,d = _sizes(sites,n_up,n_down)
    out = np.empty((count,u+d),dtype=np.int64)
    for x in out:
        x[:u] = np.sort(rng.choice(l,u,replace=False))
        x[u:] = l+np.sort(rng.choice(l,d,replace=False))
    return out


def sector_proposals(rng, chains, steps, sites, n_up, n_down, global_probability=.05):
    """Pick an occupied slot uniformly among mobile species.

    The compiled sampler stores unsorted particle slots. The first n_up
    slots stay up throughout. Down holes follow exactly L-n_up up holes
    in the globally sorted empty list. Both forward and reverse proposal
    probabilities therefore depend only on the two conserved counts.
    """
    l,u,d = _sizes(sites,n_up,n_down)
    if not 0. < global_probability < 1. or min(chains,steps)<1:
        raise ValueError('Use positive batch sizes and 0 < global_probability < 1')
    shape = chains,steps
    slots = rng.integers(u if u==l else 0, u if d==l else u+d,size=shape)
    down = slots >= u
    available = np.where(down,l-d,l-u)
    empty = rng.integers(available) + down*(l-u)
    mask = rng.random(shape)<global_probability
    logu = np.log(rng.random(shape))
    glob = np.full(shape,-1,dtype=np.int64)
    total = int(mask.sum())
    glob[mask] = np.arange(total)
    return slots,empty,glob,random_sector(rng,total,l,u,d),logu


def _check_sector(s,starts,n_up):
    starts = np.asarray(starts)
    if len(s)!=6:
        raise ValueError('Expected prepared Pfaffian parameters')
    f,sites,weights,nu,j,rows = s
    if (f.ndim!=2 or f.shape[0]!=f.shape[1] or not len(f) or sites.ndim!=2
            or len(sites)!=len(f) or sites.shape[1]<1 or sites.dtype.kind not in 'iu'
            or weights.shape!=sites.shape or j.shape!=f.shape or rows.shape!=(len(f),)
            or sites.min()<0 or sites.max()>=len(f)
            or not np.array_equal(sites[:,0],np.arange(len(f)))
            or (sites.shape[1]==1 and np.any(weights))
            or np.iscomplexobj(j) or np.iscomplexobj(rows) or not np.isrealobj(nu)
            or not np.isfinite(nu) or not all(np.isfinite(v).all() for v in (f,weights,j,rows))
            or not np.allclose(f,-f.T,rtol=1.e-13,atol=1.e-14)
            or not np.allclose(j,j.T,rtol=1.e-13,atol=1.e-14)
            or not np.allclose(rows,j.sum(axis=1),rtol=1.e-12,atol=1.e-13)):
        raise ValueError('Inconsistent two-species Pfaffian parameters')
    s = (np.ascontiguousarray(f,complex),np.ascontiguousarray(sites,np.int64),
         np.ascontiguousarray(weights,complex),float(nu),np.ascontiguousarray(j,float),
         np.ascontiguousarray(rows,float))
    if (starts.ndim!=2 or starts.dtype.kind not in 'iu' or len(s[0])%2 or
            s[0].shape!=(len(s[0]),len(s[0]))):
        raise ValueError('Expected integer starts and two equal orbital sectors')
    chains,nf = starts.shape
    l,u,d = _sizes(len(s[0])//2,n_up,nf-n_up)
    if (np.any(starts<0) or np.any(starts>=2*l) or
            np.any(np.diff(np.sort(starts,axis=1),axis=1)==0) or
            np.any(starts[:,:u]>=l) or np.any(starts[:,u:]<l)):
        raise ValueError('Invalid sector start or incorrect particle slot order')
    starts = np.ascontiguousarray(starts,dtype=np.int64)
    return s,starts,l,u,d


def sector_draw(s, starts, n_up, rng, frames, burn=16, thin=2, threads=1,
                global_probability=.05, sweep_size=None, dense=False,
                global_filter=False, local_filter=False):
    """Use fused single-hop and whole-state moves at fixed spin populations.

    Supply prepared kernel arrays and one nonzero start per chain. Output is
    (interleaved snapshots, final starts, stats). This function only draws
    from the variational probability and does not evaluate an energy.
    """
    from fullpf_kernels import _chain,_map
    s,starts,l,u,d = _check_sector(s,starts,n_up)
    chains,nf = starts.shape
    sweep = nf if sweep_size is None else operator.index(sweep_size)
    if min(chains,frames,thin,sweep,threads)<1 or burn<0:
        raise ValueError('Invalid spin chain schedule')
    steps = sweep*(burn+frames*thin)
    slots,empty,gi,repl,logu = sector_proposals(rng,chains,steps,l,u,d,global_probability)
    def sample(i):
        return _chain(s,starts[i],slots[i],empty[i],gi[i],repl,logu[i],
                      sweep,burn,thin,frames,dense,np.empty(0),global_filter,local_filter,
                      nf >= 40)
    results = _map(sample,list(range(chains)),threads)
    snapshots = np.stack([r[0] for r in results],axis=1).reshape(-1,nf)
    final = np.stack([r[1] for r in results])
    if any(not np.all((x<l).sum(axis=1)==u) for x in (snapshots,final)):
        raise RuntimeError('Spin-sector conservation failed')
    stats = dict(n_up=u,n_down=d,attempted=steps*chains,accepted=sum(r[2] for r in results),
                 global_attempted=len(repl),global_accepted=sum(r[3] for r in results),
                 local_screened=sum(r[10] for r in results),
                 rebuilds=sum(r[5] for r in results),fallbacks=sum(r[6] for r in results))
    return snapshots,final,stats


def _edges(data,ns,hopping):
    """Normalize sparse orbital terms, adding each user entry exactly once."""
    if data is None:
        return np.empty(0,np.int64),np.empty(0,np.int64),np.empty(0,complex if hopping else float)
    i,j,v = map(np.asarray,data)
    if (i.ndim!=1 or i.shape!=j.shape or i.shape!=v.shape or
            i.dtype.kind not in 'iu' or j.dtype.kind not in 'iu' or
            np.any(i<0) or np.any(j<0) or np.any(i>=ns) or np.any(j>=ns) or
            not np.isfinite(v).all()):
        raise ValueError('Invalid orbital indices or sparse coupling array')
    if hopping and (np.any(i==j) or np.any((i<ns//2)!=(j<ns//2))):
        raise ValueError('Specify distinct spin-conserving hopping endpoints')
    if not hopping and np.iscomplexobj(v):
        raise ValueError('Density couplings must be real')
    return (np.ascontiguousarray(i,np.int64),np.ascontiguousarray(j,np.int64),
            np.ascontiguousarray(v,complex if hopping else float))


def sector_local_energy(s,occ,n_up,hopping,density=None,threads=1,chunk=32):
    """Local H psi/psi for a specified number-conserving two-species model.

    hopping=(i,j,t) adds t c_i^dagger c_j + conj(t) c_j^dagger c_i once
    per entry. density=(a,b,v) adds v*n_a*n_b, including a=b for a site
    potential. All indices are spin orbitals in the sector_draw order.
    No implicit minus sign, spin copy, chemical potential or interaction.
    Configurations must have nonzero amplitude.
    """
    s,occ,l,u,d = _check_sector(s,occ,n_up)
    chunk,threads = operator.index(chunk),operator.index(threads)
    if min(chunk,threads,len(occ))<1:
        raise ValueError('Positive chunk length, workers and samples required')
    return _sector_values(s,occ,_edges(hopping,2*l,True),_edges(density,2*l,False),threads,chunk)


def _sector_values(s,occ,hop,den,threads,chunk,signed_logs=None,table=None):
    """Validated arrays only. Spatial images preserve the two populations."""
    from fullpf_kernels import _energy,_energy_scratch,_map
    i,j,t = hop
    a,b,v = den
    complex_hopping = bool(np.any(t.imag))
    real,imag = np.ascontiguousarray(t.real),np.ascontiguousarray(t.imag)
    # Each call owns its thread-local storage. Reuse the graph, mask
    # and minor work across chunks without sharing any writable rows.
    from threading import local as thread_local
    scratch = thread_local()
    if signed_logs is not None and (not len(i) or signed_logs.shape!=(len(occ),)):
        raise ValueError('Joint energy logs require hopping terms and one slot per image')
    def run(start):
        x = occ[start:start+chunk]
        signed = None if signed_logs is None else (signed_logs[start:start+chunk],0.)
        if len(i):
            if not hasattr(scratch,'work'):
                scratch.work = _energy_scratch(s,i,j) if len(occ)>chunk else None
            work = scratch.work
            local,hops = _energy(s,x,i,j,real,0.,complex_hopping,None,None,work,None,signed,None,table)
            if complex_hopping:
                # For an occupied i in the bra, the ket loses a j. The
                # signed Pfaffian ratio includes the reordering parity.
                local += 1j*((hops[:,:,0]-hops[:,:,1])@imag)
        else:
            local = np.zeros(len(x),complex)
        if len(a):
            filled = np.zeros((len(x),len(s[0])),bool)
            filled[np.arange(len(x))[:,None],x] = True
            local += (filled[:,a]&filled[:,b])@v
        # At a zero image the caller evaluates H psi by summing neighbors.
        valid = local if signed is None else local[~np.isneginf(signed[0].real)]
        if not np.isfinite(valid).all():
            raise FloatingPointError('Nonfinite sector local energy, check for wavefunction nodes')
        return local
    return np.concatenate(_map(run,list(range(0,len(occ),chunk)),threads))
