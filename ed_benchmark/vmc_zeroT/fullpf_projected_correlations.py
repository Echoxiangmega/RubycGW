"""Direct coherent LC/CO/CDW estimators, including projected-wavefunction nodes.

Measure <psi|O_a O_b|psi> by acting on the sampled ket, not by multiplying
local O estimates (which misses O|psi> on exact zeros of psi).  Only one
reference triangle per sublattice is needed for momentum eigenstates.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
from fullpf_kernels import (jit, parameters, _map, _row_data, _matrix, _pair_products)
from fullpf_kernels import _checked_green, _hop_support, _hop_mask, _fill_local, image_table
from fullpf_transitions import incoming, workspace, jastrow_field, jastrow_change
from fullpf_lc_cache import make_cache,cache_single,additive,pair_cached
from fullpf_projected_sampler import _gauge_parity, _check_image_table
from fullpf_projected_sampler import _parts
from fullpf_projected_order import _weighted, _add_order_image, _operator_gauge_sign
from fullpf_projected import probe_weights
from unrestricted_observables import OrderAccumulator, measure_orders
from unrestricted_ansatz import Evaluation


def plans(trial, acc, translational, subgroup=None):
    g = trial.g
    tri = np.asarray(acc.triangles, dtype=np.int64)
    nt = len(tri)
    lookup = {tuple(sorted(lp)): i for i,lp in enumerate(tri)}
    # Use site-number ordering within each triangle; the oriented current
    # itself comes from the existing current_terms, not from this ordering.
    sites = np.sort(tri, axis=1)
    coeff = np.zeros((nt,3,3,4), complex)
    for h, lp in enumerate(sites):
        cell, sub = divmod(int(lp[0])//3, 2)
        for a,k in enumerate(lp):
            for b,i in enumerate(lp):
                if a != b:
                    for e,edge in enumerate(g.edges):
                        if (edge.i,edge.j)==(k,i):
                            coeff[h,a,b,0] = acc.jc[h,e,0]; break
                        if (edge.j,edge.i)==(k,i):
                            coeff[h,a,b,0] = acc.jc[h,e,1]; break
        for ax in range(3):
            for val, ops in acc.pterms[6*cell+3*sub+ax]:
                a = int(np.where(lp==ops[0][1])[0][0])
                b = int(np.where(lp==ops[1][1])[0][0])
                coeff[h,a,b,ax+1] += val
    if not translational and subgroup is None:
        return sites, coeff, np.arange(nt), None
    from fullpf_symmetry import translations
    maps = translations(g) if translational else list(subgroup)
    perms = np.array([[lookup[tuple(sorted(p[lp]))] for lp in sites] for p in maps])
    seen=set(); refs=[]
    for h in range(nt):
        if h in seen:
            continue
        orb=set(perms[:,h].tolist())
        if len(orb)!=len(maps) or seen.intersection(orb):
            raise ValueError('Translation action must have disjoint equal-sized orbits')
        seen.update(orb);refs.append(h)
    refs=np.array(refs,dtype=np.int64)
    if len(np.unique(perms[:,refs].ravel())) != nt:
        raise ValueError('Triangle translation orbit does not cover lattice')
    # Check that translation preserves every component in the physical frame.
    for p,perm in zip(maps,perms):
        for h in range(nt):
            order = [int(np.where(sites[perm[h]]==k)[0][0]) for k in p[sites[h]]]
            if not np.allclose(coeff[h],coeff[perm[h]][order][:,order]):
                raise ValueError('Translation does not preserve local order operators')
    return sites, coeff, refs, perms


@jit
def _sequential(index, i,k,j,l):
    """First j->l then i->k, with particle slots retained in the exterior product.

    Return final replacements, or -2 for a forbidden path. A return to the
    original configuration is contact. Slots carry the full Fock sign.
    """
    sj = index[j]
    if sj < 0 or (l != j and index[l] >= 0):
        return -2,-1,-1,-1
    si = index[i]
    if i == l:
        si = sj
    elif i == j:
        si = -1
    if si < 0:
        return -2,-1,-1,-1
    sk = index[k]
    if k == l:
        sk = sj
    elif k == j:
        sk = -1
    if k != i and sk >= 0:
        return -2,-1,-1,-1
    if si == sj:
        return (j,k,-1,-1) if k != j else (-1,-1,-1,-1)
    if i == k:
        return (j,l,-1,-1) if j != l else (-1,-1,-1,-1)
    if j == l:
        return i,k,-1,-1
    return i,k,j,l


@jit
def _anchor_support(s,sites,edges,inverse):
    """All possible single replacements in the measured operators.

    Use the actual pulled-back endpoints. This also covers a triangle
    edge with vanishing hopping and a supplied nonstandard site map.
    """
    n = len(s[0])
    covered = np.zeros((n,n),np.bool_)
    for p in inverse:
        for edge in edges:
            i,k = p[edge[0]],p[edge[1]]
            covered[min(i,k),max(i,k)] = True
        for tri in sites:
            for a in range(3):
                i,k = p[tri[a]],p[tri[(a+1)%3]]
                covered[min(i,k),max(i,k)] = True
    left,right = np.nonzero(covered)
    return _hop_support(s,left,right), left, right, covered


@jit
def _anchor_products(s,x,r,a,pt,local,sites,anchors,perm,reverse,index,buffers):
    """H = F + G P.T restricted to single hops and anchor cross terms.

    A two-triangle product has one hop on an anchor. Its low-rank update
    vectors are supported on the three sites and their backflow targets.
    Every cross term thus has one index in this set. Terms within either
    hop use the local single-hop support. No such truncation is used for
    arbitrary pair bonds or a one-body density matrix.
    """
    inv,safe,g,p,_ = _checked_green(s,x,r,a,pt,buffers)
    (rows,cols,h), left, right, active = local
    # For disjoint triangles, the response columns in a double hop
    # exclude both moving slots. Each remaining response also exists
    # in the corresponding single hop. Cross terms and same-triangle
    # exchanges are covered by the complete anchor block below.
    _hop_mask(s,reverse,left,right,index,active)
    _fill_local(s[0],g,p,rows,cols,h,active)
    marked = np.zeros(len(p),np.bool_)
    for ti in anchors:
        for u in sites[ti]:
            i = perm[u]
            marked[i] = True
            for j in s[1][i]:
                marked[j] = True
    indices = np.flatnonzero(marked)
    block = g[indices] @ p.T
    for b,i in enumerate(indices):
        for j in range(len(p)):
            if j==i or (j<i and marked[j]):
                continue
            value = s[0][i,j]+block[b,j]
            h[i,j],h[j,i] = value,-value
    return inv,safe,g.T,h


@jit
def _corr_kernel(s, roots, logs, inverse, coeff, real, constant, sites, op,
                 anchors, edges, sample_weights, probes, offsets, order=None, visits=None, lc_only=False,gauge_mask=None,reuse_lc=True,mirror_full=True,table=None):
    _check_image_table(s,table)
    m, nt, ne = len(roots),len(sites),len(edges)
    nc=1 if lc_only else 4
    mirror=(lc_only or mirror_full) and len(anchors)==nt
    if mirror:
        for ar,ti in enumerate(anchors):
            if ar!=ti:mirror=False
    jm = np.zeros((m,nt,nc), np.complex128)
    hops = np.zeros((ne,2), np.complex128)
    gram = np.zeros((len(anchors),nc,nt,nc), np.complex128)
    jseconds = np.zeros((m,3),np.complex128)
    index = np.empty(len(s[0]),np.int64)
    reverse = incoming(s)
    work = workspace(s,reverse)
    # The shared joint pair-origin kernel is dominated by pair
    # transitions and showed no stable benefit from this LC cache.
    # Keep its established path; standalone full channels do benefit.
    reuse_lc=reuse_lc and order is None and len(s[0])>=144 and s[1].shape[1]>1
    cache=make_cache(s,reverse,nt*9 if reuse_lc else 0)
    pt = np.empty((roots.shape[1],len(s[0])),np.complex128)
    local = buffers = None
    if (order is None and len(s[0])>=144 and 40<=roots.shape[1]<=192
            and 4*len(anchors)<=nt):
        local = _anchor_support(s,sites,edges,inverse)
        shape = (len(s[0]),roots.shape[1])
        buffers = np.empty(shape,np.complex128),np.empty(shape,np.complex128)
    for b,physical in enumerate(roots):
        amp,den,scale,_ = _parts(logs[b],coeff,real)
        if den == 0:
            raise ValueError('Projected node in correlations')
        # In a nearly cancelled projected root, even tiny roundoff in
        # algebraically identical reused minors can be magnified by 1/Phi.
        # Preserve the original full transition calculation in that case.
        # This is a numerical fallback, not a modification of the estimator.
        can_reuse = reuse_lc and abs(den) > 1.e-6*np.sum(np.abs(amp))
        # Linear direct O_a O_b, optional unbiased quadrature, never
        # multiply stochastic image estimates.
        w = probe_weights(amp,probes,offsets[b])
        gp=_gauge_parity(physical) if gauge_mask is not None else 1
        for im,p in enumerate(inverse):
            node = not np.isfinite(logs[b,im].real)
            signed=gauge_mask is not None and gauge_mask[im]
            coef0=coeff[im]*(-1 if gp<0 and signed else 1)
            weight = np.conj(coef0/den if node else
                             w[im]/den)
            if weight == 0 and not node:
                continue
            contact = 0j if node else weight
            x = p[physical]
            index[:] = -1
            for slot,i in enumerate(x):
                index[i] = slot
            r = _row_data(s,x)
            a = _matrix(s,x,r,pt,table)
            if local is None:
                inv,safe,gt,h = _pair_products(s,x,r,a,pt)
            else:
                inv,safe,gt,h = _anchor_products(s,x,r,a,pt,local,sites,anchors,p,reverse,index,buffers)
            field = jastrow_field(s,x)
            if order is not None:
                origins,bonds,differences,spatial,pair,rho = order
                ids = origins[b] if visits is None else origins[visits[b]:visits[b+1]].reshape(-1)
                _add_order_image(s,reverse,work,index,x,r,a,inv,gt,h,field,safe,p,
                                 weight,node,constant-scale,real,ids,bonds,
                                 differences,spatial,pair,rho,None,signed)
            cached=can_reuse and safe and not node
            if cached:cache[0][:]=0
            single = np.zeros((nt,3,3),np.complex128)
            active = np.zeros((nt,3,3),np.bool_)
            for ti in range(nt):
                for bb in range(3):
                    i = p[sites[ti,bb]]
                    if index[i] < 0:
                        continue
                    for aa in range(3):
                        if lc_only and op[ti,aa,bb,0]==0:continue
                        k = p[sites[ti,aa]]
                        if i == k:
                            value = contact
                        elif index[k] < 0:
                            ratio=cache_single(s,reverse,index,r,inv,gt,h,i,k,cache,9*ti+3*aa+bb) if cached else complex(np.nan,0.)
                            if np.isfinite(ratio) and abs(ratio)>=1.e-10:
                                value=weight*(np.conj(ratio)*np.exp(jastrow_change(s[4],field,i,k,-1,-1)))
                            else:
                                value = _weighted(s,reverse,work,index,x,r,a,inv,gt,h,field,safe,
                                                  i,k,-1,-1,weight,node,constant-scale)
                        else:
                            continue
                        active[ti,aa,bb] = True
                        single[ti,aa,bb] = value
                        if real:
                            value = complex(value.real,0.)
                        for c in range(nc):
                            jm[b,ti,c] += op[ti,aa,bb,c]*value
            # One-body bond maps for all bonds, including intertriangle edges.
            for ee in range(ne):
                for d in range(2):
                    k,i = p[edges[ee,d]],p[edges[ee,1-d]]
                    if index[i]>=0 and index[k]<0:
                        value = _weighted(s,reverse,work,index,x,r,a,inv,gt,h,field,safe,
                                          i,k,-1,-1,weight,node,constant-scale)
                        if signed:value *= _operator_gauge_sign(i,k)
                        hops[ee,d] += sample_weights[b]*(complex(value.real,0.) if real else value)
            for ar,ti in enumerate(anchors):
                for tj in range(nt):
                    if mirror and tj<ti:continue
                    for bb in range(3):
                        i = p[sites[ti,bb]]
                        for aa in range(3):
                            if lc_only and op[ti,aa,bb,0]==0:continue
                            k = p[sites[ti,aa]]
                            if ti != tj and not active[ti,aa,bb]:
                                continue
                            for dd in range(3):
                                j = p[sites[tj,dd]]
                                for cc in range(3):
                                    if not active[tj,cc,dd]:
                                        continue
                                    l = p[sites[tj,cc]]
                                    if ti != tj:
                                        if i == k:
                                            value = single[tj,cc,dd]
                                        elif j == l:
                                            value = single[ti,aa,bb]
                                        else:
                                            ratio=complex(np.nan,0.)
                                            if cached and additive(s,i,k,j,l):
                                                ratio=pair_cached(s,inv,gt,h,cache,9*ti+3*aa+bb,9*tj+3*cc+dd,work[-1])
                                            if np.isfinite(ratio) and abs(ratio)>=1.e-10:
                                                value=weight*(np.conj(ratio)*np.exp(jastrow_change(s[4],field,i,k,j,l)))
                                            else:
                                                value = _weighted(s,reverse,work,index,x,r,a,inv,gt,h,
                                                    field,safe,i,k,j,l,weight,node,constant-scale)
                                    else:
                                        ii,kk,jj,ll = _sequential(index,i,k,j,l)
                                        if ii == -2:
                                            continue
                                        if ii == -1:
                                            value = contact
                                        else:
                                            # A number-preserving 3-site operator product has
                                            # at most one net replacement (possibly a slot swap).
                                            value = _weighted(s,reverse,work,index,x,r,a,inv,gt,h,
                                                field,safe,ii,kk,jj,ll,weight,node,constant-scale)
                                    if real:
                                        value = complex(value.real,0.)
                                    for c in range(nc):
                                        v = op[ti,aa,bb,c]*value
                                        for d in range(nc):
                                            term=sample_weights[b]*v*op[tj,cc,dd,d]
                                            gram[ar,c,tj,d] += term
                                            if mirror and not lc_only and ti!=tj:
                                                # Every number-preserving
                                                # bilinear on one triangle
                                                # commutes with every other
                                                # triangle bilinear. Reverse
                                                # operator order transposes
                                                # both site and channel.
                                                gram[tj,d,ti,c] += term
                                    v = op[ti,aa,bb,0]*op[tj,cc,dd,0]*value
                                    if mirror and ti!=tj:
                                        if lc_only:gram[tj,0,ti,0]+=sample_weights[b]*v
                                        v*=2.
                                    jseconds[b,0] += v
                                    sign = 1 if sites[ti,0]%6//3 == sites[tj,0]%6//3 else -1
                                    jseconds[b,1] += sign*v
                                    if ti==tj:jseconds[b,2] += v
    if len(anchors):jseconds /= len(anchors)*nt
    return jm,hops,gram,jseconds


def expand_gram(gram, anchors, perms, nt):
    if perms is None:
        return gram
    nc=gram.shape[1]
    out = np.zeros((nt,nc,nt,nc),complex)
    for p in perms:
        for a,ref in enumerate(anchors):
            out[p[ref]][:,p,:] = gram[a]
    return out


def _chain_correlations(s,x,logs,sec,constant,sites,op,anchors,edges,probes,offsets,order,lc_only=False,table=None):
    """Reuse deterministic contractions within a chain, preserving all visits.

    LC/CO moments and bond estimates are linear in the number of visits.
    Pair origins, in contrast, are random per visit. Keep every draw, even
    for repeated configurations. Frame-resolved data return in Markov order.
    """
    restore = visits = None
    weights = np.full(len(x),1./len(x))
    if not probes and len(x)>1:
        _,first,ids,counts = np.unique(x,axis=0,return_index=True,return_inverse=True,
                                      return_counts=True)
        ids = ids.reshape(-1)
        if len(first)<len(x) and np.array_equal(logs,logs[first][ids]):
            # Stable order of first occurrence and of origins in each group.
            sequence = np.argsort(first)
            restore = np.argsort(sequence)[ids]
            first = first[sequence]
            x,logs,offsets = x[first],logs[first],offsets[first]
            counts = counts[sequence]
            weights = counts/len(restore)
            if order is not None:
                order = (order[0][np.argsort(restore,kind='stable')],)+order[1:]
                visits = np.r_[0,counts.cumsum()]
    args=(s,x,logs,sec.inverse,sec.coeff,sec.real,constant,sites,op,anchors,edges,weights,probes,offsets,order,visits)
    means,hop,gram,seconds=_corr_kernel(*args,lc_only,getattr(sec,'gauge_mask',None),table=table)
    if restore is not None:
        means,seconds = means[restore],seconds[restore]
    return means,hop,gram,seconds


def measure_correlations(trial,theta,x,logs,sec,out,chains,probes=0,seed=210,subgroup=None,
                         joint=None,competition_only=False):
    if competition_only and (joint is not None or probes):
        raise ValueError('Competition-only measurement uses exact LC products, no joint pair calculation or probes')
    if joint is not None and probes:
        raise ValueError('Shared measurements require full image sums')
    start = perf_counter()
    n = np.zeros((len(x),trial.g.Ns))
    np.put_along_axis(n,x,1.,axis=1)
    weights = np.ones(len(x))/len(x)
    acc = OrderAccumulator(trial,weights)
    sites,op,anchors,perms = plans(trial,acc,sec.q is not None,subgroup)
    prep = trial.prepare(theta)
    s = parameters(prep)
    edges = (np.empty((0,2),np.int64) if competition_only else np.asarray([(e.i,e.j) for e in trial.g.edges],np.int64))
    offsets = np.random.default_rng(seed).random(len(x))
    ng = len(sec.coeff)
    table = image_table(s,len(x)*min(ng,probes or ng))
    def run(i):
        order = None if joint is None else joint.buffers(i)
        return _chain_correlations(s,x[i::chains].copy(),logs[i::chains].copy(),sec,
                                   prep.jconstant,sites,op,anchors,edges,probes,
                                   offsets[i::chains].copy(),order,competition_only,table)
    results = _map(run,list(range(chains)),trial.pf_threads)
    if joint is not None:
        joint.finish()
    nt = len(sites)
    nc=1 if competition_only else 4
    local = np.empty((len(x),nt,nc),complex)
    rawsecond = np.empty((len(x),3),complex)
    for i,(means,hop,gram,js) in enumerate(results):
        local[i::chains] = means
        rawsecond[i::chains] = js
    gram = expand_gram(np.mean([r[2] for r in results],axis=0),anchors,perms,nt)
    # Symmetrize only the final MC estimates of Hermitian Gram matrices.
    gram = (gram+gram.transpose(2,3,0,1).conj())*.5
    acc.density = weights@n
    acc.nn = n.T@(weights[:,None]*n)
    acc.jm = local[:,:,0].mean(axis=0)
    acc.jj = gram[:,0,:,0]
    acc.jsamples = [local[:,:,0]]
    acc.jsecondsamples = rawsecond.real
    acc.correlation_image_probes=probes
    acc.chain_jj = np.array([expand_gram(r[2],anchors,perms,nt)[:,0,:,0] for r in results])
    acc.chain_jm = np.array([means[:,:,0].mean(axis=0) for means,_,_,_ in results])
    acc.consumed = len(x)
    num = n.reshape(len(n),-1,3).sum(axis=2)
    acc.triangle_probs = np.array([(num==k).mean() for k in range(4)])
    ev = Evaluation(x,np.zeros(len(x)),weights,0.,np.zeros(len(x)),0.)
    if competition_only:
        from order_competition import competition_only_summary
        summary=competition_only_summary(trial,ev,acc,Path(out),chains)
    else:
        acc.rho = np.mean([r[1] for r in results],axis=0)
        # Original pseudospin format is ordered by cell then sublattice, not by cycles().
        order = np.argsort(sites[:,0])
        acc.pm = local[:,order,1:].mean(axis=0).ravel()
        acc.pp = gram[order][:,1:,order,1:].reshape(trial.g.Ns,trial.g.Ns)
        acc.bm = np.sum((acc.rho[:,0]+acc.rho[:,1])*trial.star)/len(edges)
        acc.b2 = None # BOW fluctuations are not part of the LC/CO/CDW direct kernel.
        acc.measurement_name = 'coherent_projected_direct_operator_products'
        summary = measure_orders(trial,theta,ev,Path(out),chains=chains,pair_samples=0,
                                 accumulated=acc)
    summary.update(correlation_measurement_seconds=perf_counter()-start,
                   correlation_reference_triangles=len(anchors),
                   correlation_image_probes=probes)
    return summary
