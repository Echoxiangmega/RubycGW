"""Direct coherent LC/CO/CDW estimators, including projected-wavefunction nodes.

Measure <psi|O_a O_b|psi> by acting on the sampled ket, not by multiplying
local O estimates (which misses O|psi> on exact zeros of psi).  Only one
reference triangle per sublattice is needed for momentum eigenstates.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
from fullpf_kernels import (jit, parameters, _map, _row_data, _matrix, _inverse, _products)
from fullpf_transitions import incoming, workspace, jastrow_field
from fullpf_projected_sampler import _parts
from fullpf_projected_order import _weighted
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
    maps = [g.translate(dr) for dr in g.reps] if translational else list(subgroup)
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
def _corr_kernel(s, roots, logs, inverse, coeff, real, constant, sites, op,
                 anchors, edges, sample_weights, probes, offsets):
    m, nt, ne = len(roots),len(sites),len(edges)
    jm = np.zeros((m,nt,4), np.complex128)
    hops = np.zeros((ne,2), np.complex128)
    gram = np.zeros((len(anchors),4,nt,4), np.complex128)
    jseconds = np.zeros((m,2),np.complex128)
    index = np.empty(len(s[0]),np.int64)
    reverse = incoming(s)
    work = workspace(s,reverse)
    pt = np.empty((roots.shape[1],len(s[0])),np.complex128)
    for b,physical in enumerate(roots):
        amp,den,scale,_ = _parts(logs[b],coeff,real)
        if den == 0:
            raise ValueError('Projected node in correlations')
        # Linear direct O_a O_b, optional unbiased quadrature, never
        # multiply stochastic image estimates.
        w = probe_weights(amp,probes,offsets[b])
        for im,p in enumerate(inverse):
            node = not np.isfinite(logs[b,im].real)
            weight = np.conj(coeff[im]/den if node else
                             w[im]/den)
            if weight == 0 and not node:
                continue
            contact = 0j if node else weight
            x = p[physical]
            index[:] = -1
            for slot,i in enumerate(x):
                index[i] = slot
            r = _row_data(s,x)
            a = _matrix(s,x,r,pt)
            inv,safe = _inverse(a)
            gt,h = _products(s,x,r,inv,True,None,pt)
            field = jastrow_field(s,x)
            single = np.zeros((nt,3,3),np.complex128)
            active = np.zeros((nt,3,3),np.bool_)
            for ti in range(nt):
                for bb in range(3):
                    i = p[sites[ti,bb]]
                    if index[i] < 0:
                        continue
                    for aa in range(3):
                        k = p[sites[ti,aa]]
                        if i == k:
                            value = contact
                        elif index[k] < 0:
                            value = _weighted(s,reverse,work,index,x,r,a,inv,gt,h,field,safe,
                                              i,k,-1,-1,weight,node,constant-scale)
                        else:
                            continue
                        active[ti,aa,bb] = True
                        single[ti,aa,bb] = value
                        if real:
                            value = complex(value.real,0.)
                        for c in range(4):
                            jm[b,ti,c] += op[ti,aa,bb,c]*value
            # One-body bond maps for all bonds, including intertriangle edges.
            for ee in range(ne):
                for d in range(2):
                    k,i = p[edges[ee,d]],p[edges[ee,1-d]]
                    if index[i]>=0 and index[k]<0:
                        value = _weighted(s,reverse,work,index,x,r,a,inv,gt,h,field,safe,
                                          i,k,-1,-1,weight,node,constant-scale)
                        hops[ee,d] += sample_weights[b]*(complex(value.real,0.) if real else value)
            for ar,ti in enumerate(anchors):
                for tj in range(nt):
                    for bb in range(3):
                        i = p[sites[ti,bb]]
                        for aa in range(3):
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
                                    for c in range(4):
                                        v = op[ti,aa,bb,c]*value
                                        for d in range(4):
                                            gram[ar,c,tj,d] += sample_weights[b]*v*op[tj,cc,dd,d]
                                    v = op[ti,aa,bb,0]*op[tj,cc,dd,0]*value
                                    jseconds[b,0] += v
                                    sign = 1 if sites[ti,0]%6//3 == sites[tj,0]%6//3 else -1
                                    jseconds[b,1] += sign*v
    jseconds /= len(anchors)*nt
    return jm,hops,gram,jseconds


def expand_gram(gram, anchors, perms, nt):
    if perms is None:
        return gram
    out = np.zeros((nt,4,nt,4),complex)
    for p in perms:
        for a,ref in enumerate(anchors):
            out[p[ref]][:,p,:] = gram[a]
    return out


def measure_correlations(trial,theta,x,logs,sec,out,chains,probes=0,seed=210,subgroup=None):
    start = perf_counter()
    n = np.zeros((len(x),trial.g.Ns))
    np.put_along_axis(n,x,1.,axis=1)
    weights = np.ones(len(x))/len(x)
    acc = OrderAccumulator(trial,weights)
    sites,op,anchors,perms = plans(trial,acc,sec.q is not None,subgroup)
    prep = trial.prepare(theta)
    s = parameters(prep)
    edges = np.asarray([(e.i,e.j) for e in trial.g.edges],np.int64)
    offsets = np.random.default_rng(seed).random(len(x))
    def run(i):
        return _corr_kernel(s,x[i::chains].copy(),logs[i::chains].copy(),sec.inverse,
                            sec.coeff,sec.real,prep.jconstant,sites,op,anchors,edges,
                            np.full(len(x[i::chains]),1./len(x[i::chains])),probes,offsets[i::chains].copy())
    results = _map(run,list(range(chains)),trial.pf_threads)
    nt = len(sites)
    local = np.empty((len(x),nt,4),complex)
    rawsecond = np.empty((len(x),2),complex)
    for i,(means,hop,gram,js) in enumerate(results):
        local[i::chains] = means
        rawsecond[i::chains] = js
    gram = expand_gram(np.mean([r[2] for r in results],axis=0),anchors,perms,nt)
    # Symmetrize only the final MC estimates of Hermitian Gram matrices.
    gram = (gram+gram.transpose(2,3,0,1).conj())*.5
    acc.density = weights@n
    acc.nn = n.T@(weights[:,None]*n)
    acc.rho = np.mean([r[1] for r in results],axis=0)
    acc.jm = local[:,:,0].mean(axis=0)
    acc.jj = gram[:,0,:,0]
    # Original pseudospin format is ordered by cell then sublattice, not by cycles().
    order = np.argsort(sites[:,0])
    acc.pm = local[:,order,1:].mean(axis=0).ravel()
    acc.pp = gram[order][:,1:,order,1:].reshape(trial.g.Ns,trial.g.Ns)
    acc.jsamples = [local[:,:,0]]
    acc.jsecondsamples = rawsecond.real
    acc.chain_jj = np.array([expand_gram(r[2],anchors,perms,nt)[:,0,:,0] for r in results])
    acc.chain_jm = np.array([means[:,:,0].mean(axis=0) for means,_,_,_ in results])
    acc.consumed = len(x)
    acc.bm = np.sum((acc.rho[:,0]+acc.rho[:,1])*trial.star)/len(edges)
    acc.b2 = None # BOW fluctuations are not part of the LC/CO/CDW direct kernel.
    acc.measurement_name = 'coherent_projected_direct_operator_products'
    num = n.reshape(len(n),-1,3).sum(axis=2)
    acc.triangle_probs = np.array([(num==k).mean() for k in range(4)])
    ev = Evaluation(x,np.zeros(len(x)),weights,0.,np.zeros(len(x)),0.)
    summary = measure_orders(trial,theta,ev,Path(out),chains=chains,pair_samples=0,
                             accumulated=acc)
    summary.update(correlation_measurement_seconds=perf_counter()-start,
                   correlation_reference_triangles=len(anchors),
                   correlation_image_probes=probes)
    return summary
