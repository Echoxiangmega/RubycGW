"""Complete ordinary space-group sector enumeration and shared raw PAV screen.

For a real, translation-invariant H and Hermitian projector P_a,
w_a=<psi|P_a|psi>/||psi||², n_a=<psi|P_a H|psi>/||psi||².
Under p=|psi|²/||psi||² estimate R_a=(P_a psi)/psi and (P_a H psi)/psi.
The image Hamiltonian numerator must be evaluated even at intrinsic nodes:
E_loc* R_a can lose terms at raw nodes. The correlated ratio n_a/w_a is a
screening estimate, not a bound or a reason to permanently discard a sector.
"""
from fractions import Fraction
import numpy as np
from fullpf_symmetry import Sector,projectors,little_irreps,momentum_vector

def momentum_label(g,q):
    return ','.join(str(Fraction(float(x)).limit_denominator(len(g.reps))) for x in q)

def enumerate_sectors(g,gauge=False,nf=None):
    if gauge:
        from fullpf_gauge_symmetry import gauge_sectors
        actual_nf=nf if nf is not None else getattr(g,'_vmc_particle_number',None)
        if actual_nf is None:raise ValueError('Gauge sector roster requires fixed particle number')
        return gauge_sectors(g,actual_nf)
    rows=[]
    for q0 in g.permitted_momenta():
        label=momentum_label(g,q0)
        q=momentum_vector(g,label)
        for name in little_irreps(g,q):
            sec=projectors(g,label,name)
            rows.append(dict(id=f's{len(rows):03d}',momentum=label,point=name,
                    q=sec.q.tolist(),real_sector=bool(np.max(abs(sec.coeff.imag))<1e-12),
                    projection=sec.description()))
    return rows

def conjugate_sector_pairs(rows):
    """Map exact TR-equivalent labels using the actual little-group irreps.
    For a dihedral group the irreps are real; a cyclic m maps to -m mod n.
    Do not identify unrelated point-group irreps at the same q.
    """
    def key(q):
        return tuple(float(x) for x in np.round(np.mod(np.asarray(q),1.),10)%1)
    lookup={(key(r['q']),r['point']):r['id'] for r in rows}
    out={}
    for r in rows:
        q=key(r['q']);p=r['point']
        if p.startswith(('lg_m','sg_m')):
            prefix=p[:4]
            n=sum(x['point'].startswith(prefix) and key(x['q'])==q for x in rows)
            if n<2:raise ValueError('Incomplete cyclic little-group irreps')
            p=f'{prefix}{(-int(p[4:]))%n}'
        partner=lookup.get((key(-np.asarray(q)),p))
        if partner is None:raise ValueError(f'Missing TR-conjugate sector for {r["id"]}')
        out[r['id']]=partner
    if any(out[out[k]]!=k for k in out):raise ValueError('TR sector map is not an involution')
    return out


def select_shortlist(rows,budget=2,target_q=None,target_sector_id=None):
    """Conservative exploratory shortlist, always retaining dominant raw support.

    One choice is the largest combined TR-pair weight (using the better
    supported starting representative). The remaining choices minimize
    resolved PAV energy, preferring stronger support among estimates within
    two combined SE. A low/unresolved weight is not a lower bound or proof
    the sector cannot win. budget=0 keeps the complete original enumeration.
    """
    if budget<0:raise ValueError('Negative sector budget')
    partners=conjugate_sector_pairs(rows)
    if budget==0:return [dict(r,selection_reason='exhaustive',tr_partner=partners[r['id']]) for r in rows]
    byid={r['id']:r for r in rows};groups={}
    for r in rows:
        members=tuple(sorted({r['id'],partners[r['id']]}))
        if members in groups:continue
        candidates=[byid[i] for i in members]
        # The exact optimized TR-related result has an equal-energy
        # conjugate. For this particular raw, use the superior resolved PAV
        # start; among statistically close starts favor stronger overlap.
        valid=[x for x in candidates if x.get('pav_E_per_site') is not None and x.get('pav_E_per_site_error') is not None]
        if valid:
            lo=min(valid,key=lambda x:x['pav_E_per_site'])
            near=[x for x in valid if x['pav_E_per_site']-lo['pav_E_per_site']<=2*np.hypot(x['pav_E_per_site_error'],lo['pav_E_per_site_error'])]
            rep=max(near,key=lambda x:(x.get('weight') or 0.,x['id']))
        else:
            rep=max(candidates,key=lambda x:(x.get('weight') or 0.,x['id']))
        weight=sum(max(0.,x.get('weight') or 0.) for x in candidates)
        groups[members]=dict(rep=rep,weight=weight)
    remaining=list(groups.values())
    selected=[]
    def add(g,why):
        r=g['rep'];partner=byid[partners[r['id']]]
        selected.append(dict(r,selection_reason=why,tr_partner=partner['id'],
                             tr_partner_momentum=partner['momentum'],tr_partner_point=partner['point'],
                             tr_group_weight=g['weight']))
        remaining.remove(g)
    dominant=max(remaining,key=lambda g:(g['weight'],g['rep']['id'])) if remaining else None
    if target_sector_id is not None:
        if target_sector_id not in partners:raise ValueError("Targeted random sector not in sector table")
        partner=partners[target_sector_id]
        group=groups[tuple(sorted({target_sector_id,partner}))]
        if target_q is not None:
            target=np.asarray(target_q,dtype=float);q=np.asarray(byid[target_sector_id]["q"])
            if not any(np.allclose(d,np.rint(d),atol=1e-9,rtol=0) for d in (q-target,q+target)):
                raise ValueError("Targeted irrep and momentum disagree")
        add(group,"targeted_random_q_irrep")
    elif target_q is not None:
        target=np.asarray(target_q,dtype=float)
        def matches(group):
            q=np.asarray(group['rep']['q'])
            return any(np.allclose(d,np.rint(d),atol=1e-9,rtol=0) for d in (q-target,q+target))
        eligible=[g for g in remaining if matches(g)]
        if not eligible:raise ValueError('Targeted random momentum is not in sector table')
        add(max(eligible,key=lambda g:(g['weight'],g['rep']['id'])),'targeted_random_momentum')
    if any(dominant is g for g in remaining) and len(selected)<budget:
        add(dominant,'dominant_raw_weight')
    def resolved(g):
        r=g['rep'];return r.get('pav_E_per_site') is not None and r.get('pav_E_per_site_error') is not None
    while remaining and len(selected)<budget:
        valid=[g for g in remaining if resolved(g)]
        if valid:
            lo=min(valid,key=lambda g:g['rep']['pav_E_per_site'])
            el=lo['rep']['pav_E_per_site'];er=lo['rep']['pav_E_per_site_error']
            near=[g for g in valid if g['rep']['pav_E_per_site']-el<=2*np.hypot(er,g['rep']['pav_E_per_site_error'])]
            winner=max(near,key=lambda g:(g['weight'],-g['rep']['pav_E_per_site'],g['rep']['id']))
            add(winner,'competitive_pav_within_2se')
        else:
            add(max(remaining,key=lambda g:(g['weight'],g['rep']['id'])),'unresolved_pav_exploratory_weight')
    return selected

def select_explicit_sectors(rows, labels):
    """Request specific physical sectors without changing the screen roster.

    Each label is the stable sector id or exact momentum:point from the
    coverage CSV. Unlike the exploratory shortlist, never substitute a
    different momentum/irrep merely because its projected weight is larger.
    """
    byid={r['id']:r for r in rows}
    bylabel={f"{r['momentum']}:{r['point']}":r for r in rows}
    partners=conjugate_sector_pairs(rows);out=[];seen=set()
    for label in labels:
        r=byid.get(label) or bylabel.get(label)
        if r is None and label.startswith('gamma:'):
            r=bylabel.get('0,0:'+label.split(':',1)[1])
        if r is None:raise ValueError(f'Unknown physical sector {label}; use id or momentum:point from the screen')
        if r['id'] in seen:continue
        seen.add(r['id']);p=byid[partners[r['id']]]
        out.append(dict(r,selection_reason='explicit_coverage_fill',tr_partner=p['id'],
                        tr_partner_momentum=p['momentum'],tr_partner_point=p['point']))
    if not out:raise ValueError('No explicit physical sector selected')
    return out


def chain_estimate(weights,numerators,chains):
    """Independent-chain ratio SE retaining E/weight covariance."""
    wc=np.asarray(weights).real.reshape(-1,chains).mean(axis=0)
    nc=np.asarray(numerators).real.reshape(-1,chains).mean(axis=0)
    w=float(wc.mean()); n=float(nc.mean())
    werr=float(wc.std(ddof=1)/np.sqrt(chains))
    resolved=bool(np.isfinite(w+n+werr) and w>max(5*werr,1e-12))
    e=n/w if resolved else None
    err=float((nc-e*wc).std(ddof=1)/np.sqrt(chains)/w) if resolved else None
    return dict(weight=w,weight_error=werr,numerator_per_site=n,
            pav_E_per_site=e,pav_E_per_site_error=err,
            status='resolved' if resolved else 'unresolved_weight')

ESTIMATOR_VERSION='raw_bra_PHpsi_v2'

def image_hpsi_over_raw(trial,theta,prep,sector,occ,image_log,raw_log,v,batch,local=None):
    """Exact (H psi)(g^-1 x)/psi(x), including nodes of individual images.

    Raw samples x have nonzero psi. At an image node evaluate H psi with
    the same exact cofactor/neighbor fallback used in projected energies.
    The numerator is shared across all sector projectors.
    """
    from fullpf_kernels import parameters,_energy,_energy_scratch,_map
    from fullpf_projected_sampler import _pull
    from fullpf_projected import _fallback
    s=parameters(prep);m,ng=image_log.shape
    out=np.empty((m,ng),complex)
    def run(rows):
        work=_energy_scratch(s,trial.edge_i,trial.edge_j) if local is None else None
        fallback=[]
        for i in rows:
            roots=_pull(sector.inverse,occ[i]) if local is None else None
            bad=~np.isfinite(image_log[i].real)
            good=np.flatnonzero(~bad)
            for start in range(0,len(good),batch):
                idx=good[start:start+batch]
                if local is None:
                    el,_=_energy(s,roots[idx],trial.edge_i,trial.edge_j,trial.edge_t,float(v),
                                 False,None,None,work,None)
                else:
                    el=local[i,idx]
                invalid=~np.isfinite(el)
                bad[idx]=invalid
                out[i,idx[~invalid]]=np.exp(image_log[i,idx[~invalid]]-raw_log[i])*el[~invalid]
            if bad.any():
                if roots is None:roots=_pull(sector.inverse,occ[i])
                fallback.append((i,roots[bad],np.flatnonzero(bad)))
        return fallback
    for failed in _map(run,np.array_split(np.arange(m),min(trial.pf_threads,m)),trial.pf_threads):
        for i,roots,idx in failed:
            for x,j in zip(roots,idx):
                value,_=_fallback(trial,theta,prep,x,image_log[i,j],1.,raw_log[i].real,v,False)
                out[i,j]=value*np.exp(-1j*raw_log[i].imag)
    if not np.isfinite(out).all():raise ValueError('Nonfinite H psi image ratio')
    return out

def overlap_screen(trial,theta,cfg,rows,a,samples,seed,drawn=None):
    """One raw Markov chain pool; share raw local H and image Pfaffians."""
    import run_fullpf_vap as vap
    from fullpf_projected import image_energy_logs
    from fullpf_periodic_projection import periodic_trial,quotient,restrict
    from types import SimpleNamespace
    v=SimpleNamespace(**dict(a,seed=seed,eval_samples=samples,eval_probes=0))
    ident=projectors(trial.g,'off','none')
    if drawn is None:
        sampler=vap.sampler(trial,ident,v,0)
        occ,logs,stats=sampler.draw(theta,samples,v.eval_burn,v.eval_thin)
    else:
        # The guarded commuted screen used the identical raw projector,
        # model, fresh RNG stream and complete sampling frames. Preserve
        # the original sample order rather than drawing it a second time.
        occ,logs,stats=drawn
        if occ.shape!=(samples,trial.nf) or logs.shape!=(samples,1):
            raise ValueError('Incompatible reused raw screen pool')
    el,_=vap.validation_values(trial,theta,ident,cfg['V'],occ,logs,v.batch,0,seed)
    prep=trial.prepare(theta)
    p=periodic_trial(trial,cfg) if cfg.get('restricted_periodic72') else None
    if p is not None:restrict(trial,p,theta)
    # Merge image roots across all nonvanishing projectors. The periodic
    # quotient is exact only for the still-tied raw state.
    maps={}; coeff=[]; result=[]
    for r in rows:
        sec=projectors(trial.g,r['momentum'],r['point'])
        if p is not None:
            try:sec=quotient(p,sec)
            except ValueError as exc:
                if 'incompatible with zero supercell momentum' not in str(exc):raise
                result.append(dict(**r,status='zero_by_supercell',weight=0.,weight_error=0.,
                          numerator_per_site=0.,pav_E_per_site=None,pav_E_per_site_error=None))
                coeff.append(None);continue
        entry=[]
        mask=getattr(sec,'gauge_mask',None)
        if mask is None:mask=np.zeros(len(sec.coeff),bool)
        for m,c,sg in zip(sec.forward,sec.coeff,mask):
            if abs(c)<1e-15: continue
            key=tuple(m)
            if key not in maps: maps[key]=len(maps)
            entry.append((maps[key],c,sg))
        coeff.append(entry);result.append(dict(r))
    fw=np.asarray(list(maps),dtype=np.int64)
    # Evaluate each symmetry image after unsorted pullback (fermionic sign).
    combined=Sector(fw,np.argsort(fw,axis=1),np.ones(len(fw),complex),False,None,'none',0.)
    # Repeated frames must keep their original chain and multiplicity.
    # Only the deterministic image work is shared. A joint sweep returns
    # both log Pf and the local energy, with the same H psi fallback at nodes.
    distinct,first,index=np.unique(occ,axis=0,return_index=True,return_inverse=True)
    index=index.reshape(-1)
    W=np.zeros((len(first),len(rows)),complex); H=np.zeros_like(W)
    for start in range(0,len(first),256):
        sl=slice(start,start+256)
        z,local=image_energy_logs(prep,combined,distinct[sl],cfg['V'],v.batch)
        raw=logs[first[sl],0]
        with np.errstate(over='ignore',invalid='ignore'):
            ratio=np.exp(z-raw[:,None])
        if not np.isfinite(ratio).all():
            raise ValueError('Nonfinite overlap ratios; increase raw sampling / inspect nodes')
        hratio=image_hpsi_over_raw(trial,theta,prep,combined,distinct[sl],z,raw,cfg['V'],v.batch,local)
        for j,entry in enumerate(coeff):
            if entry is None: continue
            ix,c,sg=zip(*entry)
            if any(sg):
                from fullpf_gauge_symmetry import parity_B
                weights=np.asarray(c)[None,:]*np.where(np.asarray(sg)[None,:],parity_B(distinct[sl])[:,None],1)
                W[sl,j]=np.sum(ratio[:,ix]*weights,axis=1)
                H[sl,j]=np.sum(hratio[:,ix]*weights,axis=1)/trial.g.Ns
            else:
                w=ratio[:,ix]@np.asarray(c)
                W[sl,j]=w;H[sl,j]=(hratio[:,ix]@np.asarray(c))/trial.g.Ns
    W,H=W[index],H[index]
    for j,r in enumerate(result):
        if coeff[j] is not None:
            r.update(chain_estimate(W[:,j],H[:,j],v.chains))
            r.update(weight_imag=float(W[:,j].mean().imag),
                     numerator_imag=float(H[:,j].mean().imag))
    # Completeness is pointwise, not a statistical statement.
    w_res=float(np.max(abs(W.sum(axis=1)-1)))
    h_res=float(np.max(abs(H.sum(axis=1)-el/trial.g.Ns)))
    if w_res>1e-7 or h_res>1e-7*max(1,float(np.max(abs(el/trial.g.Ns)))):
        raise ValueError(f'Sector resolution of identity failed: norm {w_res:g}, H {h_res:g}')
    return dict(estimator=ESTIMATOR_VERSION,samples=samples,raw_energy_per_site=float(el.mean().real/trial.g.Ns),
                weight_completeness_max=w_res,energy_completeness_max=h_res,
                unique_images=len(maps),unique_configurations=len(first),sampler=stats,sectors=result)
