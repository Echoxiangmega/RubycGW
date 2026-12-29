"""Complete ordinary space-group sector enumeration and shared raw PAV screen.

For a real, translation-invariant H and Hermitian projector P_a,
w_a=<psi|P_a|psi>/||psi||², n_a=<H psi|P_a psi>/||psi||².
Under p=|psi|²/||psi||² estimate them by R_a=(P_a psi)/psi
and E_loc* R_a. The correlated ratio n_a/w_a is a screening estimate,
not a bound or a reason to permanently discard a sector.
"""
from fractions import Fraction
from dataclasses import replace
import numpy as np
from fullpf_symmetry import Sector,projectors,little_irreps,momentum_vector

def momentum_label(g,q):
    return ','.join(str(Fraction(float(x)).limit_denominator(len(g.reps))) for x in q)

def enumerate_sectors(g):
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

def overlap_screen(trial,theta,cfg,rows,a,samples,seed):
    """One raw Markov chain pool; share raw local H and image Pfaffians."""
    import run_fullpf_vap as vap
    from fullpf_projected_sampler import image_logs
    from fullpf_periodic_projection import periodic_trial,quotient
    from types import SimpleNamespace
    v=SimpleNamespace(**dict(a,seed=seed,eval_samples=samples,eval_probes=0))
    ident=projectors(trial.g,'off','none')
    sampler=vap.sampler(trial,ident,v,0)
    occ,logs,stats=sampler.draw(theta,samples,v.eval_burn,v.eval_thin)
    el,_=vap.validation_values(trial,theta,ident,cfg['V'],occ,logs,v.batch,0,seed)
    prep=trial.prepare(theta)
    p=periodic_trial(trial,cfg) if cfg.get('restricted_periodic72') else None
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
        for m,c in zip(sec.forward,sec.coeff):
            if abs(c)<1e-15: continue
            key=tuple(m)
            if key not in maps: maps[key]=len(maps)
            entry.append((maps[key],c))
        coeff.append(entry);result.append(dict(r))
    fw=np.asarray(list(maps),dtype=np.int64)
    # Evaluate each symmetry image after unsorted pullback (fermionic sign).
    combined=Sector(fw,np.argsort(fw,axis=1),np.ones(len(fw),complex),False,None,'none',0.)
    # Chunk to avoid storing huge complex roots for a large orbit.
    W=np.zeros((samples,len(rows)),complex); H=np.zeros_like(W)
    for start in range(0,samples,256):
        sl=slice(start,min(start+256,samples)); z=image_logs(prep,combined,occ[sl])
        with np.errstate(over='ignore',invalid='ignore'):
            ratio=np.exp(z-logs[sl,0,None])
        if not np.isfinite(ratio).all():
            raise ValueError('Nonfinite overlap ratios; increase raw sampling / inspect nodes')
        for j,entry in enumerate(coeff):
            if entry is None: continue
            ix,c=zip(*entry)
            w=ratio[:,ix]@np.asarray(c)
            W[sl,j]=w;H[sl,j]=el[sl].conj()*w/trial.g.Ns
    for j,r in enumerate(result):
        if coeff[j] is not None:
            r.update(chain_estimate(W[:,j],H[:,j],v.chains))
            r.update(weight_imag=float(W[:,j].mean().imag),
                     numerator_imag=float(H[:,j].mean().imag))
    # Completeness is pointwise, not a statistical statement.
    w_res=float(np.max(abs(W.sum(axis=1)-1)))
    h_res=float(np.max(abs(H.sum(axis=1)-el.conj()/trial.g.Ns)))
    if w_res>1e-7 or h_res>1e-7*max(1,float(np.max(abs(el/trial.g.Ns)))):
        raise ValueError(f'Sector resolution of identity failed: norm {w_res:g}, H {h_res:g}')
    return dict(samples=samples,raw_energy_per_site=float(el.mean().real/trial.g.Ns),
                weight_completeness_max=w_res,energy_completeness_max=h_res,
                unique_images=len(maps),sampler=stats,sectors=result)
