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

ESTIMATOR_VERSION='raw_bra_PHpsi_v2'

def image_hpsi_over_raw(trial,theta,prep,sector,occ,image_log,raw_log,v,batch):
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
        work=_energy_scratch(s,trial.edge_i,trial.edge_j)
        fallback=[]
        for i in rows:
            roots=_pull(sector.inverse,occ[i])
            bad=~np.isfinite(image_log[i].real)
            good=np.flatnonzero(~bad)
            for start in range(0,len(good),batch):
                idx=good[start:start+batch]
                el,_=_energy(s,roots[idx],trial.edge_i,trial.edge_j,trial.edge_t,float(v),
                             False,None,None,work,None)
                invalid=~np.isfinite(el)
                bad[idx]=invalid
                out[i,idx[~invalid]]=np.exp(image_log[i,idx[~invalid]]-raw_log[i])*el[~invalid]
            if bad.any():fallback.append((i,roots[bad],np.flatnonzero(bad)))
        return fallback
    for failed in _map(run,np.array_split(np.arange(m),min(trial.pf_threads,m)),trial.pf_threads):
        for i,roots,idx in failed:
            for x,j in zip(roots,idx):
                value,_=_fallback(trial,theta,prep,x,image_log[i,j],1.,raw_log[i].real,v,False)
                out[i,j]=value*np.exp(-1j*raw_log[i].imag)
    if not np.isfinite(out).all():raise ValueError('Nonfinite H psi image ratio')
    return out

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
        hratio=image_hpsi_over_raw(trial,theta,prep,combined,occ[sl],z,logs[sl,0],cfg['V'],v.batch)
        for j,entry in enumerate(coeff):
            if entry is None: continue
            ix,c=zip(*entry)
            w=ratio[:,ix]@np.asarray(c)
            W[sl,j]=w;H[sl,j]=(hratio[:,ix]@np.asarray(c))/trial.g.Ns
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
                unique_images=len(maps),sampler=stats,sectors=result)
