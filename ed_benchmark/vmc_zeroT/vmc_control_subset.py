"""Paired, chain-aware subset gate for an optional stochastic SR line search.

The SR direction and final independent energy remain full exact coherent
estimates. Only early acceptance of a trial step is approximated, and
uncertain or rejected subset gates always fall back to the full pool.
"""
import numpy as np

def frame_subset(pool,chains,budget):
    """Select whole equally spaced chain frames, preserving multiplicity."""
    n=len(pool.index)
    if chains<4 or n%chains or budget%chains or not 4*chains<=budget<n:
        raise ValueError('Subset requires >=4 whole frames and fewer samples than the full pool')
    frames=n//chains;selected=budget//chains
    idx=np.linspace(0,frames-1,selected,dtype=np.int64)
    return pool.index.reshape(frames,chains)[idx]

def paired_decision(old_unique,ratio_unique,selected,new_unique,chains,threshold,sigma=4.,min_ess=.6):
    """Ratio estimator and delete-one-chain jackknife for paired energy change.

    The ratio is normalized on the whole original pool. We renormalize it
    on the selected frames and in every jackknife replicate; zero-weight
    proposed nodes must carry zero numerator.
    """
    old=np.asarray(old_unique)[selected].real
    ratio=np.asarray(ratio_unique)[selected]
    new=np.asarray(new_unique)[selected].real
    if selected.ndim!=2 or selected.shape[1]!=chains or np.any(ratio<0):
        raise ValueError('Invalid paired chain frames')
    weighted=np.zeros_like(ratio,dtype=float)
    mask=ratio>0
    weighted[mask]=ratio[mask]*new[mask]
    w=ratio.sum(axis=0);h=weighted.sum(axis=0);o=old.sum(axis=0)
    W=w.sum();H=h.sum();O=o.sum()
    n=selected.size;m=selected.shape[0]
    if (W<=0 or np.any(W-w<=0) or not np.isfinite(weighted).all() or not np.isfinite(old).all()):
        return dict(accept=False,delta=None,error=None,ess_fraction=0.,reason='nonfinite_or_no_weight')
    delta=H/W-O/n
    jk=(H-h)/(W-w)-(O-o)/(n-m)
    error=float(np.sqrt((chains-1)/chains*np.sum((jk-jk.mean())**2)))
    ess=float(W**2/(n*np.sum(ratio**2)))
    # A tiny near-zero jackknife error alone cannot create a positive
    # acceptance: the measured improvement still has to clear Armijo.
    accept=bool(np.isfinite(delta+error) and ess>=min_ess and delta+sigma*error<threshold)
    return dict(accept=accept,delta=float(delta),error=error,ess_fraction=ess,
                reason='paired_subset_clear_decrease' if accept else 'full_check_required')

def evaluate_gate(pool,w,el,chains,budget,threshold,evaluator,sigma=4.,min_ess=.6):
    """Evaluate exactly the distinct subset roots, and cache for fallback.

    evaluator takes unique-pool indices; returns complex local energies.
    Candidate logs/ESS must already have been computed over the full pool.
    """
    selected=frame_subset(pool,chains,budget)
    ids=np.unique(selected)
    values=np.full(len(pool.occ),np.nan+1j*np.nan)
    live=ids[w[ids]>0]
    values[live]=evaluator(live) if len(live) else 0j
    ratio=w/pool.weights
    report=paired_decision(el,ratio,selected,values,chains,threshold,sigma,min_ess)
    report.update(samples=selected.size,unique_evaluated=len(live))
    if len(live)<max(4*chains,selected.size//4):
        report.update(accept=False,reason='insufficient_distinct_roots_full_check')
    if report['accept']:
        return report,ids,values
    # Full fallback reuses the exact subset results, not a noisy surrogate.
    remaining=np.setdiff1d(np.flatnonzero(w>0),live,assume_unique=True)
    if len(remaining):values[remaining]=evaluator(remaining)
    return report,ids,values
