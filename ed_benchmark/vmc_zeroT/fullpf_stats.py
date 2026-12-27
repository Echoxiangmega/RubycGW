"""Diagnostics of *independent* validation chains, separate from line-search ESS."""
import numpy as np


def energy_diagnostics(local, chains):
    """Classical split R-hat and a conservative variance-ratio ESS estimate.

    Compare the sample variance with the variance of full-chain means,
    including autocorrelation and between-chain disagreement. This is a
    precision diagnostic of E only. No inference about other observables.
    """
    a = np.asarray(local).real
    if chains < 2 or len(a) % chains:
        return {}
    a = a.reshape(-1,chains)
    frames = len(a)
    result = dict(energy_chain_frames=frames,energy_independent_chains=chains)
    if frames < 4:
        return result
    error = float(a.mean(0).std(ddof=1)/np.sqrt(chains))
    variance = float(a.var(ddof=1))
    result.update(energy_chain_error=error,
                  energy_ess_estimate=min(a.size,variance/error**2) if error>0 else None)
    half = frames//2
    split = np.hstack((a[:half], a[-half:]))
    within = split.var(0,ddof=1).mean()
    between = split.mean(0).var(ddof=1)
    result['energy_split_rhat'] = float(np.sqrt((half-1)/half+between/within)) if within>0 else None
    return result
