"""Streaming wavefunction trust limits and held-out-chain line search checks.

These are step controls around K-BFGS, not a change to its identity initial
inverse Hessian or to the unrestricted wavefunction. No sample Jacobian is
retained. Reweighting ESS measures weight concentration, not autocorrelation.
"""
import numpy as np

from unrestricted_ansatz import Evaluation,block_error


def split_chains(samples,chains,fraction):
    """Reserve whole independent chains, never adjacent frames of one chain."""
    if fraction<=0 or chains<2 or samples//chains<4:
        return np.ones(samples,bool),None,chains,0
    held = min(chains-1,max(1,int(np.ceil(chains*fraction))))
    fit = np.arange(samples)%chains < chains-held
    return fit,~fit,chains-held,held


def subset_evaluation(ev,mask,chains=1):
    if mask is None:return None
    w = ev.weights[mask].copy();total = w.sum()
    if total<=0 or not np.isfinite(total):
        raise FloatingPointError('Zero/nonfinite subset weight')
    w /= total
    local = ev.local[mask]
    energy = float(np.dot(w,local).real)
    return Evaluation(ev.occ[mask],ev.logs[mask],w,energy,local,
        float(np.dot(w,abs(local-energy)**2)),block_error(local,chains),
        ess=float(1/(w@w)))


def limit_wavefunction_step(trial,theta,ev,delta,chunk,radius,progress=None):
    """Limit std[d log(Psi)] separately for orbitals, Jastrow and backflow.

    A single Euclidean norm on heterogeneous parameters lets noisy orbital
    directions suppress useful correlator updates. Local tangent limits keep
    all three blocks active. Exact finite-step ESS is still checked afterward.
    """
    if radius<=0:return delta.copy(),{}
    cuts = (0,2*trial.norb,2*trial.norb+trial.nj,trial.nparam)
    projections = np.empty((len(ev.occ),3),complex)
    if progress:progress(0,len(ev.occ),'streaming orbital/Jastrow/backflow step sensitivities')
    for start in range(0,len(ev.occ),chunk):
        sl = slice(start,start+chunk)
        o = trial.logderivatives(ev.occ[sl],theta)
        for k,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
            projections[sl,k] = o[:,lo:hi]@delta[lo:hi]
        if progress:progress(min(start+chunk,len(ev.occ)),len(ev.occ),'wavefunction step sensitivities')
    mean = ev.weights@projections
    spread = np.sqrt(np.maximum(0.,ev.weights@abs(projections-mean)**2))
    factors = np.minimum(1.,radius/np.maximum(spread,np.finfo(float).tiny))
    result = delta.copy()
    info = {}
    for k,(label,lo,hi) in enumerate(zip(('orbital','jastrow','backflow'),cuts,cuts[1:])):
        result[lo:hi] *= factors[k]
        info[label+'_tangent_std'] = float(spread[k])
        info[label+'_step_factor'] = float(factors[k])
    return result,info


def validation_check(before,after,chains,min_ess_fraction,sigma=0.):
    """Paired held-out difference with a chain/time block error estimate.

    Holding chains out of the force/curvature estimate reduces training-pool
    overfitting; it is not an unbiased final energy or a convergence proof.
    """
    change = after.energy-before.energy
    influence = len(after.weights)*after.weights*(after.local-after.energy)
    influence -= before.local-before.energy
    error = block_error(influence,chains)
    tolerance = sigma*error if np.isfinite(error) else 0.
    enough = after.ess>=min_ess_fraction*len(after.occ)
    return bool(enough and change<=tolerance),dict(
        E_validation_before=before.energy,E_validation_after=after.energy,
        validation_energy_change=change,validation_change_error=error,
        validation_ess=after.ess,validation_ess_ok=bool(enough),
        validation_passed=bool(enough and change<=tolerance))
