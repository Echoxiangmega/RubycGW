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


def check_final_checkpoint(run, summary):
    """Reject stale measurements after interruption of an extended run.

    The atomic checkpoint is newer than summary.json while continuing a
    previous training schedule. Copied results need no checkpoint.
    """
    import hashlib
    path = run/'checkpoint.npz'
    if not path.is_file():
        return
    with np.load(path,allow_pickle=False) as data:
        if 'step' in data and 'steps_completed' in summary:
            saved = int(data['step'])
            done = int(summary['steps_completed'])
            if saved!=done:
                raise ValueError(f'{run}: checkpoint at step {saved}, final summary at step '
                                 f'{done}. Finish training or use an archived evaluation.')
        expected = summary.get('final_parameter_sha256')
        if expected and hashlib.sha256(data['theta'].tobytes()).hexdigest()!=expected:
            raise ValueError(f'{run}: final parameters disagree with the training checkpoint')
