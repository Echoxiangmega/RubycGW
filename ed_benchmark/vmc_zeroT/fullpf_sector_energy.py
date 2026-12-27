"""Simultaneous PAV energies from one raw local energy per sample.

For G the finite space group use orbit RMS-normalized vectors a_g=U_g psi
and b_g=U_g H psi. The raw draw chooses a representative proportional
to |a_g|^2. The vector with the single entry |G| E_raw / conj(a_id)
is an unbiased Horvitz-Thompson estimator of b in orbit coordinates,
up to a common translation of the origin and the Fock sign. Correct
zero-probability orbit components explicitly. Contract only invariant
orbit inner products. Finite sample energy ratios need validation.
"""
import numpy as np
from fullpf_projected import _fallback


def orbit_action(t,theta,v,analysis,occ,logs,raw_energy):
    """Return projected H psi and overlap contributions before averaging."""
    orbit,order,q,c,little = analysis
    prep = t.prepare(theta)
    identity = np.flatnonzero(np.all(orbit.forward==np.arange(t.g.Ns),axis=1)).item()
    scale = logs.real.max(axis=1)
    amp = np.exp(logs-scale[:,None])
    norm = np.sqrt(np.mean(abs(amp)**2,axis=1))
    amp /= norm[:,None]
    scale += np.log(norm)
    if not np.isfinite(amp).all() or np.any(amp[:,identity]==0):
        raise ValueError('Expected a nonzero raw sample and finite orbit')
    h = np.zeros_like(amp)
    h[:,identity] = len(orbit.coeff)/amp[:,identity].conj()
    f = amp[:,order]@c
    overlap = h[:,order]@c
    h[:,identity] *= raw_energy
    for i,g in zip(*np.nonzero(np.isneginf(logs.real))):
        x = orbit.inverse[g,occ[i]]
        h[i,g],_ = _fallback(t,theta,prep,x,logs[i,g],1.,scale[i],v,False)
    action = h[:,order]@c
    values = {}
    for i in range(len(q)):
        y = f[:,:,i]
        def cross(z):
            return (np.mean(z.conj()*action[:,:,i],axis=1),
                    np.mean(z.conj()*overlap[:,:,i],axis=1))
        values[i,'none'] = cross(y)
        if len(order)==6 and little[i]:
            even = y[:,:3].mean(axis=1)
            odd = y[:,3:].mean(axis=1)
            values[i,'A1'] = cross(.5*(even+odd)[:,None])
            values[i,'A2'] = cross(.5*(even-odd)[:,None]*np.array([1,1,1,-1,-1,-1]))
            values[i,'E'] = cross(y-np.stack([even]*3+[odd]*3,axis=1))
    energy = sum(values[i,'none'][0] for i in range(len(q)))
    if not np.allclose(energy,raw_energy,atol=1.e-8,rtol=1.e-10):
        raise FloatingPointError('Momentum-resolved energies fail completeness')
    return values


def ratio_report(weights, pair, local, chains, sites):
    """Centered ratio with joint, leave-one-chain-out error propagation."""
    z,r = pair
    means = np.column_stack([x.real.reshape(-1,chains).mean(0) for x in
                             (weights,z,r,local)])
    total = means.sum(axis=0)
    delete = (total[None,:]-means)/(chains-1)
    def ratio(m):
        w,numerator,denom,offset = m.T
        return (offset+(numerator-offset*denom)/w)/sites
    if min(total[0]/chains,delete[:,0].min())<=1.e-14:
        return dict(PAV_E_per_site=None,PAV_chain_error=None,PAV_status='zero_or_unresolved')
    estimate = ratio(total/chains)
    leave = ratio(delete)
    err = float(np.sqrt((chains-1)*np.mean((leave-leave.mean())**2)))
    weight_err = means[:,0].std(ddof=1)/np.sqrt(chains)
    rerr = means[:,2].std(ddof=1)/np.sqrt(chains)
    status = 'weak_weight' if weights.mean()<5*max(weight_err,rerr) else 'screen_only'
    return dict(PAV_E_per_site=estimate,PAV_chain_error=err,PAV_status=status,
                PAV_overlap_check=r.real.mean(),PAV_overlap_error=rerr,
                raw_E_per_site=local.real.mean()/sites)
