"""Optimal real component of an already complex-projected state.

Only applicable to a self-conjugate physical projector with real coefficients
and a real Hamiltonian (not a separate time-reversal quantum number).
A single complex-state MC pool estimates the 2x2 generalized Rayleigh
quotient on {Re psi, Im psi}. This is an initialization/selection estimate,
not a replacement for independent energy measurement or VAP.
"""
import numpy as np

def real_subspace_matrices(logpsi,local_energy,weights=None):
    logpsi=np.asarray(logpsi);el=np.asarray(local_energy)
    if logpsi.ndim!=1 or logpsi.shape!=el.shape or not len(el) or not np.isfinite(logpsi).all() or not np.isfinite(el).all():
        raise ValueError('Expected finite complex-projected nonnode samples')
    amp=np.exp(1j*logpsi.imag)
    psi=np.column_stack([amp.real,amp.imag]);hp=amp*el
    hpsi=np.column_stack([hp.real,hp.imag])
    w=np.ones(len(el))/len(el) if weights is None else np.asarray(weights,dtype=float)
    if w.shape!=(len(el),) or np.any(w<0) or not np.isfinite(w).all() or w.sum()<=0:raise ValueError('Invalid sample weights')
    w=w/w.sum();S=psi.T@(w[:,None]*psi);H=psi.T@(w[:,None]*hpsi)
    return S,(H+H.T)*.5,psi,hpsi

def lowest_real_component(S,H,min_weight=.02):
    if not 0<min_weight<.5:raise ValueError('Minimum component weight must be in (0, 0.5)')
    eig,vec=np.linalg.eigh(S);keep=eig>=min_weight
    if not np.any(keep):raise ValueError('No resolved real component')
    L=vec[:,keep]/np.sqrt(eig[keep]);energy,Q=np.linalg.eigh(L.T@H@L)
    v=L@Q[:,0];v/=np.linalg.norm(v)
    # Multiplying a real projected wavefunction by -1 is immaterial.
    phase=float(np.arctan2(-v[1],v[0])%np.pi)
    v=np.array([np.cos(phase),-np.sin(phase)])
    return phase,v,eig,float(energy[0])

def optimal_real_phase(logpsi,local_energy,chains,Ns,min_weight=.02):
    from fullpf_sector_search import chain_estimate
    S,H,x,h=real_subspace_matrices(logpsi,local_energy)
    phase,v,eig,emin=lowest_real_component(S,H,min_weight)
    def evaluate(phi):
        u=np.array([np.cos(phi),-np.sin(phi)])
        a=x@u;b=h@u
        report=chain_estimate(a*a,a*b/Ns,chains)
        return dict(phase=float(phi),**report)
    selected=evaluate(phase)
    return dict(phase=phase,metric_eigenvalues=eig.tolist(),metric=S.tolist(),
        hamiltonian_per_site=(H/Ns).tolist(),estimated_min_E_per_site=emin/Ns,
        min_weight=min_weight,selected=selected,
        phase0=evaluate(0.),phase_pi2=evaluate(np.pi/2),
        resolved=selected['status']=='resolved',
        method='complex_pool_real_subspace_gen_eigen')
