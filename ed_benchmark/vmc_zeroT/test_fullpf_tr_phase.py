"""Exact two-real-component Rayleigh quotient and real-projector tests."""
import argparse,json
from pathlib import Path
import numpy as np
from fullpf_tr_phase import real_subspace_matrices,lowest_real_component,optimal_real_phase
from remeasure_vmc_competitors import source,prepare
from fullpf_projected import ProjectedPool

def exact_test():
    rng=np.random.default_rng(33)
    for n in (4,37):
        H=rng.normal(size=(n,n));H=(H+H.T)*.5;psi=rng.normal(size=n)+1j*rng.normal(size=n);psi[0]=0
        norm=np.linalg.norm(psi);psi/=norm
        mask=abs(psi)>0
        S,E,_,_=real_subspace_matrices(np.log(psi[mask]),(H@psi)[mask]/psi[mask],abs(psi[mask])**2)
        mat=np.column_stack([psi.real,psi.imag])
        np.testing.assert_allclose(S,mat.T@mat,atol=1e-14)
        np.testing.assert_allclose(E,mat.T@H@mat,atol=1e-14)
        phi,v,eig,e=lowest_real_component(S,E,min_weight=1e-8)
        r=(np.exp(1j*phi)*psi).real
        np.testing.assert_allclose(r@H@r/(r@r),e,atol=1e-12)
        assert e<=min(E[0,0]/S[0,0],E[1,1]/S[1,1])+1e-12
    # Rank-one (TR-real up to global phase) does not blow up.
    psi=np.exp(0.7j)*np.array([1.,2.,-3.,5.]);psi/=np.linalg.norm(psi);H=np.eye(4)
    S,E,_,_=real_subspace_matrices(np.log(psi),(H@psi)/psi,abs(psi)**2)
    phi,v,eig,e=lowest_real_component(S,E)
    np.testing.assert_allclose(e,1,atol=1e-12)
    print('PASS exact real 2x2 generalized Rayleigh quotient including nodes/rank-one',flush=True)

def sampled(path,samples,threads):
    from slater_projected import SlaterSampler,evaluate as sl_eval
    from fullpf_projected_sampler import ProjectedSampler
    from fullpf_projected import evaluate as pf_eval
    from fullpf_symmetry import projectors
    from fullpf_sector_search import momentum_label
    from slater_periodic_chart import Chart
    from fullpf_periodic_projection import periodic_trial,quotient
    report=json.loads((path/'summary.json').read_text());cfg=json.loads((path/'config.json').read_text())
    c=source(dict(run_dir=str(path),V=report['V'],E_per_site=report['E_per_site']))
    t,theta,sec,p=prepare(c,threads);V=c['model']['V'];chains=32
    if sec.real or not np.allclose(sec.coeff.imag,0,atol=1e-12):raise ValueError('Source needs complex state in real physical sector')
    def draw(s,seed):
        if c['ansatz']=='slater':
            ch=SlaterSampler(t,s,seed,chains,124);evaluate=sl_eval
        else:
            ch=ProjectedSampler(t,s,seed,chains,124,False,.01,0.,0,1);evaluate=pf_eval
        x,ll,_=ch.draw(theta,samples,12,1);pool=ProjectedPool(s,x,ll)
        el=evaluate(t,theta,s,pool.occ,pool.logs,V)[0][pool.index]
        return pool.logpsi[pool.index],el
    ll,e=draw(sec,2026)
    info=optimal_real_phase(ll,e,chains,t.g.Ns)
    print(json.dumps(dict(ansatz=c['ansatz'],Ns=t.g.Ns,Nf=t.nf,seed=c['seed'],projection=p,**info)),flush=True)
    from fullpf_stats import energy_diagnostics
    for phase in (0.,np.pi/2,info['phase']):
        s=projectors(t.g,momentum_label(t.g,p['q']),p['point'],True,phase)
        if c['restricted_chart']:s=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']).quotient(s)
        if c['restricted_periodic72']:s=quotient(periodic_trial(t,cfg),s)
        try:
            _,e=draw(s,2030)
            diag=energy_diagnostics(e,chains)
            print(json.dumps(dict(independent_phase=float(phase),E_per_site=float(e.mean().real/t.g.Ns),
                 E_error=diag['energy_chain_error']/t.g.Ns,ESS=diag['energy_ess_estimate'],Rhat=diag['energy_split_rhat'])),flush=True)
        except ValueError as exc:
            if 'No nonzero projected starts' not in str(exc):raise
            print(json.dumps(dict(independent_phase=float(phase),unavailable=str(exc))),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path,nargs='*')
    p.add_argument('--samples',type=int,default=2048);p.add_argument('--threads',type=int,default=3);a=p.parse_args()
    exact_test()
    for path in a.source:sampled(path,a.samples,a.threads)
