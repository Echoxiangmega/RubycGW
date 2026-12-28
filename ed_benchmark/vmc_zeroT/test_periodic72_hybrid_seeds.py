"""All default hybrid array seeds must initialize on the production torus."""
import numpy as np
import run_unrestricted_vmc as runner
from run_periodic72_hybrid_vscan import PRESETS
from fullpf_periodic_projection import periodic_trial, lift
from periodic72_ansatz import seed_candidates, branch_rng_seed
from ruby_did_vmc import pairing_source


def test_default_array_seeds():
    cfg=dict(geometry='fullpf72',L1=2,L2=2,t=1.,t1=-.5,t2=.5,nf=None,filling='1/3',
             ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',
             pf_engine='fused',kernel_backend='numba',pf_threads=1,random_kind='mixed')
    g,nf=runner.geometry(cfg)
    full=runner.make_trial(g,nf,cfg); p=periodic_trial(full,cfg)
    assert (g.Ns,nf)==(288,96)
    seeds=seed_candidates(PRESETS,20)
    assert len(seeds)==32 and seeds[10:12]==['pf_dxy','pf_dx2y2']
    states={}
    for i,seed in enumerate(seeds):
        theta=p.initialize(seed,.09,.01,branch_rng_seed(2026,seed))
        assert theta.shape==(p.nparam,) and np.isfinite(theta).all(),seed
        assert np.linalg.norm(theta)>0,seed
        states[seed]=theta
        print(i,seed,'OK',flush=True)
    # A d initializer must genuinely contain its own pairing source, not
    # silently fall back to a normal seed. The RNG and determinant match.
    for label,form in [('pf_dxy','dxy'),('pf_dx2y2','dx2y2')]:
        source=pairing_source(g,1.,form)
        delta=p.pack(.09*np.sqrt(nf)*source/np.linalg.norm(source))
        assert np.linalg.norm(delta)>1.e-8
        np.testing.assert_allclose(states[label]-states['normal'],delta,atol=1.e-13)
        matrix,_,_=full.unpack(lift(full,p,states[label]))
        np.testing.assert_allclose(matrix,-matrix.T,atol=1.e-13)
    assert not np.allclose(states['pf_dxy'],states['pf_dx2y2'])
    print('PASS: all 32 seeds, physical d-wave sources distinct and preserved')


if __name__=='__main__':
    test_default_array_seeds()
