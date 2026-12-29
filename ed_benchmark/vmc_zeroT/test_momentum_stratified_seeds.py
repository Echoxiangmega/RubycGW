"""Production geometry coverage + exact determinant character and targeted shortlist."""
from collections import Counter
import numpy as np
import run_unrestricted_vmc as runner
from fullpf_periodic_projection import periodic_trial,lift
from momentum_stratified_seeds import target_plan,initialize
from periodic72_ansatz import branch_rng_seed
from fullpf_sector_search import enumerate_sectors,select_shortlist
from fullpf_projected_sampler import image_logs
from fullpf_symmetry import projectors

def test_momentum_seeds():
    for L1,L2,number,expected in [(1,1,20,8),(2,1,20,14),(2,2,26,26)]:
        cfg=dict(geometry='fullpf72',L1=L1,L2=L2,t=1.,t1=-.5,t2=.5,nf=None,
                 filling='11/36',ansatz='pfaffian',backflow='bond',jastrow_shells=4,
                 trial_kind='fullpf_only',kernel_backend='numpy',periodic_random_kind='sector')
        g,nf=runner.geometry(cfg);full=runner.make_trial(g,nf,cfg);p=periodic_trial(full,cfg)
        targets=set();backgrounds=Counter();modes=Counter()
        for i in range(number):
            seed=f'random_{i:04d}';plan=target_plan(g,seed)
            periodic=p if plan['compatible_periodic72'] else None
            theta,info=initialize(full,plan,.09,.5,branch_rng_seed(2026,seed),periodic)
            assert info['initial_q_verified'] and info['no_pairing_source']
            assert theta.shape==((p.nparam,) if periodic is not None else (full.nparam,))
            targets.add(info['target_momentum']);backgrounds[info['background']]+=1
            modes['tied' if periodic is not None else 'full']+=1
            if i in (1,5):
                expanded=lift(full,p,theta) if periodic is not None else theta
                # Actual Fock amplitudes include the antisymmetric sign under
                # translations. Compare the full physical projector directly.
                F=full.unpack(expanded)[0];rng=np.random.default_rng(812)
                from scipy.linalg import qr
                _,_,piv=qr(F,pivoting=True,mode='economic')
                occ0=np.sort(piv[:nf])[None,:].astype(np.int64)
                prep=full.prepare(expanded)
                ident=projectors(g,'off','none');sec=projectors(g,plan['target_momentum'],'none')
                base=image_logs(prep,ident,occ0)[0,0]
                out=image_logs(prep,sec,occ0)[0]
                assert np.isfinite(base.real)
                np.testing.assert_allclose(np.exp(out-base)@sec.coeff,1.,atol=1e-8)
                print('PASS actual Fock projector',g.Ns,plan['target_momentum'],flush=True)
        assert len(targets)==expected and backgrounds['lc_opposite']>=number//3
        print('PASS coverage',g.Ns,len(targets),backgrounds,modes,flush=True)
        rows=[dict(r,weight=1. if r['momentum']=='0,0' and r['point']=='lg_A1' else 0.,
                   weight_error=.001,pav_E_per_site=None,pav_E_per_site_error=None)
              for r in enumerate_sectors(g)]
        target=target_plan(g,'random_0001')
        selected=select_shortlist(rows,2,target['target_q'])
        assert selected[0]['selection_reason']=='targeted_random_momentum'
        assert selected[0]['momentum']==target['target_momentum']
        assert selected[1]['momentum']=='0,0'
if __name__=='__main__':test_momentum_seeds()
