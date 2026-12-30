"""Complete q/irrep roster and PF determinant start / forced shortlist."""
import numpy as np
import run_unrestricted_vmc as runner
from fullpf_periodic_projection import periodic_trial,lift
from fullpf_sector_search import enumerate_sectors,conjugate_sector_pairs,select_shortlist
from slater_sector_seeds import pf_plan,roster
from momentum_stratified_seeds import initialize
from periodic72_ansatz import branch_rng_seed
from fullpf_projected_sampler import image_logs
from fullpf_symmetry import projectors

def test_pf_sector_irrep_targets():
    for l1,l2,expected in [(1,1,18),(2,1,21),(2,2,45)]:
        cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,
                 filling='11/36',ansatz='pfaffian',backflow='bond',jastrow_shells=4,
                 trial_kind='fullpf_only',kernel_backend='numpy',periodic_random_kind='sector_irrep')
        g,nf=runner.geometry(cfg);full=runner.make_trial(g,nf,cfg);p=periodic_trial(full,cfg)
        rows=enumerate_sectors(g);partners=conjugate_sector_pairs(rows)
        rr=roster(g);assert len(rr)==expected
        assert len({min(r['id'],partners[r['id']]) for r in rows})==expected
        plans=[pf_plan(g,f'random_{i:04d}') for i in range(expected)]
        assert {min(r['target_sector_id'],partners[r['target_sector_id']]) for r in plans}=={min(r['id'],partners[r['id']]) for r in rows}
        fake=[dict(r,weight=1. if r['momentum']=='0,0' and r['point']=='lg_A1' else 0.,
                 weight_error=.001,pav_E_per_site=None,pav_E_per_site_error=None) for r in rows]
        for target in plans:
            selected=select_shortlist(fake,2,target['target_q'],target['target_sector_id'])
            sid=target['target_sector_id'];assert selected[0]['id'] in (sid,partners[sid])
            assert selected[0]['selection_reason']=='targeted_random_q_irrep'
            assert len({min(r['id'],partners[r['id']]) for r in selected})==len(selected)
            S=np.array([[2,2],[-2,4]]) ; v=S.T@np.asarray(target['target_q'])
            assert bool(np.allclose(v,np.rint(v)))==target['compatible_periodic72']
        # Test a compatible, incompatible (if present), and late extra irrep.
        ids=list(dict.fromkeys([0,expected-1]+[i for i,r in enumerate(plans) if not r['compatible_periodic72']][:1]))
        for i in ids:
            target=plans[i];periodic=p if target['compatible_periodic72'] else None
            try:theta,info=initialize(full,target,.09,.5,branch_rng_seed(2026,f'random_{i:04d}'),periodic)
            except ValueError as e:
                if periodic is None or 'unreachable in invariant pair chart' not in str(e):raise
                periodic=None;theta,info=initialize(full,target,.09,.5,branch_rng_seed(2026,f'random_{i:04d}'))
            assert info['initial_q_verified'] and info['no_pairing_source'] and info['target_sector_id']==target['target_sector_id']
            theta=lift(full,p,theta) if periodic is not None else theta
            F=full.unpack(theta)[0]
            from scipy.linalg import qr
            _,_,piv=qr(F,pivoting=True,mode='economic');occ=np.sort(piv[:nf])[None,:].astype(np.int64)
            ident=projectors(g,'off','none');sec=projectors(g,target['target_momentum'],'none')
            prep=full.prepare(theta);base=image_logs(prep,ident,occ)[0,0];out=image_logs(prep,sec,occ)[0]
            np.testing.assert_allclose(np.exp(out-base)@sec.coeff,1.,atol=1e-8)
        print(g.Ns,'TR-distinct (Q,irrep) targets',expected,'PASS',flush=True)
if __name__=='__main__':test_pf_sector_irrep_targets()
