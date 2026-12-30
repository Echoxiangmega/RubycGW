"""Exact determinant projector weights, coverage and legacy compatibility."""
import argparse,json,time
from pathlib import Path
from itertools import combinations
import numpy as np
import run_unrestricted_vmc as r
from periodic72_ansatz import branch_rng_seed
from momentum_stratified_seeds import initialize,determinant_point_weights
from slater_sector_seeds import plan,pf_plan,roster
from fullpf_periodic_projection import periodic_trial,lift
from fullpf_symmetry import projectors

def model(l1,l2,kind,nf=None,t1=-.5,t2=.5):
    cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=t1,t2=t2,nf=nf,
         filling='11/36',ansatz=kind,backflow='bond',jastrow_shells=4,
         trial_kind='slater_fullspace' if kind=='slater' else 'fullpf_only',
         kernel_backend='numpy')
    g,nf=r.geometry(cfg);t=r.make_trial(g,nf,cfg)
    return t,None if kind=='slater' else periodic_trial(t,cfg)

def test_weight_fock():
    t,_=model(1,1,'slater',2)
    for i in (0,1,7,13):
        plan0=plan(t.g,f'random_{i:04d}')
        u,info=initialize(t,plan0,.09,.5,221,irrep_trials=8)
        Q=t.unpack(u)[0]
        occ=np.asarray(list(combinations(range(t.g.Ns),t.nf)),int)
        psi=np.linalg.det(Q[occ]);np.testing.assert_allclose(np.vdot(psi,psi),1.,atol=1e-12)
        for label,expected in info['initial_point_weights'].items():
            p=projectors(t.g,plan0['target_momentum'],label)
            projected=np.zeros(len(occ),complex)
            for m,c in zip(p.inverse,p.coeff):projected+=c*np.linalg.det(Q[m[occ]])
            w=np.vdot(psi,projected)
            np.testing.assert_allclose(w,expected,atol=1e-11)
            np.testing.assert_allclose(np.vdot(projected,projected),expected,atol=1e-11)
    print('PASS signed Fock exact determinant point central weights',flush=True)

def coverage(sites,kind,trials,t1=-.5,t2=.5):
    l1,l2={72:(1,1),144:(2,1),288:(2,2)}[sites]
    t,p=model(l1,l2,kind,t1=t1,t2=t2);rr=roster(t.g);records=[]
    for i in range(len(rr)):
        seed=f'random_{i:04d}';q=plan(t.g,seed) if kind=='slater' else pf_plan(t.g,seed)
        chart=p if q['compatible_periodic72'] else None
        if kind=='slater':chart=None
        rng=branch_rng_seed(2026,seed);st=time.perf_counter()
        def init(n):
            try:return initialize(t,q,.09,.5,rng,chart,irrep_trials=n)
            except ValueError as e:
                if chart is None or 'unreachable in invariant pair chart' not in str(e):raise
                return initialize(t,q,.09,.5,rng,irrep_trials=n)
        legacy,_=init(0);first,old=init(1);np.testing.assert_array_equal(legacy,first)
        improved,new=init(trials)
        assert new['initial_q_verified']
        assert new['initial_target_point_weight']+1e-10>=old['initial_target_point_weight']
        rec=dict(sites=sites,ansatz=kind,t1=t1,t2=t2,seed=seed,momentum=q['target_momentum'],point=q['target_point'],
          background=q['background'],weight_first=old['initial_target_point_weight'],
          weight_trial=new['initial_target_point_weight'],candidates=new['initial_point_candidates'],
          initial_energy_first=old['initial_energy_sum'],initial_energy_trial=new['initial_energy_sum'],
          periodic=new['restricted_periodic72'],seconds=time.perf_counter()-st)
        print(json.dumps(rec),flush=True);records.append(rec)
    print('PASS roster weights',sites,kind,len(rr),'resolved first/trials',sum(x['weight_first']>=.1 for x in records),
          sum(x['weight_trial']>=.1 for x in records),flush=True)
    return records

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sites',nargs='+',type=int,default=[72,144,288]);p.add_argument('--ansatz',nargs='+',default=['slater','pfaffian'])
    p.add_argument('--trials',type=int,default=16);p.add_argument('--output',type=Path)
    p.add_argument('--t1',type=float,default=-.5);p.add_argument('--t2',type=float,default=.5)
    a=p.parse_args();test_weight_fock();res=[]
    for n in a.sites:
        for k in a.ansatz:
            res+=coverage(n,k,a.trials,a.t1,a.t2)
            if a.output:a.output.write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
