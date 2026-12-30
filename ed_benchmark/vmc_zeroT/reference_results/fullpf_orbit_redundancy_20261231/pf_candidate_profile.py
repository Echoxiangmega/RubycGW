from pf_orbit_probe import *
from fullpf_projected import image_energy_logs
from time import perf_counter
rows=[]
for ns in [72,144,288]:
    l1,l2={72:(1,1),144:(2,1),288:(2,2)}[ns]
    cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',
             ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',
             pf_engine='fused',kernel_backend='numba',pf_threads=3,random_kind='mixed')
    g,nf=r.geometry(cfg);t=r.make_trial(g,nf,cfg);p=periodic_trial(t,cfg)
    tp=p.initialize('lc_opposite',.09,.01,2026);rng=np.random.default_rng(41)
    tp[-2*p.nb:]=rng.normal(0,.03,2*p.nb);tp[2*p.norb:2*p.norb+p.nj]=rng.normal(0,.04,p.nj)
    theta=lift(t,p,tp)
    q={72:'K',144:'0,1/2',288:'K'}[ns];point='lg_A1' if ns==144 else 'lg_A2';tr=ns==144
    spatial=projectors(g,q,point,tr)
    for phase in ['quotient','release']:
        sec=quotient(p,spatial) if phase=='quotient' else spatial
        th=theta if phase=='quotient' else release_perturbation(t,p,theta,.005,123)[0]
        opts=SimpleNamespace(seed=341,chains=32,micro=55,global_probability=.05,balanced_probability=0.,raw_burn=0,correction_span=1)
        want=128 if ns<288 else 64
        x,logs,_=sampler(t,sec,opts,2).draw(th,want,4,1)
        pool=ProjectedPool(sec,x,logs)
        prep=t.prepare(th)
        th=th.copy();th[-2*t.nb:]+=np.random.default_rng(218).normal(0,1.e-4,2*t.nb)
        prep=t.prepare(th);xx=pool.occ
        def separate():
            st=perf_counter();log=image_logs(prep,sec,xx);a=perf_counter();ll,w,ess=pool.reweight(prep,log);b=perf_counter()
            mask=w>0;ev=evaluate(t,th,sec,xx[mask],ll[mask],4.,batch=64)[0];end=perf_counter()
            return dict(logs_seconds=a-st,weights_seconds=b-a,energy_seconds=end-b,total_seconds=end-st),ev,w,ess
        def joint():
            st=perf_counter();log,roots=image_energy_logs(prep,sec,xx,4.,64);a=perf_counter();ll,w,ess=pool.reweight(prep,log);b=perf_counter()
            mask=w>0;ev=evaluate(t,th,sec,xx[mask],ll[mask],4.,batch=64,image_energy=roots[mask])[0];end=perf_counter()
            return dict(logs_energy_seconds=a-st,weights_seconds=b-a,reduction_seconds=end-b,total_seconds=end-st),ev,w,ess
        # warm both paths on the actual pool, then measure paired repeats
        separate();joint()
        ts=[];tj=[]
        for repeat in range(3):
            sa,ea,wa,ssa=separate();jb,eb,wb,ssb=joint();ts.append(sa);tj.append(jb)
        row=dict(ns=ns,phase=phase,images=len(sec.coeff),unique=len(xx),
                 separate=ts,joint=tj,energy_rel=rel(ea,eb),weight_rel=rel(wa,wb),ess_abs=abs(ssa-ssb))
        assert max(row['energy_rel'],row['weight_rel'],row['ess_abs'])<1.e-9
        rows.append(row);print(json.dumps(row),flush=True)
        Path('/tmp/pf_candidate_profile.json').write_text(json.dumps(rows,indent=2))
