from pf_orbit_probe import *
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
    ids=np.unique(np.linspace(0,len(spatial.coeff)-1,12).astype(int))
    phases=spatial.coeff[ids]/spatial.coeff[0];phases/=np.abs(phases)
    for phase in ['quotient','release']:
        sec=quotient(p,spatial) if phase=='quotient' else spatial
        th=theta if phase=='quotient' else release_perturbation(t,p,theta,.005,123)[0]
        opts=SimpleNamespace(seed=341,chains=32,micro=55,global_probability=.05,balanced_probability=0.,raw_burn=0,correction_span=1)
        x,_,_=sampler(t,sec,opts,2).draw(th,32,3,1);x=x[:2]
        raw=np.stack([op[xi] for xi in x for op in spatial.forward[ids]])
        signs=np.array([(-1)**np.count_nonzero(np.triu(uns[:,None]>uns[None,:],1)) for uns in raw])
        partner=np.sort(raw,axis=1);roots=np.repeat(x,len(ids),axis=0)
        prep=t.prepare(th)
        a=coherent_logs(image_logs(prep,sec,roots),sec)
        b=coherent_logs(image_logs(prep,sec,partner),sec)
        err=max(abs(np.exp(b-a)-signs*np.tile(phases,len(x))))
        row=dict(ns=ns,phase=phase,images=len(sec.coeff),tr=tr,max_amplitude_ratio_error=float(err),odd_permutations=int((signs<0).sum()))
        assert err<1.e-9
        print(row,flush=True);rows.append(row)
Path('/tmp/pf_orbit_sign.json').write_text(json.dumps(rows,indent=2))
