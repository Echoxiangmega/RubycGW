from pf_orbit_probe import *
from fullpf_periodic_projection import supercell_maps
g,nf=r.geometry(dict(geometry='fullpf72',L1=1,L2=1,filling='11/36',nf=None,t=1.,t1=-.5,t2=.5))
cfg=dict(geometry='fullpf72',L1=1,L2=1,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',
                 ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',
                 pf_engine='fused',kernel_backend='numba',pf_threads=3,random_kind='mixed')
t=r.make_trial(g,nf,cfg);p=periodic_trial(t,cfg)
tp=p.initialize('ps_co_even',.09,.01,2026)
rng=np.random.default_rng(41);tp[-2*p.nb:]=rng.normal(0,.03,2*p.nb);tp[2*p.norb:2*p.norb+p.nj]=rng.normal(0,.04,p.nj)
theta=lift(t,p,tp)
ir=[x for x in little_irreps(g,momentum_vector(g,'gamma')) if x.startswith('lg_E')][0]
sec=projectors(g,'gamma',ir,True)
opts=SimpleNamespace(seed=341,chains=32,micro=55,global_probability=.05,balanced_probability=0.,raw_burn=0,correction_span=1)
occ,logs,_=sampler(t,sec,opts,2).draw(theta,128,6,1)
pool=ProjectedPool(sec,occ,logs)
rows=[]
for label,maps in [('translations',translations(g)),('point_group',sec.forward)]:
    row=dict(label=label,irrep=ir,**invariance(t,theta,None,sec,maps,pool,4.))
    print(row,flush=True);rows.append(row)
Path('/tmp/pf_orbit_negative.json').write_text(json.dumps(rows,indent=2))
