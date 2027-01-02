"""Fixed-theta orbital table reuse preserves the full Markov stream."""
from types import SimpleNamespace
import numpy as np
from run_unrestricted_vmc import geometry,make_trial
from fullpf_periodic_projection import periodic_trial,lift
from fullpf_symmetry import projectors,little_irreps,momentum_vector
from run_fullpf_vap import sampler
from fullpf_kernels import image_table
import fullpf_projected_sampler as ps

def test_draw_table_exact_raw_and_projected(monkeypatch):
    cfg=dict(geometry='fullpf72',L1=2,L2=1,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',
        ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',
        pf_engine='fused',kernel_backend='numba',pf_threads=1,random_kind='mixed')
    g,nf=geometry(cfg);t=make_trial(g,nf,cfg);p=periodic_trial(t,cfg)
    theta=p.initialize('lc_opposite',.09,.01,2026)
    theta[-2*p.nb:]=np.random.default_rng(42).normal(0,.03,2*p.nb)
    theta=lift(t,p,theta)
    q='0,1/2';point=little_irreps(g,momentum_vector(g,q))[0]
    for sec in (projectors(g,'off','none'),projectors(g,q,point,True)):
        opts=SimpleNamespace(seed=341,chains=4,micro=20,global_probability=.05,
                        balanced_probability=0.,raw_burn=0,correction_span=1)
        for filtered in (False,True):
            t.global_filter=t.local_filter=filtered
            def draw(enabled):
                monkeypatch.setattr(ps,'image_table',lambda s,visits,available=None:image_table(s,512 if enabled else 0,available))
                chain=sampler(t,sec,opts,2)
                x,logs,stats=chain.draw(theta,32,2,1)
                return x,logs,stats,chain.occ.copy(),chain.rng.bit_generator.state
            a=draw(False);b=draw(True)
            for x,y in zip((a[0],a[1],a[3]),(b[0],b[1],b[3])):
                assert x.tobytes()==y.tobytes()
            assert a[2]==b[2] and a[4]==b[4]


def test_compact_288_table_exact(monkeypatch):
    cfg=dict(geometry='fullpf72',L1=2,L2=2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',
        ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',
        pf_engine='fused',kernel_backend='numba',pf_threads=1,random_kind='mixed')
    g,nf=geometry(cfg);t=make_trial(g,nf,cfg);p=periodic_trial(t,cfg)
    theta=p.initialize('lc_opposite',.09,.01,2026)
    theta[-2*p.nb:]=np.random.default_rng(42).normal(0,.03,2*p.nb)
    theta=lift(t,p,theta)
    opts=SimpleNamespace(seed=341,chains=4,micro=50,global_probability=.05,
                        balanced_probability=0.,raw_burn=0,correction_span=1)
    sec=projectors(g,'off','none')
    def draw(enabled):
        def make(s,visits,available=None):
            tab=image_table(s,1024 if enabled else 0,5*16*288**2)
            if enabled:assert tab.shape[1]==5
            return tab
        monkeypatch.setattr(ps,'image_table',make)
        chain=sampler(t,sec,opts,2)
        x,logs,stats=chain.draw(theta,64,2,1)
        return x,logs,stats,chain.occ.copy(),chain.rng.bit_generator.state
    a=draw(False);b=draw(True)
    for x,y in zip((a[0],a[1],a[3]),(b[0],b[1],b[3])):
        assert x.tobytes()==y.tobytes()
    assert a[2]==b[2] and a[4]==b[4]
