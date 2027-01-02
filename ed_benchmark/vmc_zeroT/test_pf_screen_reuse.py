"""A guarded fallback must reuse the raw draw, not change screening."""
from types import SimpleNamespace
import numpy as np
from run_unrestricted_vmc import geometry,make_trial
from run_fullpf_symmetry_stages import resolved
from fullpf_sector_search import enumerate_sectors,overlap_screen
from fullpf_symmetry import projectors
from vmc_screen_commuted import screen_commuted
from run_fullpf_vap import sampler

def test_reused_guarded_screen_is_identical():
    cfg=dict(geometry='ring3',L1=1,L2=1,t=1.,t1=-.5,t2=.5,nf=2,filling='1/9',
        V=2.5,ansatz='pfaffian',backflow='none',jastrow_shells=2,trial_kind='fullpf_only',
        pf_engine='fused',kernel_backend='numba',pf_threads=1,random_kind='mixed',seed='normal')
    g,nf=geometry(cfg);t=make_trial(g,nf,cfg)
    theta=np.random.default_rng(9).normal(size=t.nparam)*.1
    a=resolved(dict(chains=4,samples=16,eval_samples=16,order_samples=16,
        threads=1,micro=2,raw_burn=4,eval_burn=4,eval_thin=1,batch=4))
    rows=enumerate_sectors(g)
    samples=32;seed=23
    v=SimpleNamespace(**dict(a,seed=seed,eval_samples=samples,eval_probes=0))
    def chain():return sampler(t,projectors(g,'off','none'),v,0)
    orig=overlap_screen(t,theta,cfg,rows,a,samples,seed)
    c=chain();drawn=c.draw(theta,samples,v.eval_burn,v.eval_thin)
    x,l,st=drawn;snapshot=(x.copy(),l.copy(),dict(st))
    commuted=screen_commuted(t,theta,rows,cfg['V'],samples,c,v.eval_burn,v.eval_thin,drawn=drawn)
    assert commuted==screen_commuted(t,theta,rows,cfg['V'],samples,chain(),v.eval_burn,v.eval_thin)
    assert np.array_equal(x,snapshot[0]) and np.array_equal(l,snapshot[1]) and st==snapshot[2]
    assert overlap_screen(t,theta,cfg,rows,a,samples,seed,drawn=drawn)==orig


def test_guard_dispatch_does_not_repeat_draw(tmp_path,monkeypatch):
    # Exercise the orchestration separately from the numerical kernels.
    import run_fullpf_sector_search as entry
    import vmc_screen_commuted as commuted
    from types import SimpleNamespace
    from unittest.mock import Mock
    cfg=dict(V=4.,seed='normal',restricted_periodic72=False)
    opts=resolved(dict(chains=4,samples=16,eval_samples=16,order_samples=16,
        threads=1,micro=2,raw_burn=0,eval_burn=2,eval_thin=1,batch=4,
        sector_screen_method='commuted-guarded'))
    raw=tmp_path/'raw';raw.mkdir()
    t=SimpleNamespace(g=object());theta=np.zeros(1)
    drawn=(np.zeros((16,2),int),np.zeros((16,1),complex),{})
    chain=Mock();chain.draw.return_value=drawn
    monkeypatch.setattr(entry.vap,'read_start',lambda *_:(t,theta,cfg,'sha'))
    monkeypatch.setattr(entry.vap,'sampler',lambda *_:chain)
    monkeypatch.setattr(entry,'projectors',lambda *_:object())
    # A noisy commuted result falls back to direct calculation.
    result=dict(sectors=[])
    fn=Mock(return_value=result)
    monkeypatch.setattr(commuted,'screen_commuted',fn)
    monkeypatch.setattr(commuted,'guard_reason',lambda *_:'noisy')
    direct=Mock(return_value=dict(sectors=[]))
    monkeypatch.setattr(entry,'overlap_screen',direct)
    entry.screen_raw(raw,tmp_path/'case1',opts,[],16,verified=(cfg,{},'sha'))
    assert fn.call_args.kwargs['drawn'] is drawn
    assert direct.call_args.kwargs['drawn'] is drawn
    chain.draw.assert_called_once()
    # Numerical exception after a valid draw still reuses it.
    fn.side_effect=ValueError('bad commuted ratios')
    entry.screen_raw(raw,tmp_path/'case2',opts,[],16,verified=(cfg,{},'sha'))
    assert direct.call_args.kwargs['drawn'] is drawn
    assert chain.draw.call_count==2
    # Failed sampling has produced no valid pool; default direct
    # fallback retains the old redraw behaviour.
    chain.draw.side_effect=ValueError('no start')
    entry.screen_raw(raw,tmp_path/'case3',opts,[],16,verified=(cfg,{},'sha'))
    assert direct.call_args.kwargs['drawn'] is None
