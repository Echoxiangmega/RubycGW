import numpy as np
from types import SimpleNamespace
from vmc_control_subset import frame_subset,paired_decision,evaluate_gate
from vmc_control_progressive import fullold_decision,progressive_gate,expanded_frames

def test():
    # Repeated configurations and a conventional whole-frame memory order.
    rng=np.random.default_rng(33);chains=8;n=512
    index=rng.integers(0,100,size=n);cnt=np.bincount(index,minlength=100)
    assert np.all(cnt>0)
    pool=SimpleNamespace(index=index,occ=np.zeros((100,2),int),weights=cnt/n)
    old=rng.normal(size=100);new=old-.2
    calls=[]
    def ev(ix):calls.extend(ix.tolist());return new[ix]
    d,s,v=evaluate_gate(pool,pool.weights,old,chains,128,-.0001,ev)
    assert d['accept'];assert abs(d['delta']+.2)<1e-14;assert len(calls)==len(set(calls))<100
    # Reject uncertain subset; exact full result returned, all roots once.
    calls.clear();new=old+1
    d,s,v=evaluate_gate(pool,pool.weights,old,chains,128,-.0001,ev)
    assert not d['accept'];assert len(calls)==len(set(calls))==100
    np.testing.assert_allclose(v,new)
    # Node candidate, nonuniform ratios and finite jackknife.
    w=pool.weights*rng.uniform(.8,1.2,len(old));w[0]=0;w/=w.sum()
    calls.clear()
    d,s,v=evaluate_gate(pool,w,old,chains,128,-1.,ev)
    assert not d['accept'];assert 0 not in calls;assert len(calls)==99
    np.testing.assert_allclose(v[w>0],new[w>0])
    print('PASS whole-frame multiplicities, paired jackknife, early acceptance, exact fallback reuse at nodes')
def test_progressive():
    rng=np.random.default_rng(14);chains=8;n=1024
    index=np.tile(np.arange(128),8);rng.shuffle(index)
    cnt=np.bincount(index,minlength=128)
    pool=SimpleNamespace(index=index,occ=np.zeros((128,2),int),weights=cnt/n)
    old=rng.normal(size=128);new=old-.1
    w=pool.weights*rng.uniform(.71,1.27,len(old));w[0]=0;w/=w.sum()
    full=index.reshape(-1,chains)
    d=fullold_decision(pool,w,old,full,new,chains,-.0001)
    np.testing.assert_allclose(d['delta'],w@new-pool.weights@old,atol=1e-14)
    # All candidate energies are evaluated only once even on exact fallback.
    calls=[]
    def ev(ix):calls.extend(ix.tolist());return new[ix]
    r,_,v=progressive_gate(pool,w,old,chains,128,-1.,ev)
    assert not r['accept'] and len(calls)==len(set(calls))==127
    np.testing.assert_allclose(v[w>0],new[w>0])
    assert len(r['looks'])==2
    for m in (8,17,21):
        frames=expanded_frames(128,m,2*m)
        assert len(frames)==2*m and set(np.linspace(0,127,m,dtype=int))<=set(frames)
    # Constant local shift, nonuniform weights: full old term is known.
    new=old-5.
    calls.clear()
    r,_,v=progressive_gate(pool,w,old,chains,128,-.001,ev)
    assert r['accept'] and len(r['looks'])==1
    np.testing.assert_allclose(r['delta'],w@new-pool.weights@old,atol=1e-13)
    print('PASS progressive nested whole frames, correlated full-old identity, zero-weight node and exact fallback')

def test_options():
    import argparse
    import run_fullpf_symmetry_stages as staged
    parser=argparse.ArgumentParser()
    staged.add_options(parser)
    base=dict(chains=8,samples=128,eval_samples=128,order_samples=128,micro=8)
    old=staged.resolved(vars(parser.parse_args([])),base)
    assert 'control_subset_samples' not in old
    opt=staged.resolved(vars(parser.parse_args(['--control-subset-samples','32'])),base)
    assert opt['control_subset_samples']==32 and opt['control_subset_sigma']==4
    stage=dict(steps=2,momentum='gamma',point='none',tr=False)
    args=staged.train_args(opt,stage,'source','dest',1)
    assert '--control-subset-samples' in args
    try:staged.resolved(vars(parser.parse_args(['--control-subset-samples','33'])),base)
    except ValueError:pass
    else:raise AssertionError('Incomplete subset frame accepted')
    print('PASS opt-in staged settings, legacy signature unchanged, frame validation')

if __name__=='__main__':test();test_progressive();test_options()
