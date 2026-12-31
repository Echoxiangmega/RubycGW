import numpy as np
from merge_vmc_remeasurement_shards import merge_arrays
from fullpf_stats import energy_diagnostics

def test():
    rng=np.random.default_rng(12);frames=64;per=8;sh=[]
    full=np.hstack([rng.normal(size=(frames,per))+i for i in range(4)]);counts=np.arange(full.size).reshape(full.shape)%3
    for i in range(4):
        cfg=dict(candidate={'index':0},method='independent_exact_energy',chains=per,samples=frames*per,seed=i,
                 micro=124,with_v_slope=True,identity=str(i),threads=3)
        sh.append((cfg,full[:,i*per:(i+1)*per].ravel(),counts[:,i*per:(i+1)*per].ravel(),2.,{'fake':i}))
    v,d,seeds,ch=merge_arrays(sh)
    np.testing.assert_array_equal(v,full.ravel());np.testing.assert_array_equal(d,counts.ravel());assert ch==32
    assert energy_diagnostics(v,ch)==energy_diagnostics(full.ravel(),ch)
    # Flattened concatenation corrupts chain identities and must not be used.
    assert not np.array_equal(v,np.concatenate([s[1] for s in sh]))
    for altered in [dict(sh[1][0],seed=0),dict(sh[1][0],micro=55)]:
        old=sh[1];sh[1]=(altered,*old[1:])
        try:merge_arrays(sh)
        except ValueError:pass
        else:raise AssertionError('Merged inconsistent/duplicated shard')
        sh[1]=old
    print('PASS exact frame-major pooled values/counts and ESS/Rhat; duplicate seeds and mixed settings rejected')
if __name__=='__main__':test()
