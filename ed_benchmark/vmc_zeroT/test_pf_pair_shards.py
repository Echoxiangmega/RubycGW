from types import SimpleNamespace
from remeasure_pf_pair_orders import budget,seed_for,file_digest
from pathlib import Path
import tempfile
def test():
 a=SimpleNamespace(samples=128,chains=8,shards=2)
 assert budget(a)==(64,4)
 for bad in [SimpleNamespace(samples=128,chains=8,shards=4),SimpleNamespace(samples=127,chains=8,shards=2)]:
    try:budget(bad)
    except ValueError:pass
    else:raise AssertionError('Invalid chain or sample shard accepted')
 c=dict(parameter_sha256='f'*64)
 assert len({seed_for(c,i,j,123) for i in range(5) for j in range(4)})==20
 with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'payload';p.write_bytes(b'pair blocks');a=file_digest(p);p.write_bytes(b'changed blocks');assert file_digest(p)!=a
 print('PASS complete equal independent-chain budgets, distinct shard streams, payload digest')

def audit(root):
    import numpy as np
    from remeasure_vmc_competitors import prepare,read
    from fullpf_order import analyze
    summary=read(root/'merged'/'summary.json');paths=sorted(root.glob('shard_*/pair_blocks.npz'))
    assert len(paths)==summary['shards']
    shards=[np.load(p,allow_pickle=False) for p in paths]
    merged=np.load(root/'merged'/'pair_blocks.npz',allow_pickle=False)
    try:
        for k in ('pair','rho','spatial'):np.testing.assert_array_equal(np.concatenate([z[k] for z in shards],axis=0),merged[k])
        n,chains=summary['shard_samples'],summary['shard_chains']
        r=merged['origins'].shape[1]
        origins=np.concatenate([z['origins'].reshape(n//chains,chains,r) for z in shards],axis=1).reshape(summary['samples'],r)
        np.testing.assert_array_equal(origins,merged['origins'])
        if summary.get('pair_estimator')=='conditional_psd':
            for k in ('pair_sources','rho_sources'):
                r=merged[k].shape[1]
                q=np.concatenate([z[k].reshape(n//chains,chains,r) for z in shards],axis=1).reshape(summary['samples'],r)
                np.testing.assert_array_equal(q,merged[k])
        t,_,_,_=prepare(summary['candidate'],1)
        obs,_,_=analyze(t.g,merged['pair'],merged['rho'],merged['basis'].item(),merged['spatial'])
        for k in ('sc_m2_cv','sc_m2_cv_error','sc_far_cv','sc_far_cv_error','nk_sum'):
            np.testing.assert_allclose(obs[k],summary[k],atol=1e-14,rtol=1e-14)
        assert summary['pair_blocks_sha256']==file_digest(root/'merged'/'pair_blocks.npz')
        print('PASS exact concatenated chain blocks, frame-major origins, discovery/holdout recomputation')
    finally:
        for z in shards:z.close()
        merged.close()
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--audit-root',type=Path);a=p.parse_args();test()
    if a.audit_root:audit(a.audit_root)
