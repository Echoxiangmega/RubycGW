"""Verify H(V')-H(V) diagonal triangle-count estimator on saved states."""
import argparse,json
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare,interaction_counts

def test_interaction_counts():
    x=np.array([[0,1,2,3,4,7],[0,3,6,9,12,15],[5,4,3,2,1,0]])
    np.testing.assert_array_equal(interaction_counts(x),[4,0,6])

def verify(path,threads=1,chains=8):
    from slater_projected import SlaterSampler,evaluate as sl_eval
    from fullpf_projected_sampler import ProjectedSampler
    from fullpf_projected import ProjectedPool,evaluate as pf_eval
    report=json.loads((path/'summary.json').read_text())
    c=source(dict(run_dir=str(path),V=report['V'],E_per_site=report['E_per_site']))
    t,theta,sec,p=prepare(c,threads)
    if c['ansatz']=='slater':
        chain=SlaterSampler(t,sec,2026,chains,55);evaluate=sl_eval
    else:
        chain=ProjectedSampler(t,sec,2026,chains,55,False,.01,0.,0,1);evaluate=pf_eval
    x,logs,_=chain.draw(theta,chains*4,4,1);pool=ProjectedPool(sec,x,logs)
    v=c['model']['V'];e=evaluate(t,theta,sec,pool.occ,pool.logs,v)[0][pool.index]
    for vp in (0.,v-.25,v+.3):
        second=evaluate(t,theta,sec,pool.occ,pool.logs,vp)[0][pool.index]
        pred=e+(vp-v)*interaction_counts(x)
        np.testing.assert_allclose(second,pred,rtol=1e-11,atol=1e-10)
        print(c['ansatz'],t.g.Ns,p['q'],p['point'],v,vp,'max error',np.max(abs(second-pred)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',nargs='+',type=Path)
    a=p.parse_args();test_interaction_counts()
    for path in a.source:verify(path)
