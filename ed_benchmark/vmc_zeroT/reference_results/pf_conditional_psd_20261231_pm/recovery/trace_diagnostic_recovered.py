"""Independent old random-origin occupation trace and duplicate expectation."""
import argparse,json
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare
from fullpf_order import layout,spectrum,_fourier

def main():
 p=argparse.ArgumentParser();p.add_argument('--timing',type=Path,required=True);p.add_argument('--blocks',type=Path,required=True)
 p.add_argument('--repo-benchmark',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 rows=[]
 for info in json.loads(a.timing.read_text()):
    p=a.repo_benchmark/info['source_fixture'];d=json.load(open(p/'summary.json'));c=source(dict(run_dir=str(p),V=d['V'],E_per_site=d['E_per_site']))
    t,_,_,_=prepare(c,1);g=t.g;nc=g.num_cells;q,_,_,_=spectrum(g);phases=np.exp(2j*np.pi*q@np.asarray(g.reps).T)
    z=np.load(a.blocks/(info['seed']+'.npz'));x=z['x'];bonds=layout(g,'ab')[0];flat=bonds.reshape(-1,2)
    filled=np.zeros((len(x),g.Ns),bool);np.put_along_axis(filled,x,True,axis=1)
    occ=(filled[:,flat[:,0]]&filled[:,flat[:,1]]).reshape(len(x),nc,-1).sum(2);M=occ.sum(1)
    rng=np.random.default_rng(a.seed+11);nr=info['old_origins'];ids=np.array([rng.choice(nc,nr,replace=False) for _ in x])
    old_direct=np.take_along_axis(occ,ids,axis=1).mean(1)*nc
    chains=info['chains'];split=info.get('holdout_start',chains//2)
    pred=old_direct.reshape(-1,chains).mean(0)
    actual=np.array([np.trace(_fourier(phases,v),axis1=-2,axis2=-1).real.sum() for v in z['old_pair']])
    np.testing.assert_allclose(pred,actual,rtol=1e-10,atol=1e-10)
    ps=z['conditional_2_pair_sources'];good=ps[:,0]>=0
    expected=float(np.mean(1./M[good]));observed=float(np.mean(ps[good,0]==ps[good,1]))
    rows.append(dict(seed=info['seed'],Ns=info['Ns'],Nf=info['Nf'],max_old_trace_vs_exact_sampled_origin=float(np.max(abs(pred-actual))),
        old_heldout_trace=float(actual[split:].mean()),global_direct_heldout_trace=float(M.reshape(-1,chains).mean(0)[split:].mean()),
        min_m=int(M.min()),max_m=int(M.max()),mean_m=float(M.mean()),expected_duplicate=expected,observed_duplicate=observed,
        successful_frames=int(good.sum())))
 a.output.write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
