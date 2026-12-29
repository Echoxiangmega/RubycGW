"""Replay both coherent measurement kernels on identical saved snapshots.

Supply the checkout's vmc_zeroT directory on PYTHONPATH and a trajectory
from ../fullpf_speed/replay.py. Use a single BLAS thread. Timings exclude
compilation, preparation and checking the signed logs.
"""
import argparse
import json
from pathlib import Path
from time import thread_time

import numpy as np

from fullpf_kernels import parameters
from fullpf_order import layout
from fullpf_projected_correlations import OrderAccumulator, _corr_kernel, plans
from fullpf_projected_order import projected_accumulate
from fullpf_projected_sampler import image_logs
from run_fullpf_vap import read_start, projectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('trajectory', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare', type=Path)
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--seed', type=int, default=456319)
    args = parser.parse_args()
    out = args.output
    if out.suffix!='.npz' or out.exists() or out.with_suffix('.json').exists():
        parser.error('Choose an unused NPZ output name')
    t,theta,_,digest = read_start(args.run,1)
    sec = projectors(t.g,'gamma')
    prep = t.prepare(theta)
    s = parameters(prep)
    n = args.samples
    with np.load(args.trajectory,allow_pickle=False) as data:
        x,logs = data['x'][:n],data['logs'][:n]
    if n<1 or n!=len(x) or len(logs)!=n:
        parser.error('Check the trajectory length and sample count')
    np.testing.assert_allclose(image_logs(prep,sec,x),logs,atol=1.e-11,rtol=1.e-11)
    rng = np.random.default_rng(args.seed)
    origins = rng.integers(t.g.num_cells,size=(n,1))
    offsets = rng.random(n)
    bonds,dr,_ = layout(t.g,'ab')
    acc = OrderAccumulator(t,np.full(n,1./n))
    sites,op,anchors,_ = plans(t,acc,True)
    edges = np.asarray([(e.i,e.j) for e in t.g.edges],np.int64)

    def measure(m):
        spatial = np.zeros((t.g.Ns,t.g.Ns),complex)
        start = thread_time()
        pair,rho = projected_accumulate(
            s,x[:m],origins[:m],bonds,dr,spatial,None,logs[:m],sec.inverse,
            sec.coeff,sec.real,prep.jconstant,0,offsets[:m])
        split = thread_time()
        means,hops,gram,seconds = _corr_kernel(
            s,x[:m],logs[:m],sec.inverse,sec.coeff,sec.real,prep.jconstant,
            sites,op,anchors,edges,np.full(m,1./m),0,offsets[:m])
        end = thread_time()
        arrays = dict(pair=pair,rho=rho,spatial=spatial,means=means,
                      hops=hops,gram=gram,seconds=seconds)
        return arrays,dict(pair_cpu_s=split-start,correlations_cpu_s=end-split,
                           total_cpu_s=end-start)

    measure(1)
    arrays,stats = measure(n)
    stats.update(Ns=t.g.Ns,Nf=t.nf,theta_sha256=digest,samples=n,
                 images=len(sec.coeff),seed=args.seed)
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise FloatingPointError('Nonfinite measurement')
    if args.compare:
        with np.load(args.compare,allow_pickle=False) as ref:
            for name,a in arrays.items():
                np.testing.assert_allclose(a,ref[name],rtol=1.e-10,atol=1.e-10)
                stats['max_abs_'+name] = float(np.max(abs(a-ref[name])))
    np.savez(out,**arrays)
    out.with_suffix('.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    print(stats,flush=True)


if __name__=='__main__':
    main()
