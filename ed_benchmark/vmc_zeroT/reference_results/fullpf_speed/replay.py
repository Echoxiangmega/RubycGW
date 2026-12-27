"""Paired replay on fixed Gamma parameters, usable on both checkouts.

Use the chosen checkout's vmc_zeroT directory on PYTHONPATH and a single
BLAS thread. Run once per version in separate Python processes. Output
the full trajectory for local comparison, never as a model checkpoint.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import thread_time

import numpy as np
from run_fullpf_vap import read_start
from fullpf_projected_sampler import ProjectedSampler
from fullpf_projected import evaluate, ProjectedPool
from fullpf_stats import energy_diagnostics
from fullpf_symmetry import projectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--compare',type=Path,help='Reference trajectory in NPZ format')
    parser.add_argument('--frames',type=int,help='Frames per chain, defaults to 64 or 256')
    parser.add_argument('--seed',type=int,default=945282)
    parser.add_argument('--burn',type=int,default=128)
    parser.add_argument('--thin',type=int,default=4)
    args = parser.parse_args()
    if (args.frames is not None and args.frames<4) or args.seed<0 or args.burn<0 or args.thin<1:
        parser.error('Use >=4 frames, nonnegative seed and burn, and positive thin')
    out = args.output
    if out.suffix!='.npz' or out.exists() or out.with_suffix('.json').exists():
        parser.error('Choose a fresh .npz output name')
    t,theta,cfg,digest = read_start(args.run,1)
    t.global_filter = True
    t.local_filter = False
    t.balanced_probability = .4
    t.global_probability = .01
    ns = t.g.Ns
    sec = projectors(t.g,'gamma')
    def sample(seed,frames,burn,thin):
        chain = ProjectedSampler(t,sec,seed,16,global_probability=.01,balanced_probability=.4)
        x,logs,stats = chain.draw(theta,frames*16,burn,thin)
        return ProjectedPool(sec,x,logs),x,logs,stats
    p = sample(24,1,1,1)[0]
    evaluate(t,theta,sec,p.occ,p.logs,cfg['V'])
    frames = args.frames or (64 if ns>=216 else 256)
    start = thread_time()
    p,x,logs,stats = sample(args.seed,frames,args.burn,args.thin)
    split = thread_time()
    el = evaluate(t,theta,sec,p.occ,p.logs,cfg['V'])[0][p.index]/ns
    end = thread_time()
    arrays = dict(x=x,logs=logs,local=el)
    row = dict(Ns=ns,seed=args.seed,theta_sha256=digest,images=len(sec.coeff),chains=16,
               samples=len(x),burn=args.burn,thin=args.thin,unique=len(p.occ),sampling_cpu_s=split-start,
               energy_cpu_s=end-split,cpu_s=end-start,E_per_site=el.mean().real,
               **energy_diagnostics(el,16),**stats)
    if args.compare:
        with np.load(args.compare,allow_pickle=False) as ref:
            np.testing.assert_array_equal(x,ref['x'])
            for k in ('logs','local'):
                np.testing.assert_allclose(arrays[k],ref[k],rtol=1.e-11,atol=1.e-11)
                row['max_abs_'+k] = float(np.max(abs(arrays[k]-ref[k])))
    for k,a in arrays.items():
        row[k+'_sha256'] = hashlib.sha256(a.tobytes()).hexdigest()
    np.savez(out,**arrays)
    out.with_suffix('.json').write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
    print(ns, row['E_per_site'],row.get('max_abs_logs'),row.get('max_abs_local'),flush=True)


if __name__=='__main__':
    main()
