"""Compare the joint energy and derivative kernel on identical roots.

Read a trajectory made by fullpf_speed/replay.py. Vary only eta and
recompute every image log at the selected parameters. No resampling or
energy estimate is intended. Keep BLAS and worker thread counts at one.
"""
import argparse
import json
from pathlib import Path
from time import thread_time

import numpy as np

from run_fullpf_vap import read_start, projectors, digest
from fullpf_projected import evaluate
from fullpf_projected_sampler import image_logs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('trajectory',type=Path)
    p.add_argument('--samples',type=int,default=16)
    p.add_argument('--repeats',type=int,default=4)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--compare',type=Path)
    a = p.parse_args()
    out = a.output
    if out.suffix!='.npz' or out.exists() or out.with_suffix('.json').exists():
        p.error('Choose a fresh NPZ output name')
    t,theta,cfg,_ = read_start(a.run,1)
    sec = projectors(t.g,'gamma')
    with np.load(a.trajectory,allow_pickle=False) as data:
        x = data['x'][:a.samples]
    if a.samples!=len(x) or min(a.samples,a.repeats)<1 or t.nb<1:
        p.error('Check the trajectory length, number of repeats and backflow channels')
    arrays,rows = {},[]
    for label in ('bond','zero_eta'):
        th = theta.copy()
        if label=='zero_eta':
            th[-2*t.nb:] = 0.
        logs = image_logs(t.prepare(th),sec,x)
        def run(m):
            return evaluate(t,th,sec,x[:m],logs[:m],cfg['V'],True)
        run(1)
        elapsed = []
        for _ in range(a.repeats):
            start = thread_time()
            energy,z,j = run(len(x))
            elapsed.append(thread_time()-start)
        row = dict(Ns=t.g.Ns,Nf=t.nf,theta_sha256=digest(th),mode=label,images=len(sec.coeff),
                   samples=len(x),times=elapsed,median_cpu_s=float(np.median(elapsed)))
        results = {f'{label}_energy':energy,f'{label}_z':z,f'{label}_j':j}
        if not all(np.isfinite(v).all() for v in results.values()):
            raise FloatingPointError('Nonfinite energy or derivative')
        if a.compare:
            with np.load(a.compare,allow_pickle=False) as ref:
                for k,b in results.items():
                    expected = ref[k]
                    np.testing.assert_allclose(b,expected,atol=1.e-9,rtol=1.e-10)
                    row['max_abs_'+k] = float(np.max(abs(b-expected)))
        rows.append(row)
        arrays.update(results)
        print(row,flush=True)
    np.savez(out,**arrays)
    out.with_suffix('.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
