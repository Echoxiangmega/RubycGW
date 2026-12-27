"""Time complete SR updates on a frozen input using the checkout on PYTHONPATH.

The archived small sample counts are for kernel timing only. Run with all
BLAS thread counts set to one. The driver clock is changed in this process
only so that the four phases report thread CPU seconds, not wall seconds.
"""
import argparse
import csv
from inspect import signature
from pathlib import Path
from time import thread_time
from types import SimpleNamespace

import numpy as np
import run_fullpf_vap as driver


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=858216)
    p.add_argument('--samples',type=int,default=128)
    p.add_argument('--steps',type=int,default=3)
    p.add_argument('--probes',type=int,default=0)
    p.add_argument('--compare',type=Path)
    a = p.parse_args()
    if (a.steps<1 or a.samples<16 or a.samples%16 or a.seed<0 or
            a.probes<0 or a.probes==1):
        p.error('Use positive steps, 16-chain frames and 0 or >=2 probes')
    out = a.output
    if out.suffix!='.npz' or out.exists() or out.with_suffix('.csv').exists():
        p.error('Choose a fresh NPZ output path')
    t,theta,cfg,digest = driver.read_start(a.run,1)
    sec = driver.projectors(t.g,'gamma')
    t.global_probability,t.balanced_probability = .01,.4
    t.global_filter,t.local_filter = True,False
    args = SimpleNamespace(chains=16,seed=a.seed,micro=None,raw_burn=0,thin=2,
                           global_probability=.01,balanced_probability=.4,correction_span=1,
                           probes=a.probes,full_from=0,batch=16,max_mib=3072,sr_scratch_dir=None,
                           samples=16,shift=.05,cg_tol=1.e-6,cg_maxiter=100,dual_rows=2048,
                           lr=.015,max_norm=.25,radius=.1,max_backtracks=5,min_ess=.6,control='overlap')
    indexed = 'iteration' in signature(driver.step).parameters
    def update(x,chain,burn,i):
        extra = (i,) if indexed else ()
        return driver.step(t,x,chain,cfg['V'],args,burn,*extra)
    # Warm up all kernels in a disjoint stream. No warmup parameter or
    # chain state enters the timed updates.
    update(theta.copy(),driver.sampler(t,sec,args,55),1,1)
    args.samples = a.samples
    chain = driver.sampler(t,sec,args,0)
    states,walkers,rows = [],[],[]
    original_clock = driver.perf_counter
    try:
        driver.perf_counter = thread_time
        for i in range(1,a.steps+1):
            burn = 32 if i==1 else 4
            theta,stats = update(theta,chain,burn,i)
            states.append(theta.copy())
            walkers.append(chain.occ.copy())
            row = dict(Ns=t.g.Ns,Nf=t.nf,initial_theta_sha256=digest,seed=a.seed,
                       step=i,burn=burn,thin=args.thin,probes=a.probes,
                       theta_sha256=driver.digest(theta))
            for k in ('samples','unique','accepted','E_per_site','ess_fraction',
                      'gradient_norm','step_norm','backtracks'):
                row[k] = stats[k]
            for k in ('sampling','energy_gradient','sr','control','total'):
                row[k+'_cpu_s'] = stats[k+'_seconds']
            rows.append(row)
            print(t.g.Ns,i,row['total_cpu_s'],row['E_per_site'],row['accepted'],flush=True)
    finally:
        driver.perf_counter = original_clock
    arrays = dict(theta=np.stack(states),walkers=np.stack(walkers),
                  energies=np.array([r['E_per_site'] for r in rows]),
                  accepted=np.array([r['accepted'] for r in rows]))
    if a.compare:
        with np.load(a.compare,allow_pickle=False) as ref:
            for k in ('walkers','accepted'):
                np.testing.assert_array_equal(ref[k],arrays[k])
            for k in ('theta','energies'):
                np.testing.assert_allclose(ref[k],arrays[k],atol=1.e-10,rtol=1.e-10)
                print('max_abs_'+k,np.abs(ref[k]-arrays[k]).max())
    np.savez(out,**arrays)
    with out.with_suffix('.csv').open('x',newline='') as f:
        w = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
