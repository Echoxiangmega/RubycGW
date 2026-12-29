"""Alternate two independent VAP processes, one complete update at a time.

Use two trusted vmc_zeroT checkouts. Each process has its own Python
imports, JIT warmup, chain and parameters. Exactly one process computes
at a time. All comparisons and IPC are outside the timers.
Single-thread runs use thread CPU time. For multiple kernel threads,
process CPU time includes the worker pool. Nested BLAS stays serial.
"""
import argparse
import csv
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace


def worker(pipe,root,run,a,tag):
    sys.path.insert(0,str(root))
    cache = os.getenv('PF_BENCH_CACHE_'+tag.upper())
    if cache:
        os.environ['NUMBA_CACHE_DIR'] = cache
    import run_fullpf_vap as vap

    t,theta,cfg,sha = vap.read_start(run,a.threads)
    clock = time.thread_time if a.threads==1 else time.process_time
    t.global_probability,t.balanced_probability = .01,.4
    t.global_filter,t.local_filter = True,True
    sec = vap.projectors(t.g,'gamma')
    opts = SimpleNamespace(chains=16,seed=a.seed,micro=None,raw_burn=0,thin=3,
        global_probability=.01,balanced_probability=.4,correction_span=2,probes=a.probes,
        full_from=0,batch=16,max_mib=3072,sr_scratch_dir=None,samples=16,shift=.05,
        cg_tol=1.e-6,cg_maxiter=100,dual_rows=2048,lr=.015,max_norm=.25,radius=.1,
        max_backtracks=5,min_ess=.6,control='overlap')
    vap.step(t,theta.copy(),vap.sampler(t,sec,opts,55),cfg['V'],opts,1,1)
    opts.samples = a.samples
    chain = vap.sampler(t,sec,opts,0)
    pipe.send((sha,t.g.Ns,t.nf,len(sec.coeff)))
    for i in range(1,a.steps+1):
        if pipe.recv()!=i:
            raise ValueError('Out-of-order step')
        burn = 32 if i==1 else 6
        start = clock()
        theta,row = vap.step(t,theta,chain,cfg['V'],opts,burn,i)
        row['cpu_seconds'] = clock()-start
        pipe.send((row,theta,chain.occ,chain.rng.bit_generator.state))
    pipe.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old',type=Path)
    parser.add_argument('new',type=Path)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=758216)
    parser.add_argument('--steps',type=int,default=6)
    parser.add_argument('--samples',type=int,default=256)
    parser.add_argument('--probes',type=int,default=0)
    parser.add_argument('--threads',type=int,default=1,help='VMC kernel threads per process')
    parser.add_argument('--new-first',action='store_true')
    a = parser.parse_args()
    if a.threads<1:
        parser.error('Use a positive kernel thread count')
    if a.samples<16 or a.samples%16 or a.steps<2 or a.steps%2 or a.probes==1 or a.probes<0:
        parser.error('Use full 16-chain frames, an even step count, and zero or >=2 probes')
    if a.output.exists() or a.old.resolve()==a.new.resolve():
        parser.error('Use distinct checkouts and an unused output name')
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[name] = '1'
    import numpy as np
    ctx = mp.get_context('spawn')
    clients,children,inputs = {},[],[]
    try:
        for tag in ('old','new'):
            root = getattr(a,tag).resolve()
            if not (root/'run_fullpf_vap.py').is_file():
                parser.error(f'No VAP driver in {root}')
            client,child = ctx.Pipe()
            process = ctx.Process(target=worker,args=(child,root,a.run.resolve(),a,tag))
            process.start()
            child.close()
            clients[tag] = client
            children.append(process)
            inputs.append(client.recv())
        if inputs[0]!=inputs[1]:
            raise ValueError('Initial model or parameter mismatch')
        sha,ns,nf,images = inputs[0]
        with a.output.open('x',newline='') as dst:
            for i in range(1,a.steps+1):
                order = ('new','old') if (i%2==1)==a.new_first else ('old','new')
                results = {}
                for tag in order:
                    clients[tag].send(i)
                    results[tag] = clients[tag].recv()
                old,x,u,rng_old = results['old']
                new,y,v,rng_new = results['new']
                np.testing.assert_array_equal(u,v)
                np.testing.assert_allclose(x,y,atol=1.e-10,rtol=1.e-10)
                np.testing.assert_allclose(old['E_per_site'],new['E_per_site'],atol=1.e-10,rtol=1.e-10)
                if rng_old!=rng_new or any(old[k]!=new[k] for k in
                    ('unique','accepted','backtracks','raw_hops','projected_endpoints')):
                    raise AssertionError('Random stream or decision mismatch')
                row = dict(Ns=ns,Nf=nf,images=images,initial_sha256=sha,seed=a.seed,step=i,
                    first=order[0],samples=a.samples,probes=a.probes,burn=32 if i==1 else 6,
                    unique=old['unique'],accepted=old['accepted'],max_abs_theta=float(np.max(abs(x-y))),
                    max_abs_energy=abs(old['E_per_site']-new['E_per_site']))
                if a.threads>1:
                    row.update(threads=a.threads,cpu_clock='process_time')
                for k in ('E_per_site','sampling_seconds','energy_gradient_seconds','sr_seconds',
                          'control_seconds','total_seconds','cpu_seconds'):
                    row['old_'+k],row['new_'+k] = old[k],new[k]
                if i==1:
                    writer = csv.DictWriter(dst,fieldnames=list(row),lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                dst.flush()
                print(ns,i,order[0],old['total_seconds'],new['total_seconds'],row['max_abs_theta'],flush=True)
        for child in children:
            child.join()
            if child.exitcode:
                raise RuntimeError(f'Benchmark worker exited with {child.exitcode}')
    finally:
        for client in clients.values():
            client.close()
        for child in children:
            if child.is_alive():
                child.terminate()
            child.join()


if __name__=='__main__':
    main()
