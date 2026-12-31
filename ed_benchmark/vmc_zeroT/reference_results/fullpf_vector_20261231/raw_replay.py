"""Paired unrestricted sampling from the repository's saved full PF states.

Use with a fixed BLAS thread count. Proposal generation and the independent
energy checks on selected snapshots are outside the timed Markov kernel.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path.cwd()))
import fullpf_kernels as kernels
from run_fullpf_vap import read_start


def digest(*arrays):
    checksum = hashlib.sha256()
    for a in arrays:
        checksum.update(np.ascontiguousarray(a).tobytes())
    return checksum.hexdigest()


def fixture(size, threads=3):
    source = {144:"fullpf_sector_speed/raw144",216:"fullpf_speed/hole_raw",
              288:"fullpf_sector_speed/raw288"}[size]
    t,theta,cfg,_ = read_start(Path("reference_results")/source,threads)
    return t,theta,kernels.parameters(t.prepare(theta)),float(cfg["V"])


def replay(size,mode,samples,seed,fixture):
    trial,theta,state,v = fixture
    rng = np.random.default_rng(seed)
    chains,micro,burn = 32,124,4
    if mode not in ('balanced','uniform','stress','filtered'):
        raise ValueError(mode)
    assert samples%chains==0
    frames = samples//chains
    nf = trial.nf
    starts = np.stack([np.sort(rng.choice(size,nf,replace=False)) for _ in range(chains)])
    pg = .12 if mode=='stress' else .01
    pb = 0. if mode=='uniform' else .4
    filt = mode=='filtered'
    steps = (burn+frames)*micro
    slots,empty,glob,repl,logu = kernels.proposals(rng,chains,steps,size,nf,pg)
    bal = kernels.balance_choices(rng,slots.shape,pb,pg)

    def one(i):
        return kernels._chain(state,starts[i],slots[i],empty[i],glob[i],repl,logu[i],
                              micro,burn,1,frames,False,bal[i],filt,filt,True)

    start,cpu = time.perf_counter(),time.process_time()
    results = kernels._map(one,list(range(chains)),trial.pf_threads)
    wall,cost = time.perf_counter()-start,time.process_time()-cpu
    rows = np.stack([r[0] for r in results])
    ends = np.stack([r[1] for r in results])
    np.testing.assert_array_equal(rows[:,-1],ends)
    assert np.all(np.diff(rows,axis=2)>0)
    counts = np.asarray([r[2:] for r in results])
    energy = kernels._energy(state,ends,trial.edge_i,trial.edge_j,trial.edge_t,v,False)[0]
    assert np.isfinite(energy).all()
    return dict(case=mode,ns=size,nf=nf,samples=samples,seed=seed,micro=micro,burn=burn,
                chains=chains,threads=trial.pf_threads,attempts=steps*chains,
                global_probability=pg,balanced_probability=pb,input=digest(theta),
                proposals=digest(starts,slots,empty,glob,repl,logu,bal),
                endpoint=digest(ends),energy=digest(energy),snapshots=digest(rows),
                counters=digest(counts),totals=counts.sum(axis=0).tolist(),
                wall=wall,cpu=cost)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    if args.threads<1:
        parser.error('Thread count must be positive')
    fixtures = {}
    for line in sys.stdin:
        case,size,samples,seed = line.split()
        size = int(size)
        if size not in fixtures:
            fixtures[size] = fixture(size,args.threads)
        print(json.dumps(replay(size,case,int(samples),int(seed),fixtures[size])),flush=True)
