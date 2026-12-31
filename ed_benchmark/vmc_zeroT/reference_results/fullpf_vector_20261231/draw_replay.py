"""Isolate ProjectedSampler.draw with the same initial conditions as a VAP step."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path.cwd()))
from fullpf_gauge_symmetry import gauge_projectors
from fullpf_periodic_projection import periodic_trial, release_perturbation
from fullpf_projected_sampler import ProjectedSampler
from run_fullpf_vap import digest, read_start


def fixture(size):
    source,q,point,tr = {
        216: ('fullpf_speed/hole_raw','gamma','sg_E1',True),
        288: ('fullpf_sector_speed/raw288','K','lg_A1',False),
    }[size]
    t,theta,cfg,_ = read_start(Path('reference_results')/source,3)
    sec = gauge_projectors(t.g,q,point,t.nf,tr)
    if size==288:
        theta,_ = release_perturbation(t,periodic_trial(t,cfg),theta,.01,619)
    return t,theta,sec


def draw(size, samples, seed, data):
    trial,theta,sector = data
    chain = ProjectedSampler(trial,sector,np.random.SeedSequence([seed,2]),32,
                             micro=124,global_probability=.01,balanced_probability=.4)
    start,cpu = time.perf_counter(),time.process_time()
    occ,logs,stats = chain.draw(theta,samples,2,1)
    wall,cost = time.perf_counter()-start,time.process_time()-cpu
    np.testing.assert_array_equal(chain.occ,occ[-32:])
    assert logs.shape==(samples,len(sector.coeff))
    rng = json.dumps(chain.rng.bit_generator.state,sort_keys=True).encode()
    return dict(case='release',ns=size,nf=trial.nf,samples=samples,seed=seed,
                images=logs.shape[1],threads=trial.pf_threads,start=digest(theta),
                endpoint=digest(chain.occ),snapshots=digest(occ),logs=digest(logs),
                rng=hashlib.sha256(rng).hexdigest(),wall=wall,cpu=cost,**stats)


if __name__=='__main__':
    fixtures = {}
    for line in sys.stdin:
        case,ns,samples,seed = line.split()
        if case!='release':
            raise ValueError(case)
        ns = int(ns)
        if ns not in fixtures:
            fixtures[ns] = fixture(ns)
        print(json.dumps(draw(ns,int(samples),int(seed),fixtures[ns])),flush=True)
