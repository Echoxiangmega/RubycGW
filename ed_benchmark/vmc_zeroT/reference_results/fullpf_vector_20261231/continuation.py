"""Three unrestricted exact VAP steps from saved raw states, including restart.

Run from ed_benchmark/vmc_zeroT with BLAS threads set to one at process start.
Use the same script and inputs in both checkouts. Timing is excluded from stdout.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path.cwd()))
import run_fullpf_vap as vap
from fullpf_gauge_symmetry import gauge_projectors


def run(ns, restart):
    src,q,point,tr = {
        216:('fullpf_speed/hole_raw','gamma','sg_E1',True),
        288:('fullpf_sector_speed/raw288','K','lg_A1',False),
    }[ns]
    t,theta,cfg,_ = vap.read_start(Path('reference_results')/src,3)
    sec = gauge_projectors(t.g,q,point,t.nf,tr)
    args = SimpleNamespace(seed=1061, chains=32, micro=124, samples=64,
        batch=64, max_mib=4400, probes=0, full_from=0, thin=1,
        global_probability=.01, balanced_probability=.4, raw_burn=0, correction_span=1,
        sr_blas_threads=3, sr_scratch_dir=None, shift=.05, lr=.01, max_norm=.25,
        radius=.1, max_backtracks=5, min_ess=.6, control='energy', cg_tol=1.e-6,
        cg_maxiter=100, dual_rows=2048, sr_precondition_rank=64)
    chain = vap.sampler(t,sec,args,2)
    history = []
    key = f'{ns}-{vap.digest(theta)}-{point}'
    for i in range(1,4):
        before = vap.digest(theta)
        # Pass the full independent site parameters directly. No periodic
        # chart, lifting, restriction, or signed quotient in this test.
        theta,row = vap.step(t,theta,chain,float(cfg['V']),args,2 if i==1 else 1,i)
        assert row['full_sum'] and row['probes']==0
        assert np.isfinite(theta).all() and np.isfinite(row['E_per_site'])
        history.append(dict(iteration=i,**row))
        rng = json.dumps(chain.rng.bit_generator.state,sort_keys=True).encode()
        record = {k:v for k,v in row.items() if not k.endswith('_seconds')}
        record.update(ns=ns,nf=t.nf,step=i,q=q,point=point,tr=tr,
                      images=len(sec.coeff),parameters=len(theta),start=before,
                      update=vap.digest(theta),endpoint=vap.digest(chain.occ),
                      rng=hashlib.sha256(rng).hexdigest())
        print(json.dumps(record,default=lambda x:x.item(),sort_keys=True,allow_nan=False),flush=True)
        print(time.strftime('%H:%M:%S'),ns,i,record['update'][:10],flush=True,file=sys.stderr)
        if i==1 and restart:
            with tempfile.TemporaryDirectory() as name:
                path = Path(name)
                vap.save(path,theta,chain,history,key)
                fresh = vap.sampler(t,sec,args,2)
                restored,history = vap.restore(path,theta,fresh,key)
                np.testing.assert_array_equal(restored,theta)
                np.testing.assert_array_equal(fresh.occ,chain.occ)
                assert fresh.rng.bit_generator.state==chain.rng.bit_generator.state
                chain,theta = fresh,restored


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restart',action='store_true')
    parser.add_argument('--sizes',nargs='+',type=int,default=[216,288])
    args = parser.parse_args()
    for size in args.sizes:
        run(size,args.restart)
