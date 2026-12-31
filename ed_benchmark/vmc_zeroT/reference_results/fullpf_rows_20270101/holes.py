"""Cross-check an unrestricted 288-site PF step at filling 11/36.

These short runs test reproducibility on two seeds in two signed sectors.
They do not sample the optimized energy of either phase.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np


def simulate():
    sys.path.insert(0,str(Path.cwd()))
    import run_unrestricted_vmc as runner
    import run_fullpf_vap as vap
    from fullpf_gauge_symmetry import gauge_projectors
    from fullpf_periodic_projection import lift, periodic_trial, release_perturbation

    cfg = dict(geometry='fullpf72',L1=2,L2=2,t=1.,t1=.5,t2=-.5,nf=None,
               filling='11/36',ansatz='pfaffian',backflow='bond',jastrow_shells=4,
               trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',
               pf_threads=3,random_kind='mixed')
    g,nf = runner.geometry(cfg)
    assert (g.Ns,nf)==(288,88)
    t = runner.make_trial(g,nf,cfg)
    p = periodic_trial(t,cfg)
    opts = SimpleNamespace(seed=341, chains=8, micro=124, samples=16,
        batch=64, max_mib=4400, probes=0, full_from=0, thin=1, burn=2,
        global_probability=.01, balanced_probability=.4, raw_burn=0, correction_span=1,
        sr_blas_threads=3, sr_scratch_dir=None, shift=.05, lr=.01, max_norm=.25,
        radius=.1, max_backtracks=5, min_ess=.6, control='energy', cg_tol=1.e-6,
        cg_maxiter=100, dual_rows=2048, sr_precondition_rank=64)

    def digest(a):
        return hashlib.sha256(a.tobytes()).hexdigest()

    results = []
    for seed in ('lc_opposite','ps_co_even'):
        rng = np.random.default_rng(2026)
        tied = p.initialize(seed,.09,.01,2026)
        # Exercise all five legs, including before the first SR update.
        tied[-2*p.nb:] = rng.normal(0,.025,2*p.nb)
        tied[2*p.norb:2*p.norb+p.nj] = rng.normal(0,.04,p.nj)
        theta,_ = release_perturbation(t,p,lift(t,p,tied),.01,619)
        for q,point in [('gamma','sg_E1'), ('0,1/2','sg_B1')]:
            sector = gauge_projectors(g,q,point,nf,True)
            assert np.any(sector.gauge_mask)
            chain = vap.sampler(t,sector,opts,opts.burn)
            print('Checking',seed,q,point,len(sector.coeff),file=sys.stderr,flush=True)
            updated,row = vap.step(t,theta.copy(),chain,4.,opts,opts.burn,1)
            assert row['full_sum'] and not row['probes'] and np.isfinite(updated).all()
            results.append(dict(seed=seed,q=q,point=point,tr=True,ns=g.Ns,nf=nf,
                parameters=len(theta),images=len(sector.coeff),input=digest(theta),
                endpoint=digest(chain.occ),update=digest(updated),
                history={k:v for k,v in row.items() if not k.endswith('_seconds')}))
    return dict(config=cfg,V=4.,options=vars(opts),cases=results)


def compare(args):
    results = []
    for root in (args.base.resolve(),args.new.resolve()):
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                   NUMBA_CACHE_DIR=str(args.jit_root.resolve()/(root.name+'jit')))
        proc = subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker'],
                              cwd=root/'ed_benchmark/vmc_zeroT',env=env,check=True,
                              text=True,stdout=subprocess.PIPE)
        results.append(json.loads(proc.stdout))
    if results[0]!=results[1]:
        raise ValueError('Mismatch in step results at 11/36')
    print(json.dumps(dict(matched=True,**results[1]),allow_nan=False,indent=2))


if __name__=='__main__':
    if sys.argv[1:]==['--worker']:
        print(json.dumps(simulate(),default=lambda x:x.item(),allow_nan=False))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ('base','new','jit-root'):
            parser.add_argument('--'+name,type=Path,required=True)
        compare(parser.parse_args())
