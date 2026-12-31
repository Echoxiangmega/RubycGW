#!/usr/bin/env python3
"""Matched-state PF SR wall/CPU timing through run_fullpf_vap.step.

Run on baseline and new checkouts sequentially with the same arguments.
JIT warmup excluded, each repeat resets theta and exact sampling stream.
This benchmarks steps (not independent converged energies or a full scan).
The default is a portable small-budget benchmark, not production scaling.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter,process_time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--sites',type=int,nargs='+',choices=[72,144,288],default=[72,144,288])
    parser.add_argument('--samples',type=int,default=256)
    parser.add_argument('--chains',type=int,default=4)
    parser.add_argument('--micro',type=int,default=55)
    parser.add_argument('--burn',type=int,default=2)
    parser.add_argument('--thin',type=int,default=1)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--control',choices=['overlap','energy'],default='overlap')
    parser.add_argument('--global-probability',type=float,default=.01)
    parser.add_argument('--projector',choices=['translation','physical'],default='translation',
                        help='Translation+TR at Gamma, or actual little-group A1/identity at Gamma')
    parser.add_argument('--seed',default='lc_opposite')
    parser.add_argument('--momentum',default='gamma')
    parser.add_argument('--point',default=None,help='Actual little-group irrep, or none; defaults to first when physical')
    parser.add_argument('--no-tr',action='store_true')
    parser.add_argument('--release-jitter',type=float,default=0.)
    parser.add_argument('--phases',nargs='+',choices=['raw','projected','release'],default=['raw','projected'])
    a=parser.parse_args()
    if (a.samples<a.chains or a.samples%a.chains
            or min(a.chains,a.micro,a.threads,a.repeats,a.thin)<1 or a.burn<0
            or not 0<=a.global_probability<1):
        parser.error('Invalid sampling budget')
    if a.output.exists():raise FileExistsError(a.output)
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[k]='1'
    import numpy as np
    import scipy,numba,platform
    from types import SimpleNamespace
    import run_unrestricted_vmc as r
    from fullpf_periodic_projection import periodic_trial,lift,quotient
    from fullpf_symmetry import projectors,little_irreps,momentum_vector
    from run_fullpf_vap import step,sampler
    import hashlib
    # Compile optional streaming reductions on a tiny array before timing
    # the larger budgets which actually select them.
    import fullpf_sr,fullpf_projected
    if hasattr(fullpf_sr,'_norms_once'):
        fullpf_sr._norms_once(np.ones((4,4),complex))
        fullpf_sr._norms_once(np.ones((4,4)))
    if hasattr(fullpf_projected,'_center_scale'):
        fullpf_projected._center_scale(np.ones((4,4),complex),np.zeros(4,complex),np.ones(4))

    results=[]
    for ns in a.sites:
        l1,l2={72:(1,1),144:(2,1),288:(2,2)}[ns]
        cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',
                 ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',
                 pf_engine='fused',kernel_backend='numba',pf_threads=a.threads,random_kind='mixed')
        g,nf=r.geometry(cfg);full=r.make_trial(g,nf,cfg);periodic=periodic_trial(full,cfg)
        rng=np.random.default_rng(41)
        tp=periodic.initialize(a.seed,.09,.01,2026)
        tp[-2*periodic.nb:]=rng.normal(0,.03,2*periodic.nb)
        tp[2*periodic.norb:2*periodic.norb+periodic.nj]=rng.normal(0,.04,periodic.nj)
        theta=lift(full,periodic,tp)
        point=a.point or ('none' if a.projector=='translation' else little_irreps(g,momentum_vector(g,a.momentum))[0])
        opts=SimpleNamespace(seed=341,chains=a.chains,micro=a.micro,samples=a.samples,
            batch=64,max_mib=8192,probes=0,full_from=0,thin=a.thin,burn=a.burn,
            global_probability=a.global_probability,balanced_probability=0.,raw_burn=0,correction_span=1,
            sr_blas_threads=a.threads,sr_scratch_dir=None,shift=.05,lr=.01,max_norm=.25,
            radius=.1,max_backtracks=5,min_ess=.6,control=a.control,cg_tol=1.e-6,cg_maxiter=100,
            dual_rows=2048,sr_precondition_rank=64)
        spatial=projectors(g,a.momentum,point,not a.no_tr)
        for phase in a.phases:
            restricted=phase!='release'
            p=periodic if restricted else None
            start_theta=tp if restricted else (theta+np.random.default_rng(123).normal(0,a.release_jitter,len(theta)) if a.release_jitter else theta)
            sec=projectors(g,'off','none') if phase=='raw' else quotient(p,spatial) if restricted else spatial
            # Compile on the same state/key with a small budget. No warmup
            # samples or optimizer updates are included in timed repeats.
            warm=SimpleNamespace(**dict(vars(opts),samples=a.chains*2))
            step(full,start_theta,sampler(full,sec,warm,2),4.,warm,0,1,restriction=p)
            rows=[]
            for repeat in range(a.repeats):
                engine=sampler(full,sec,opts,2)
                wall,cpu=perf_counter(),process_time()
                final,row=step(full,start_theta,engine,4.,opts,a.burn,1,restriction=p)
                wall,cpu=perf_counter()-wall,process_time()-cpu
                row.update(wall_seconds=wall,cpu_seconds=cpu,
                           endpoint_sha256=hashlib.sha256(engine.occ.tobytes()).hexdigest(),
                           theta_change_norm=float(np.linalg.norm(final-start_theta)))
                rows.append(row)
            result=dict(Ns=ns,Nf=nf,images=len(sec.coeff),phase=phase,point=sec.point,
                        theta_sha256=hashlib.sha256(theta.tobytes()).hexdigest(),
                        nparam=len(start_theta),momentum=a.momentum,tr=sec.real,rows=rows)
            results.append(result)
            print(ns,phase,len(sec.coeff),'median wall',np.median([x['wall_seconds'] for x in rows]),
                  'median CPU',np.median([x['cpu_seconds'] for x in rows]),flush=True)
            a.output.parent.mkdir(parents=True,exist_ok=True)
            a.output.write_text(json.dumps(dict(options={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                 python=platform.python_version(),cpu_model=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),'unknown') if Path('/proc/cpuinfo').exists() else 'unknown',numpy=np.__version__,scipy=scipy.__version__,numba=numba.__version__,
                 source_sha256={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                for name in ('fullpf_kernels.py','fullpf_columns.py','fullpf_transitions.py','fullpf_joint.py',
                                             'fullpf_projected.py','fullpf_projected_sampler.py','fullpf_sr.py','unrestricted_sr.py','unrestricted_ansatz.py','run_fullpf_vap.py')},
                 records=results),default=lambda x:x.item(),indent=2)+'\n')


if __name__=='__main__':main()
