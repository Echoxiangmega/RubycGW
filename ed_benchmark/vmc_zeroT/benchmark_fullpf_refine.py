#!/usr/bin/env python3
"""Measure one actual SR step starting from a saved full-space Pfaffian."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path,help='Training directory with config.json, summary.json and final_params.npz')
    p.add_argument('--output',type=Path,required=True,help='New benchmark directory')
    for name,default in [('samples',8192),('eval-samples',512),('chains',32),('burn',16),
                         ('eval-burn',64),('thin',2),('threads',3),('blas-threads',1),
                         ('rng-seed',194930),('max-jacobian-mib',5600)]:
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--sr-blas-threads',type=int,default=0)
    p.add_argument('--sr-dual-max-rows',type=int,default=None,help='Override the training threshold')
    p.add_argument('--storage', choices=('compact','packed','inverse'),default='packed')
    p.add_argument('--sr-scratch-dir',type=Path,help='Optional local directory for a file mapping')
    p.add_argument('--learning-rate',type=float,default=.005)
    p.add_argument('--shift',type=float,default=.05)
    a = p.parse_args(argv)
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[key] = str(a.blas_threads)
    import numpy as np
    import run_unrestricted_vmc as runner
    if (min(a.chains,a.samples,a.eval_samples,a.thin,a.threads,a.blas_threads,a.max_jacobian_mib)<1
            or min(a.burn,a.eval_burn,a.rng_seed)<0 or min(a.learning_rate,a.shift)<=0
            or not np.isfinite([a.learning_rate,a.shift]).all() or a.samples%a.chains
            or a.eval_samples%a.chains):
        p.error('Use positive settings, nonnegative burn and seed, and whole chain frames')
    root = a.run.resolve()
    src = root/'final_params.npz'
    cfg = json.loads((root/'config.json').read_text())
    result = json.loads((root/'summary.json').read_text())
    from fullpf_stats import check_final_checkpoint
    check_final_checkpoint(root,result)
    if (cfg.get('trial_kind')!='fullpf_only' or cfg.get('ansatz')!='pfaffian'
            or cfg.get('geometry') not in ('primitive','ring3','fullpf72')):
        p.error('Supply an unrestricted fullpf_only run')
    with np.load(src,allow_pickle=False) as z:
        theta = z['theta'].copy()
    digest = hashlib.sha256(theta.tobytes()).hexdigest()
    if digest!=result.get('final_parameter_sha256') or not np.isfinite(theta).all():
        p.error('Source summary and final parameter vector do not match')
    if a.output.exists():
        raise FileExistsError(a.output)
    cfg.update(output=str(a.output.resolve()),run_dir=str(a.output.resolve()),resume=False,
        steps=1,mode='mc',optimizer='sr',ed=False,reference=None,measure_orders=False,pair_samples=0,
        schedule='constant',time_budget=None,phase_names=['constant'],phase_switches=[],
        samples=a.samples,phase_samples=[a.samples],phase_learning_rates=[a.learning_rate],
        phase_sr_shifts=[a.shift],learning_rate=a.learning_rate,sr_shift=a.shift,
        mc_seed=None,rng_seed=a.rng_seed,chains=a.chains,burn=a.burn,thin=a.thin,eval_burn=a.eval_burn,
        eval_samples=a.eval_samples,compact_sr=True,packed_sr=a.storage!='compact',
        packed_layout='inverse' if a.storage=='inverse' else 'active',
        packed_sr_min_samples=1,sr_solver='auto',sr_preconditioner='auto',sr_regularization='absolute',
        sr_scratch_dir=str(a.sr_scratch_dir.resolve()) if a.sr_scratch_dir else None,
        pf_engine='fused',pf_threads=a.threads,kernel_backend='numba',amplitude_kernel='cached',
        max_jacobian_mib=a.max_jacobian_mib,warm_start=str(src),warm_start_V=cfg['V'],
        warm_start_parameter_sha256=digest,log_level='verbose',progress_interval=15.,progress_bar=False)
    cfg['sr_blas_threads'] = a.sr_blas_threads
    if a.sr_dual_max_rows is not None:
        if a.sr_dual_max_rows < 1:
            p.error('SR dual threshold must be positive')
        cfg['sr_dual_max_rows'] = a.sr_dual_max_rows
    g,nf = runner.geometry(cfg)
    if (result['Ns']!=g.Ns or result['Nf']!=nf or result['V']!=cfg['V']
            or result['torus_matrix']!=g.M.tolist()):
        p.error('Geometry, particle number or interaction disagrees with the source summary')
    a.output.mkdir(parents=True,exist_ok=False)
    runner.write_json(a.output/'config.json',cfg)
    runner.worker(cfg)


if __name__=='__main__':
    main()
