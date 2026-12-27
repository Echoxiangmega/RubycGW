#!/usr/bin/env python3
"""Fixed-state comparison of symmetric proposal mixtures, with chain errors."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path,help='Completed full-space Pfaffian checkpoint directory')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--compare-local-filter',action='store_true',
                   help='Compare both local factorization settings with matched seeds')
    p.add_argument('--global-filter',action='store_true',default=None,
                   help='Use two-stage global proposals for every case')
    p.add_argument('--mixtures',nargs='+',default=['.05,0','.005,0','.005,.4','.005,.8'],
                   help='Unconditional weights global,balanced. The remainder is uniform hopping.')
    for name,default in [('threads',3),('chains',32),('samples',2048),('thin',2),('burn',64),
                         ('repeat',2),('rng-seed',425921)]:
        p.add_argument('--'+name,type=int,default=default)
    a = p.parse_args()
    if (min(a.threads,a.thin,a.repeat)<1 or a.chains<4 or a.burn<0 or a.rng_seed<0
            or a.samples%a.chains or a.samples<4*a.chains):
        p.error('Need positive sizes, nonnegative burn and seed, four or more chains and complete frames')
    if a.output.exists():
        raise FileExistsError(a.output)
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[key] = '1'
    import numpy as np
    import run_unrestricted_vmc as runner
    from fullpf_stats import energy_diagnostics
    mixtures = [tuple(map(float,item.split(','))) for item in a.mixtures]
    if any(len(w)!=2 or not (0<w[0]<1 and 0<=w[1]<1-w[0]) for w in mixtures):
        p.error('Require a positive global weight, nonnegative balanced weight and positive remainder')
    cfg = json.loads((a.run/'config.json').read_text())
    result = json.loads((a.run/'summary.json').read_text())
    if (cfg.get('trial_kind')!='fullpf_only' or cfg.get('ansatz')!='pfaffian'
            or cfg.get('geometry') not in ('primitive','ring3','fullpf72')):
        p.error('Requires a spinless fullpf_only run')
    with np.load(a.run/'final_params.npz',allow_pickle=False) as z:
        theta = z['theta'].copy()
    digest = hashlib.sha256(theta.tobytes()).hexdigest()
    if result.get('final_parameter_sha256')!=digest or not np.isfinite(theta).all():
        p.error('Final parameters do not match the summary')
    cfg.update(pf_engine='fused',kernel_backend='numba',pf_threads=a.threads,amplitude_kernel='cached',
               packed_sr=False,packed_layout='active',sr_scratch_dir=None,balanced_probability=0.)
    if a.global_filter is not None:
        cfg['global_filter'] = a.global_filter
    g,nf = runner.geometry(cfg)
    if result['Ns']!=g.Ns or result['Nf']!=nf or result['torus_matrix']!=g.M.tolist():
        p.error('Geometry does not match the summary')
    t = runner.make_trial(g,nf,cfg)
    if len(theta)!=t.nparam:
        p.error('Wrong parameter count')
    counts = np.array([2, -1, -1, 2, -1, -1])/g.Ns
    phase = np.exp(2j*np.pi*np.asarray(g.reps).sum(axis=1)/3)
    has_k = np.allclose(g.M.T@np.array([1/3,1/3]),np.rint(g.M.T@np.array([1/3,1/3])))
    def stat(x,secs):
        stats = energy_diagnostics(x,a.chains)
        eff = stats.get('energy_ess_estimate')
        return dict(mean=float(np.mean(x)),chain_error=stats['energy_chain_error'],
                    split_rhat=stats['energy_split_rhat'],ess=eff,
                    ess_per_sampling_second=None if eff is None else eff/secs)
    # Warm compilation and BLAS for the identical shapes. The scientific
    # measurements use new chains and unmodified parameters in every arm.
    sampler = runner.Metropolis(t,theta,a.rng_seed,a.chains)
    pool,_ = sampler.draw(theta,a.chains,0,1)
    runner.mc_evaluation(t,theta,pool,cfg['V'],32,chains=a.chains)
    runs = []
    report = dict(settings={k:v for k,v in vars(a).items() if k not in ('run','output')},
                  Ns=g.Ns,Nf=nf,V=cfg['V'],seed=cfg['seed'],source_theta_sha256=digest,
                  source_sha256=runner.source_hashes(cfg),runs=runs)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    switches = (False,True) if a.compare_local_filter else (t.local_filter,)
    cases = [(i,filtered) for i in range(len(mixtures)) for filtered in switches]
    for repeat in range(a.repeat):
        for i,filtered in (cases if not repeat%2 else reversed(cases)):
            t.local_filter = filtered
            t.global_probability,t.balanced_probability = mixtures[i]
            seed = a.rng_seed+1+repeat*len(mixtures)+i
            sampler = runner.Metropolis(t,theta,seed,a.chains)
            start,cpu = time.perf_counter(),time.process_time()
            x,rate = sampler.draw(theta,a.samples,a.burn,a.thin)
            secs,cpu_s = time.perf_counter()-start,time.process_time()-cpu
            ev = runner.mc_evaluation(t,theta,x,cfg['V'],32,chains=a.chains)
            n = np.zeros((len(x),g.Ns),np.int8)
            n[np.arange(len(x))[:,None],x] = 1
            triangles = n.reshape(len(x),-1,3).sum(axis=2)
            pairs = (triangles*(triangles-1)).sum(axis=1)/(2*triangles.shape[1])
            contrast = counts[x%6].sum(axis=1)
            record = dict(repeat=repeat,global_probability=t.global_probability,balanced_probability=t.balanced_probability,
                global_filter=t.global_filter,local_filter=t.local_filter,
                seed=seed,sampling_s=secs,sampling_cpu_s=cpu_s,acceptance=rate,steps=sampler.last_kernel_stats,
                energy_per_site=stat(ev.local.real/g.Ns,secs),pairs_per_triangle=stat(pairs,secs),
                co_projection=stat(contrast,secs))
            if has_k:
                # A diagonal density observable, not a superconducting pair correlator.
                amps = n.reshape(len(x),-1,6).sum(axis=2)@phase
                record['density_k'] = stat(abs(amps/g.Ns)**2,secs)
            runs.append(record)
            a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            print(json.dumps(record),flush=True)


if __name__=='__main__':
    main()
