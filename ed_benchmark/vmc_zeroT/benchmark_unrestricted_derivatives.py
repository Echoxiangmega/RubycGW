#!/usr/bin/env python3
"""Compare full-space Pf derivative kernels and complete SR updates on one pool.

Strict complex128, identical parameters and samples; no physical convergence
claim. Backflow-strength creates a controlled nonzero case, not a trained state.
The dense reference and optimized path use the same SR and line-search rules.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name,value in [('L1',4),('L2',4),('samples',1024),('chains',16),('burn',16),
                       ('thin',2),('sweep-size',90),('chunk-size',32),('threads',3)]:
        p.add_argument('--'+name,type=int,default=value)
    p.add_argument('--backflow-strength',type=float,default=.02)
    p.add_argument('--shift',type=float,default=.05)
    p.add_argument('--learning-rate',type=float,default=.03)
    p.add_argument('--compare-diagonal',action='store_true',help='Also test optional scale-aware SR; same-pool energy is not independent validation')
    p.add_argument('--pool',type=Path,help='Reuse pool.npz and sampling timing from a previous benchmark directory')
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key] = str(a.threads)
    import numpy as np
    import scipy
    import run_unrestricted_vmc as runner
    from unrestricted_ansatz import Metropolis,mc_evaluation,energy_gradient,sr_direction,InsufficientESS
    out = a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'benchmark.json').exists():raise FileExistsError('Use a new output directory')
    config = vars(runner.parser().parse_args([]))
    config.update(geometry='ring3',L1=a.L1,L2=a.L2,ansatz='pfaffian',kernel_backend='numba')
    g,nf = runner.geometry(config);trial = runner.make_trial(g,nf,config)
    theta = trial.initialize('lc_same',.09,.01,2026)
    matrix,_,_ = trial.unpack(theta);rng = np.random.default_rng(526)
    theta = trial.pack(matrix,rng.normal(size=trial.nj)*.03,
        (rng.normal(size=trial.nb)+1j*rng.normal(size=trial.nb))*a.backflow_strength)
    report = dict(Ns=g.Ns,Nf=nf,parameters=trial.nparam,samples=a.samples,threads=a.threads,
        backflow_strength=a.backflow_strength,shift=a.shift,learning_rate=a.learning_rate,
        numpy=np.__version__,scipy=scipy.__version__,source_sha256=runner.source_hashes(config),
        theta_sha256=hashlib.sha256(theta.tobytes()).hexdigest(),
        note='Identical-pool algebra and timing comparison; not independent convergence validation.')
    report['cpu_model'] = next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
        if s.startswith('model name')),None)
    def save():
        (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    sampler = Metropolis(trial,theta,31017,a.chains,a.sweep_size)
    print(f'[setup] Ns={g.Ns}, Nf={nf}, parameters={trial.nparam}; warming compiled paths',flush=True)
    sampler.draw(theta,a.chains,0,1)
    trial.logderivatives(sampler.occ[:1],theta)
    if a.pool:
        source = json.loads((a.pool/'benchmark.json').read_text())
        for key in ('Ns','Nf','parameters','samples','threads','backflow_strength'):
            if source[key] != report[key]:raise ValueError('Pool mismatch: '+key)
        with np.load(a.pool/'pool.npz') as pool:
            np.testing.assert_array_equal(theta,pool['theta'])
            occ = pool['occ'].copy()
        report.update(sampling_seconds=source['sampling_seconds'],acceptance=source['acceptance'],
                      reused_pool=str(a.pool.resolve()))
    else:
        print('[sampling] production pool',flush=True)
        start=time.perf_counter();occ,accept=sampler.draw(theta,a.samples,a.burn,a.thin)
        report.update(sampling_seconds=time.perf_counter()-start,acceptance=accept)
    print(f'[sampling] {report["sampling_seconds"]:.3f}s',flush=True);save()
    start=time.perf_counter();ev=mc_evaluation(trial,theta,occ,3.5,a.chunk_size,chains=a.chains)
    report.update(energy_seconds=time.perf_counter()-start,E=ev.energy,E_error=ev.error,
                  sample_sha256=hashlib.sha256(occ.tobytes()).hexdigest())
    f=np.sqrt(ev.weights)*(ev.local-ev.weights@ev.local);force=2*np.r_[f.real,f.imag]
    print(f'[energy] {report["energy_seconds"]:.3f}s',flush=True);save()
    np.savez(out/'pool.npz',theta=theta,occ=occ)
    reference_gradient,reference_direction = None,None
    for mode in (('dense','auto','diagonal') if a.compare_diagonal else ('dense','auto')):
        trial.derivative_kernel='dense' if mode=='dense' else 'auto'
        trial.derivative_fallbacks=0
        start=time.perf_counter()
        grad,jac,alloc=energy_gradient(trial,theta,ev,a.chunk_size,True,32768,real_jacobian=True)
        gradient_seconds=time.perf_counter()-start
        print(f'[gradient {mode}] {gradient_seconds:.3f}s',flush=True)
        start=time.perf_counter()
        solve_sr = sr_direction
        if mode=='diagonal':
            from unrestricted_sr import diagonal_scaled_direction
            solve_sr = diagonal_scaled_direction
        direction,info=solve_sr(jac,grad,a.shift,1e-6,100,solver='auto',dual_max_rows=4096,
            sample_force=force,preconditioner='auto')
        solve_seconds=time.perf_counter()-start
        diag=np.einsum('ij,ij->j',jac,jac)
        info.update(metric_diagonal_min=float(diag.min()),metric_diagonal_max=float(diag.max()))
        del jac;gc.collect()
        if reference_gradient is None:
            reference_gradient,reference_direction=grad.copy(),direction.copy()
        else:
            report['gradient_relative_difference']=float(np.linalg.norm(grad-reference_gradient)/np.linalg.norm(reference_gradient))
            np.testing.assert_allclose(grad,reference_gradient,rtol=2e-8,atol=2e-9)
            if mode!='diagonal':
                report['direction_relative_difference']=float(np.linalg.norm(direction-reference_direction)/np.linalg.norm(reference_direction))
                np.testing.assert_allclose(direction,reference_direction,rtol=2e-5,atol=2e-7)
        delta=-a.learning_rate*direction
        raw_step_norm=float(np.linalg.norm(delta))
        cap_factor=min(1.,.5/max(raw_step_norm,1e-300));delta*=cap_factor
        start=time.perf_counter();accepted=False;candidate=None
        for attempt in range(13):
            try:
                candidate=mc_evaluation(trial,theta+delta,occ,3.5,a.chunk_size,
                    reference=ev,min_ess=.3*len(occ))
                if candidate.energy <= ev.energy+1e-4*float(grad@delta):
                    accepted=True;break
            except InsufficientESS:pass
            delta*=.5
        line_seconds=time.perf_counter()-start
        report[mode]=dict(gradient_seconds=gradient_seconds,solve_seconds=solve_seconds,
            line_search_seconds=line_seconds,line_search_trials=attempt+1,accepted=accepted,
            E_correlated_after=candidate.energy if accepted else None,
            raw_step_norm=raw_step_norm,euclidean_cap_factor=cap_factor,
            derivative_fallbacks=trial.derivative_fallbacks,
            total_seconds=report['sampling_seconds']+report['energy_seconds']+gradient_seconds+solve_seconds+line_seconds,
            **alloc,**info)
        print(f'[{mode}] total={report[mode]["total_seconds"]:.3f}s, accepted={accepted}, '
              f'solve={solve_seconds:.3f}s, line={line_seconds:.3f}s',flush=True);save()
    report['gradient_speedup']=report['dense']['gradient_seconds']/report['auto']['gradient_seconds']
    report['step_speedup']=report['dense']['total_seconds']/report['auto']['total_seconds'];save()
    print('[done]',out/'benchmark.json',flush=True)


if __name__=='__main__':main()
