#!/usr/bin/env python3
"""Compare legacy and preconditioned 8192-sample SR on one identical pool.

Times exclude setup/checkpoint I/O. Reweighted trial energies are diagnostics,
not independent validation of convergence. Optional pool caches are large.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--pool',type=Path,help='Reuse a previously saved pool (jac.npy, grad.npy, force.npy, occ.npy, theta.npy, pool.json)')
    p.add_argument('--save-pool',action='store_true')
    p.add_argument('--samples',type=int,default=8192)
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--shift',type=float,default=.05)
    p.add_argument('--learning-rate',type=float,default=.005)
    p.add_argument('--rank',type=int,default=64)
    p.add_argument('--sweep-size',type=int,default=90)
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
    config.update(geometry='periodic72',L1=2,L2=2,ansatz='pfaffian',optimizer='sr',
        kernel_backend='numba',seed='lc_same',V=3.5,chains=16,chunk_size=32,sweep_size=a.sweep_size)
    g,nf = runner.geometry(config);trial = runner.make_trial(g,nf,config)
    if a.pool:
        pool = a.pool.resolve()
        report = json.loads((pool/'pool.json').read_text())
        for key in ('Ns','Nf','parameters','samples','threads','shift','learning_rate'):
            expected = dict(Ns=g.Ns,Nf=nf,parameters=trial.nparam,samples=a.samples,
                threads=a.threads,shift=a.shift,learning_rate=a.learning_rate)[key]
            if report[key] != expected:raise ValueError(f'Pool mismatch: {key}')
        theta,occ,grad,force = [np.load(pool/(k+'.npy')) for k in ('theta','occ','grad','force')]
        jac = np.load(pool/'jac.npy',mmap_mode='r')
        with np.load(pool/'energy.npz') as z:
            # Construct without recomputing local energies.
            from unrestricted_ansatz import Evaluation
            ev = Evaluation(occ,z['logs'].copy(),z['weights'].copy(),report['E'],z['local'].copy(),
                report.get('variance',float(np.var(z['local']))),error=report['E_error'])
        print('[pool] reused identical parameters and samples',flush=True)
    else:
        theta = (np.load(a.checkpoint)['theta'] if a.checkpoint else
                 trial.initialize('lc_same',.09,.01,2026))
        sampler = Metropolis(trial,theta,31017,16,a.sweep_size)
        t=time.perf_counter();occ,accept=sampler.draw(theta,a.samples,16,2)
        sampling=time.perf_counter()-t
        t=time.perf_counter();ev=mc_evaluation(trial,theta,occ,3.5,32,chains=16)
        energy=time.perf_counter()-t
        t=time.perf_counter();grad,jac,_=energy_gradient(trial,theta,ev,32,True,4096,real_jacobian=True)
        gradient=time.perf_counter()-t
        f=np.sqrt(ev.weights)*(ev.local-ev.weights@ev.local)
        force=2*np.r_[f.real,f.imag]
        report=dict(Ns=g.Ns,Nf=nf,parameters=trial.nparam,samples=a.samples,threads=a.threads,
            shift=a.shift,learning_rate=a.learning_rate,sweep_size=a.sweep_size,
            E=ev.energy,E_error=ev.error,variance=ev.variance,acceptance=accept,
            sampling_seconds=sampling,energy_seconds=energy,gradient_seconds=gradient,
            checkpoint_source=None if a.checkpoint is None else str(a.checkpoint.resolve()),
            checkpoint_sha256=hashlib.sha256(theta.tobytes()).hexdigest(),
            backflow_norm=float(np.linalg.norm(trial.unpack(theta)[2])))
        if a.save_pool:
            for name,value in dict(theta=theta,occ=occ,grad=grad,jac=jac,force=force).items():np.save(out/(name+'.npy'),value)
            np.savez(out/'energy.npz',local=ev.local,logs=ev.logs,weights=ev.weights)
            runner.write_json(out/'pool.json',report)
    cpu_model = None
    try:
        cpu_model = next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                         if line.startswith('model name'))
    except (OSError,StopIteration):pass
    report.update(platform=platform.platform(),python=platform.python_version(),
        cpu_model=cpu_model,kernel_backend=trial.kernel_backend,numpy=np.__version__,scipy=scipy.__version__,
        source_sha256=runner.source_hashes(config),precondition_rank=a.rank)
    shared=sum(report[k] for k in ('sampling_seconds','energy_seconds','gradient_seconds'))
    for name,pre in [('baseline','diagonal'),('optimized','auto')]:
        t=time.perf_counter()
        direction,info=sr_direction(jac,grad,a.shift,1e-6,100,solver='auto',dual_max_rows=4096,
            sample_force=force,preconditioner=pre,precondition_rank=a.rank)
        info=dict(seconds=time.perf_counter()-t,**info)
        print(f'[solve {name}] {info["seconds"]:.3f}s, shift={info["sr_shift_effective"]:g}, '
              f'residual={info["cg_relative_residual"]:.3g}',flush=True)
        delta=-a.learning_rate*direction
        delta*=min(1.,.5/max(np.linalg.norm(delta),1e-300))
        t=time.perf_counter();accepted=False
        for attempt in range(13):
            try:
                candidate=mc_evaluation(trial,theta+delta,occ,3.5,32,reference=ev,min_ess=.3*len(occ))
                if candidate.energy <= ev.energy+1e-4*float(grad@delta):
                    accepted=True;break
            except InsufficientESS:pass
            delta*=.5
        info.update(line_search_seconds=time.perf_counter()-t,line_search_trials=attempt+1,
            accepted=accepted,step_norm=float(np.linalg.norm(delta)) if accepted else 0.,
            E_correlated_after=candidate.energy if accepted else None,
            ESS=candidate.ess if accepted else None)
        info['iteration_components_seconds']=shared+info['seconds']+info['line_search_seconds']
        report[name]=info
        print(name,json.dumps(info),flush=True)
        runner.write_json(out/'benchmark.json',report)
    print('[done]',out/'benchmark.json',flush=True)


if __name__=='__main__':main()
