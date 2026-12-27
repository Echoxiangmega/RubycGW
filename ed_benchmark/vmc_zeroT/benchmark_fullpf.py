#!/usr/bin/env python3
"""Compare legacy and fused full Pfaffian MC, same pool for energy and SR."""
import argparse
import json
import os
from pathlib import Path
import platform
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, value in [('L1', 2), ('L2', 2), ('samples', 1024), ('threads', 3), ('burn', 16),
                        ('thin', 2), ('chains', 32), ('repeat', 3), ('rng', 4520)]:
        parser.add_argument('--'+name, type=int, default=value)
    parser.add_argument('--geometry', choices=('primitive','fullpf72','ring3'), default='fullpf72')
    parser.add_argument('--blas-threads', type=int, help='Override BLAS thread count for both paths')
    parser.add_argument('--filling', default='11/36')
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    if a.samples % a.chains or min(a.repeat, a.threads, a.samples, a.chains, a.thin) <= 0 or a.burn < 0:
        raise ValueError('Require positive sizes, whole frames and nonnegative burn')
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[key] = str(a.blas_threads or a.threads)
    import numpy as np
    import numba
    import scipy
    from fullpf_sr import compact_gradient
    import run_unrestricted_vmc as runner
    from unrestricted_ansatz import Metropolis, mc_evaluation, energy_gradient, sr_direction
    args = vars(runner.parser().parse_args([]))
    args.update(geometry=a.geometry,L1=a.L1,L2=a.L2,filling=a.filling,
                trial_kind='fullpf_only',ansatz='pfaffian',kernel_backend='numba',
                random_kind='stratified',pf_threads=a.threads)
    g, nf = runner.geometry(args)
    trial = runner.make_trial(g, nf, args)
    theta = trial.initialize('lc_opposite', .09, .01, a.rng)
    f, _, _ = trial.unpack(theta)
    rng = np.random.default_rng(a.rng+1)
    theta = trial.pack(f, rng.normal(size=trial.nj)*.03,
                       (rng.normal(size=trial.nb)+1j*rng.normal(size=trial.nb))*.02)
    records = []
    report = dict(settings={k:v for k,v in vars(a).items() if k != 'output'}, ns=g.Ns,nf=nf,
                  nparam=trial.nparam,numpy=np.__version__,numba=numba.__version__,scipy=scipy.__version__,
                  platform=platform.platform(),runs=records,source_sha256=runner.source_hashes(args))
    a.output.parent.mkdir(exist_ok=True, parents=True)
    if a.output.exists():
        raise FileExistsError(a.output)

    def train(fused, occ):
        t = time.perf_counter()
        ev = mc_evaluation(trial, theta, occ, 4., 32, chains=a.chains)
        t1 = time.perf_counter()
        if fused:
            grad, design, alloc = compact_gradient(trial, theta, ev, 32, 32768)
        else:
            grad, design, alloc = energy_gradient(trial, theta, ev, 32, True, 32768, real_jacobian=True)
        t2 = time.perf_counter()
        force = 2*np.sqrt(ev.weights)*(ev.local-ev.weights@ev.local)
        direction, info = sr_direction(design, grad, .1, solver='auto', dual_max_rows=4096,
                                       sample_force=np.r_[force.real, force.imag])
        t3 = time.perf_counter()
        del design
        d = -.03*direction
        d *= min(1., .5/max(1.e-30, np.linalg.norm(d)))
        candidate = mc_evaluation(trial, theta+d, occ, 4., 32, reference=ev, chains=a.chains)
        t4 = time.perf_counter()
        result = dict(local_s=t1-t,gradient_s=t2-t1,sr_s=t3-t2,one_line_search_s=t4-t3,
                      energy=ev.energy,energy_error=ev.error,candidate_energy=candidate.energy,
                      ess=candidate.ess,jacobian_bytes=alloc['jacobian_bytes'],
                      solver=info['sr_solver_used'],residual=info['cg_relative_residual'])
        return result, ev.local, grad, direction

    print('Warmup',g.Ns,nf,trial.nparam,flush=True)
    for fused in (False, True):
        trial.fused_pf = fused
        x = Metropolis(trial, theta, a.rng+2, a.chains).draw(theta, a.chains, 0, 1)[0]
        train(fused, x)
    for repeat in range(a.repeat):
        pool, outputs = None, {}
        for fused in ((False, True) if repeat % 2 == 0 else (True, False)):
            trial.fused_pf = fused
            sampler = Metropolis(trial, theta, a.rng+repeat+100, a.chains)
            start = time.perf_counter()
            own, acc = sampler.draw(theta, a.samples, a.burn, a.thin)
            duration = time.perf_counter()-start
            if pool is None:
                pool = own
            print(f'Sampled repeat {repeat}, fused={fused}, {duration:.3f}s',flush=True)
            result, *arrays = train(fused, pool)
            outputs[fused] = arrays
            result.update(repeat=repeat,fused=fused,sampling_s=duration,acceptance=acc,
                          pool_source='legacy' if repeat % 2 == 0 else 'fused')
            result['step_s'] = sum(result[k] for k in ('sampling_s','local_s','gradient_s','sr_s','one_line_search_s'))
            records.append(result)
            print(json.dumps(result), flush=True)
        for key, ref, new in zip(('local','gradient','direction'), outputs[False], outputs[True]):
            err = float(np.linalg.norm(ref-new)/max(1.e-30,np.linalg.norm(ref)))
            result[key+'_relative_difference'] = err
            if not np.isfinite(err) or err > (2.e-5 if key == 'direction' else 2.e-8):
                raise AssertionError((key, err))
        np.testing.assert_allclose(records[-1]['candidate_energy'], records[-2]['candidate_energy'],
                                   rtol=1.e-8, atol=1.e-9)
        a.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
