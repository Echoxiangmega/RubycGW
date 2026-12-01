#!/usr/bin/env python3
"""Compare full-space and translation-encoded SR at an identical initial state.

Both branches start from the same physical F/Jastrow/backflow and sampler RNG.
Run sequentially to avoid CPU/memory contention. Later steps follow each
branch's own SR trajectory, so they are not identical-state microbenchmarks.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key,value in [('steps',2),('samples',1024),('chains',16),('burn',16),
                      ('thin',2),('sweep-size',72),('chunk-size',32),('threads',3)]:
        p.add_argument('--'+key,type=int,default=value)
    p.add_argument('--V',type=float,default=3.5)
    p.add_argument('--seed',default='lc_same')
    p.add_argument('--kernel-backend',choices=['auto','numpy','numba'],default='auto')
    p.add_argument('--variants',nargs='+',choices=['unrestricted','periodic72'],default=['unrestricted','periodic72'])
    p.add_argument('--initial-backflow',type=float,default=0.,help='Common complex backflow RMS, for matched nonzero-state timing')
    p.add_argument('--learning-rate',type=float,default=.03)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if (out/'benchmark.json').exists():
        raise FileExistsError('Use a new output directory')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key] = str(a.threads)
    # Import BLAS consumers only after setting the requested thread count.
    import numpy as np
    import scipy
    import run_unrestricted_vmc as runner
    common = vars(runner.parser().parse_args([]))
    common.update(geometry='periodic72',L1=2,L2=2,t=1.,t1=-.5,t2=.5,filling='1/4',
        nf=None,ansatz='pfaffian',optimizer='sr',schedule='constant',steps=a.steps,
        samples=a.samples,eval_samples=a.chains,chains=a.chains,burn=a.burn,
        eval_burn=1,thin=a.thin,sweep_size=a.sweep_size,chunk_size=a.chunk_size,
        learning_rate=a.learning_rate,bfgs_depth=15,sr_solver='auto',sr_dual_max_rows=4096,
        max_jacobian_mib=4096,backflow='bond',amplitude_kernel='cached',
        kernel_backend=a.kernel_backend,
        measure_orders=False,pair_samples=0,seed=a.seed,V=a.V,reference=None,resume=False,
        output=str(out),worker_config=None,scan_mode='independent',direction='up',
        point_role='matched_benchmark_start')
    g,nf = runner.geometry(common)
    periodic = runner.make_trial(g,nf,common)
    reference = periodic.initialize(a.seed,common['seed_amplitude'],common['jitter'],common['rng_seed'])
    f,v,eta = periodic.unpack(reference)
    if a.initial_backflow:
        rng = np.random.default_rng(991)
        eta = a.initial_backflow*(rng.normal(size=len(eta))+1j*rng.normal(size=len(eta)))/np.sqrt(2)
        reference = periodic.pack(f,v,eta)
    matrix_hash = hashlib.sha256(f.tobytes()+v.tobytes()+eta.tobytes()).hexdigest()
    records=[]; snapshots={}
    started=time.perf_counter()
    for name,geometry,l in [('unrestricted','ring3',4),('periodic72','periodic72',2)]:
        if name not in a.variants:
            continue
        config = dict(common,geometry=geometry,L1=l,L2=l,run_dir=str(out/name))
        trial = runner.make_trial(g,nf,config)
        theta = reference if name=='periodic72' else trial.pack(f,v,eta)
        matrix = trial.unpack(theta)
        assert hashlib.sha256(b''.join(x.tobytes() for x in matrix)).hexdigest()==matrix_hash
        initial = out/(name+'_common_initial.npz')
        np.savez(initial,theta=theta)
        config.update(warm_start=str(initial),warm_start_V=a.V)
        run = out/name; run.mkdir(exist_ok=True)
        runner.write_json(run/'config.json',config)
        print(f'[benchmark] {name}: Ns={g.Ns}, Nf={nf}, P={trial.nparam}, common_matrix={matrix_hash}',flush=True)
        cmd=[sys.executable,'-u',str(Path(runner.__file__)), '--worker-config',str(run/'config.json')]
        with (out/(name+'.log')).open('w') as log:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in proc.stdout:
                print(line,end='',flush=True); log.write(line); log.flush()
                if line.startswith('[pfaffian/sr/') and ' 1/' in line:
                    shutil.copyfile(run/'checkpoint.npz',run/'step1_checkpoint.npz')
            if proc.wait():raise subprocess.CalledProcessError(proc.returncode,cmd)
        summary=json.loads((run/'summary.json').read_text())
        for row in csv.DictReader((run/'history.csv').open()):
            records.append(dict(variant=name,step=int(row['step'])+1,parameters=trial.nparam,
                kernel_backend=summary.get('kernel_backend','numpy'),
                seconds={k:float(row[k]) for k in ['step_seconds','sampling_local_seconds','gradient_seconds','direction_seconds','line_search_seconds']},
                sr_solver_used=row.get('sr_solver_used'),accepted=row['accepted']=='True',
                sr_regularization_retries=int(row.get('sr_regularization_retries') or 0),
                sr_shift_effective=float(row.get('sr_shift_effective') or 0.),
                sr_relative_shift=float(row.get('sr_relative_shift') or 0.),
                sr_relative_residual=float(row.get('cg_relative_residual') or 0.),
                line_search_trials=int(row['line_search_trials']),E=float(row['E']),
                jacobian_mib=float(row['jacobian_bytes'])/2**20,
                training_peak_rss_mib=summary['training_peak_rss_mib'],source_sha256=summary['source_sha256']))
        with np.load(run/'step1_checkpoint.npz') as z:
            snapshots[name]=dict(occ=z['sampler_occ'].copy(),rng=str(z['sampler_rng_json']))
        _,_,trained_eta=trial.unpack(np.load(run/'final_params.npz')['theta'])
        compact=[dict(step=r['step'],seconds=r['seconds'],accepted=r['accepted'],trials=r['line_search_trials'])
                 for r in records[-a.steps:]]
        print(f'[benchmark result] {name}: {compact}, final_backflow_norm={np.linalg.norm(trained_eta)}',flush=True)
    same_sampler=((np.array_equal(snapshots['unrestricted']['occ'],snapshots['periodic72']['occ'])
                  and snapshots['unrestricted']['rng']==snapshots['periodic72']['rng'])
                  if len(snapshots)==2 else None)
    cpu_model = None
    try:
        cpu_model = next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                         if line.startswith('model name'))
    except (OSError,StopIteration):
        pass
    report=dict(settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        platform=platform.platform(),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
        cpu_count=os.cpu_count(),cpu_model=cpu_model,common_initial_matrix_sha256=matrix_hash,
        same_sampler_after_first_draw=same_sampler,records=records,
        elapsed_seconds=time.perf_counter()-started,
        notes=['Both variants already use low-rank updates and automatic Woodbury/CG.',
               'Step timings exclude setup, final evaluation and the following checkpoint write.',
               'Step 1 starts from identical physical parameters; later trajectories differ.',
               'Wall time is hardware dependent; a reduction in parameters is not an equal wall-time speedup.'])
    runner.write_json(out/'benchmark.json',report)
    if same_sampler is False:raise AssertionError('First-draw sampler trajectories differ')
    print('[benchmark done] '+str(out/'benchmark.json'),flush=True)


if __name__=='__main__':
    main()
