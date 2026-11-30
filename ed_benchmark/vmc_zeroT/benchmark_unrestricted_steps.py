#!/usr/bin/env python3
"""Time complete K-BFGS/SR steps sequentially at production-sized MC pools.

Example from the repository root:
  python ed_benchmark/vmc_zeroT/benchmark_unrestricted_steps.py --output results/step_timing
Step 1 starts at zero backflow; inspect step 2 for the trained nonzero case.
Final evaluation uses a small separate pool and is excluded from step timings.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name,default in [('L1',4),('L2',4),('steps',2),('samples',1024),('chains',16),
                         ('burn',16),('thin',2),('sweep-size',90),('chunk-size',32),('depth',15),('threads',3)]:
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--V',type=float,default=3.5)
    p.add_argument('--seed',default='lc_same')
    p.add_argument('--learning-rate',type=float,default=.03)
    p.add_argument('--backflow',choices=['bond','none'],default='bond')
    p.add_argument('--sr-solver',choices=['auto','cg','woodbury'],default='auto')
    p.add_argument('--optimizers',nargs='+',choices=['bfgs','sr'],default=['bfgs','sr'])
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    a.output = a.output.resolve()
    a.output.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ,OPENBLAS_NUM_THREADS=str(a.threads),OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads))
    records = []
    started = time.perf_counter()
    for optimizer in a.optimizers:
        out = a.output/optimizer
        cmd = [sys.executable,'-u',str(Path(__file__).with_name('run_unrestricted_supercell.py')),
            '--L1',str(a.L1),'--L2',str(a.L2),'--V-values',str(a.V),'--seeds',a.seed,
            '--optimizer',optimizer,'--steps',str(a.steps),'--samples',str(a.samples),
            '--eval-samples',str(a.chains),'--eval-burn','1','--pair-samples','0',
            '--chains',str(a.chains),'--burn',str(a.burn),'--thin',str(a.thin),
            '--sweep-size',str(a.sweep_size),'--chunk-size',str(a.chunk_size),
            '--bfgs-depth',str(a.depth),'--learning-rate',str(a.learning_rate),
            '--backflow',a.backflow,'--sr-solver',a.sr_solver,'--output',str(out)]
        print('[benchmark] sequential '+optimizer,flush=True)
        with (a.output/(optimizer+'.log')).open('w') as log:
            proc = subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in proc.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            if proc.wait():raise subprocess.CalledProcessError(proc.returncode,cmd)
        matches = list(out.glob('V_*/pfaffian/*/'+optimizer+'/history.csv'))
        if len(matches)!=1:raise RuntimeError(f'Expected one history, found {matches}')
        run = matches[0].parent
        summary = json.loads((run/'summary.json').read_text())
        for row in csv.DictReader(matches[0].open()):
            record = dict(optimizer=optimizer,step=int(row['step'])+1,
                stage='initial' if row['step']=='0' else 'trained',
                seconds={k:float(row[k]) for k in ('step_seconds','sampling_local_seconds',
                    'gradient_seconds','direction_seconds','line_search_seconds')},
                accepted=row['accepted']=='True',line_search_trials=int(row['line_search_trials']),
                sr_solver_used=row.get('sr_solver_used'),cg_iterations=row.get('cg_iterations'),
                source_sha256=summary['source_sha256'])
            records.append(record)
            print(json.dumps(record),flush=True)
    settings = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    report = dict(settings=settings,platform=platform.platform(),python=sys.version,
        elapsed_including_setup_and_final_seconds=time.perf_counter()-started,records=records,
        note='Training step timings exclude setup, final measurements and the following checkpoint write; hardware-dependent.')
    (a.output/'timings.json').write_text(json.dumps(report,indent=2)+'\n')
    print('[benchmark] saved '+str(a.output/'timings.json'),flush=True)


if __name__=='__main__':main()
