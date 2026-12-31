"""Warm, alternate and verify two exact PF implementations on identical inputs."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
WORKERS = {
    'step': HERE.parent/'fullpf_signed_hops_20261231'/'sector_run.py',
    'draw': HERE/'draw_replay.py',
    'raw': HERE/'raw_replay.py',
    'spin': HERE/'spin_replay.py',
}
# The last field is the number of pairs. For raw walks, each pair has its
# own seed. Projected steps and spin timings repeat an identical fixture.
CASES = {
    'draw': ['release/288/64/6','release/216/256/4','release/288/192/4'],
    'step': ['144/periodic/256/6', '216/raw/512/6', '288/periodic/96/6',
             '144/imag/192/6', '144/release/128/6', '216/release/64/6',
             '288/release/64/4'],
    'raw': ['balanced/144/2048/4','balanced/216/2048/4','balanced/288/2048/4',
            'uniform/288/1024/4','stress/216/512/4','filtered/288/1024/4'],
    'spin': ['pool/96/12/6','repeat/96/24/6','chain/96/12/6',
             'pool/216/12/6','repeat/216/24/6','chain/216/12/6'],
}
WARM = {
    'draw': ['release/216/32','release/288/32'],
    'step': ['216/raw/32','144/periodic/32'],
    'raw': ['balanced/144/32','uniform/216/32'],
    'spin': ['pool/96/2','chain/96/4','pool/216/2'],
}


def check(a, b):
    if {a['version'],b['version']} != {'base','new'}:
        raise ValueError('Need one measurement of each version per pair')
    # Compare every non-timing field, including digests of the full
    # trajectory, SR update and chain endpoint when present.
    ignore = {'version','wall','cpu'}
    keys = [k for k in set(a)|set(b) if k not in ignore and not k.endswith('_seconds')]
    diff = [k for k in keys if k not in a or k not in b or a[k]!=b[k]]
    if diff:
        raise ValueError(f'Numerical or configuration mismatch in {sorted(diff)}')


def measure(mode, roots, cases, cache, out, spin_threads, raw_threads=3):
    workers = {}
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1',
               MALLOC_ARENA_MAX='2', MALLOC_TRIM_THRESHOLD_='524288',
               PYTHONDONTWRITEBYTECODE='1')

    def call(version, case, rep=0, warm=False):
        worker = workers[version]
        extra = {'step':1, 'draw':341, 'raw':281 if warm else 1930+rep, 'spin':spin_threads}[mode]
        worker.stdin.write(case.replace('/',' ')+f' {extra}\n')
        worker.stdin.flush()
        data = worker.stdout.readline()
        if not data:
            raise RuntimeError(f'{version} worker stopped during {case}')
        row = dict(version=version, **json.loads(data))
        if mode=='step' and worker.stdout.readline().strip()!='done':
            raise RuntimeError(f'Unexpected worker output for {case}')
        if not warm:
            print(json.dumps(row),file=out,flush=True)
        wall = row['total_seconds' if mode=='step' else 'wall']
        cpu = row['cpu_seconds' if mode=='step' else 'cpu']
        print(time.strftime('%H:%M:%S'), 'warm' if warm else 'run',
              version,case,rep,round(wall,3),round(cpu,3),flush=True)
        return row

    try:
        for version,root in roots.items():
            settings = env.copy()
            if cache is not None:
                settings['NUMBA_CACHE_DIR'] = str(cache.resolve()/(root.name+'jit'))
            command = [sys.executable,'-u',str(WORKERS[mode])]
            if mode=='raw':
                command.extend(['--threads',str(raw_threads)])
            workers[version] = subprocess.Popen(
                command,
                cwd=root.resolve()/'ed_benchmark/vmc_zeroT',env=settings,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        for version in workers:
            for case in WARM[mode]:
                call(version,case,warm=True)
        for spec in cases:
            case,count = spec.rsplit('/',1)
            for i in range(int(count)):
                order = list(workers)[::-1] if i%2 else list(workers)
                check(*(call(version,case,i) for version in order))
    finally:
        for worker in workers.values():
            worker.stdin.close()
            worker.wait()


def summarize(mode, path):
    groups = defaultdict(list)
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row['ns'],row['phase' if mode=='step' else 'case'],row['samples']
            groups[key].append(row)
    if not groups:
        raise ValueError('No measurements')
    fields = ['wall','cpu']
    if mode=='step':
        fields = [k+'_seconds' for k in ('total','cpu','sampling','energy_gradient','sr','control')]
    for key,rows in groups.items():
        if len(rows)%2:
            raise ValueError(f'Missing measurement for {key}')
        for a,b in zip(rows[::2],rows[1::2]):
            check(a,b)
        print(*key, 'pairs',len(rows)//2)
        for field in fields:
            x,y = ([r[field] for r in rows if r['version']==v] for v in ('base','new'))
            paired = median(a/b for a,b in zip(x,y))
            print(f'  {field:24} {median(x):8.3f} {median(y):8.3f} '
                  f'{median(x)/median(y):6.3f}x  paired {paired:6.3f}x')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=CASES)
    parser.add_argument('output',type=Path)
    parser.add_argument('--base',type=Path)
    parser.add_argument('--new',type=Path)
    parser.add_argument('--jit-root',type=Path)
    parser.add_argument('--cases',nargs='+')
    parser.add_argument('--spin-threads',type=int,default=3)
    parser.add_argument('--raw-threads',type=int,default=3)
    args = parser.parse_args()
    if min(args.raw_threads,args.spin_threads)<1:
        parser.error('Thread counts must be positive')
    if args.base or args.new:
        if not args.base or not args.new:
            parser.error('Supply both --base and --new or omit both to verify a log')
        with args.output.open('x') as out:
            measure(args.mode,{'base':args.base,'new':args.new},
                    args.cases or CASES[args.mode],args.jit_root,out,args.spin_threads,args.raw_threads)
    summarize(args.mode,args.output)
