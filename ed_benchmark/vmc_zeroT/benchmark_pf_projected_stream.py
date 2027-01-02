"""Paired exact, fixed-sample tests from full-PF VAP input states.

Run this one script from ed_benchmark/vmc_zeroT. Each checkout runs in
its own process. The first call for a new case builds the Markov pool
and warms the timed path. Only the deterministic evaluation is timed.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))


@lru_cache(maxsize=2)
def sample(ns, samples, threads, raw=False, gauge=False):
    import run_fullpf_vap as vap
    import run_unrestricted_vmc as r
    from fullpf_symmetry import projectors,little_irreps,momentum_vector
    from fullpf_periodic_projection import periodic_trial, lift
    l1,l2={72:(1,1),144:(2,1),288:(2,2)}[ns]
    cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',
        ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',
        pf_engine='fused',kernel_backend='numba',pf_threads=threads,random_kind='mixed')
    g,nf=r.geometry(cfg);t=r.make_trial(g,nf,cfg);p=periodic_trial(t,cfg)
    rng=np.random.default_rng(41)
    tp=p.initialize('lc_opposite',.09,.01,2026)
    tp[-2*p.nb:]=rng.normal(0,.03,2*p.nb)
    tp[2*p.norb:2*p.norb+p.nj]=rng.normal(0,.04,p.nj)
    theta=lift(t,p,tp)
    if raw:sec=projectors(g,'off','none')
    else:
        theta+=np.random.default_rng(123).normal(0,.005,len(theta))
        q='0,1/2' if ns==144 or gauge else 'gamma'
        if gauge:
            from fullpf_gauge_symmetry import gauge_projectors,little_irreps as gauge_irreps
            point=gauge_irreps(g,momentum_vector(g,q),nf)[0]
            sec=gauge_projectors(g,q,point,nf,True)
        else:
            point=little_irreps(g,momentum_vector(g,q))[0]
            sec=projectors(g,q,point,True)
    opts=SimpleNamespace(seed=9271,chains=4 if samples%4==0 else 1,micro=120,
        global_probability=.05,balanced_probability=.4,raw_burn=0,correction_span=1)
    x,logs,_=vap.sampler(t,sec,opts,2).draw(theta,samples,2,1)
    return t,theta,4.,sec,x,logs,p if raw else None


def run(case,ns,samples,threads):
    import fullpf_projected_correlations as corr
    from fullpf_projected import evaluate, image_energy_logs
    from fullpf_kernels import _map, parameters, image_table
    from unrestricted_observables import OrderAccumulator
    t,theta,v,sec,x,logs,restriction = sample(ns,samples,threads,case=="rawgrad",case=="gradgauge")
    prep = t.prepare(theta)
    s = parameters(prep)
    ng = len(sec.coeff)
    def digest(a):
        return hashlib.sha256(a.tobytes()).hexdigest()

    if case in ('lc','channels'):
        only = case=='lc'
        sites,op,anchors,_ = corr.plans(t,OrderAccumulator(t,np.full(samples,1./samples)),True)
        edges = np.empty((0,2),np.int64) if only else np.column_stack([t.edge_i,t.edge_j])
        offsets = np.random.default_rng(5).random(samples)
        # The earlier driver has no table argument. Count the new table
        # construction in the measured costs just as measure_correlations does.
        import inspect
        uses_table = 'table' in inspect.signature(corr._chain_correlations).parameters
        def evaluate_pool():
            opts = dict(table=image_table(s,samples*ng)) if uses_table else {}
            def one(i):
                sl = slice(i,None,threads)
                return corr._chain_correlations(s,x[sl].copy(),logs[sl].copy(),sec,prep.jconstant,
                        sites,op,anchors,edges,0,offsets[sl].copy(),None,only,**opts)
            return _map(one,list(range(threads)),threads)
    elif case=='joint':
        def evaluate_pool():
            return [image_energy_logs(prep,sec,x,v,64)]
    elif case in ('grad','gradgauge','energy','rawgrad'):
        def evaluate_pool():
            return [evaluate(t,theta,sec,x,logs,v,case in ('grad','gradgauge','rawgrad'),64,restriction=restriction)]
    else:
        raise ValueError(case)

    start,cpu = time.perf_counter(),time.process_time()
    values = evaluate_pool()
    wall,cost = time.perf_counter()-start,time.process_time()-cpu
    arrays = [a for row in values for a in row if a is not None]
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('Nonfinite output in the regular-root benchmark')
    np.savez(os.environ['PFOPT_VALUES'],**{str(i):a for i,a in enumerate(arrays)})
    return dict(case=case,ns=ns,nf=t.nf,images=ng,samples=samples,threads=threads,
                theta=digest(theta),occupations=digest(x),logs=digest(logs),
                shapes=[a.shape for a in arrays],digests=list(map(digest,arrays)),
                wall=wall,cpu=cost)



def measure(a, replay):
    workers = {}
    files = {k:a.output.resolve().parent/(k+'_projaccum_values.npz') for k in ('base','new')}
    def compare(*rows):
        lhs,rhs=rows
        for key in ('case','ns','nf','images','samples','threads','theta','occupations','logs','shapes'):
            assert lhs[key]==rhs[key],key
        with np.load(files['base']) as x,np.load(files['new']) as y:
            diffs=[]
            for key in x.files:
                u,v=x[key],y[key]
                diffs.append(dict(max_abs=float(np.max(np.abs(u-v),initial=0)),
                                  rel_l2=float(np.linalg.norm(u-v)/max(np.linalg.norm(u),1e-300))))
                np.testing.assert_allclose(u,v,rtol=3e-10,atol=2e-10)
            lhs['output_differences']=rhs['output_differences']=diffs
    def call(version,case):
        worker = workers[version]
        worker.stdin.write(case+'\n')
        worker.stdin.flush()
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError(f'{version} worker stopped in {case}')
        return dict(version=version,**json.loads(line))

    try:
        for name,root in [('base',a.base),('new',a.new)]:
            env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                       MALLOC_ARENA_MAX='2', MALLOC_TRIM_THRESHOLD_='524288', PFOPT_VALUES=str(files[name]),
                       NUMBA_CACHE_DIR=str(a.jit_root.resolve()/('cache_base' if name=='base' else os.environ.get('PFOPT_CACHE_NEW','cache_scratch'))))
            workers[name] = subprocess.Popen(
                [sys.executable,'-u',str(Path(__file__).resolve()),'--worker'],
                cwd=root.resolve()/'ed_benchmark/vmc_zeroT',env=env,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        with a.output.open('x') as stream:
            for case in a.cases:
                spec = f'{case}/{a.threads}'
                compare(*(call(key,spec) for key in workers))
                print('warmed',spec,flush=True)
                for rep in range(a.pairs):
                    order = list(workers)[::-1] if rep%2 else list(workers)
                    rows = [call(key,spec) for key in order]
                    compare(*rows)
                    for row in rows:
                        print(json.dumps(dict(pair=rep,**row)),file=stream,flush=True)
                    print(spec,rep,[(r['version'],round(r['wall'],3)) for r in rows],flush=True)
    finally:
        for worker in workers.values():
            worker.stdin.close()
            worker.wait()


if __name__=='__main__':
    if sys.argv[1:]==['--worker']:
        for line in sys.stdin:
            case,ns,count,threads = line.strip().split('/')
            print(json.dumps(run(case,int(ns),int(count),int(threads)),allow_nan=False),flush=True)
    else:
        replay=None
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('output',type=Path)
        parser.add_argument('--base',type=Path)
        parser.add_argument('--new',type=Path)
        parser.add_argument('--jit-root',type=Path)
        parser.add_argument('--threads',type=int,default=3)
        parser.add_argument('--pairs',type=int,default=4)
        parser.add_argument('--cases',nargs='+',default=[
            f'{kind}/{ns}/6' for ns in (216,288) for kind in ('grad','joint','lc','channels')])
        opts = parser.parse_args()
        if opts.new or opts.base:
            if not all([opts.new,opts.base,opts.jit_root]) or min(opts.pairs,opts.threads)<1:
                parser.error('Specify both checkouts, a cache directory, positive threads and pairs')
            if any(case.split('/')[0] in ('lc','channels') and int(case.split('/')[2])%opts.threads
                   for case in opts.cases):
                parser.error('Use a multiple of the thread count for each pool')
            measure(opts,replay)
        print('PASS exact algebra comparison')
