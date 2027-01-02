"""Cross-check old main and latest main on the same full raw SR step."""
import os,sys,time,json,argparse,subprocess,hashlib,resource
from pathlib import Path
from functools import lru_cache
import numpy as np
@lru_cache(maxsize=3)
def fixture(ns,seed,threads):
    import run_unrestricted_vmc as r
    from fullpf_periodic_projection import periodic_trial
    from fullpf_symmetry import projectors
    l1,l2={144:(2,1),288:(2,2)}[ns]
    cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',pf_threads=threads,random_kind='mixed')
    g,nf=r.geometry(cfg);t=r.make_trial(g,nf,cfg);p=periodic_trial(t,cfg);rng=np.random.default_rng(41)
    tp=p.initialize(seed,.09,.01,2026);tp[-2*p.nb:]=rng.normal(0,.03,2*p.nb);tp[2*p.norb:2*p.norb+p.nj]=rng.normal(0,.04,p.nj)
    return t,p,tp,projectors(g,'off','none')
def run(ns,n,seed,mode):
    from types import SimpleNamespace
    from run_fullpf_vap import sampler,step
    from fullpf_sr import _norms_once
    from fullpf_projected import _center_scale
    threads=int(os.environ["PFOPT_THREADS"])
    t,p,tp,sec=fixture(ns,seed,threads)
    rank,mixed,dual=map(int,mode.split(':'))
    opts=SimpleNamespace(seed=341,chains=32,micro=120,samples=n,batch=64,max_mib=8192,probes=0,full_from=0,thin=1,burn=6,global_probability=.05,balanced_probability=0.,raw_burn=0,correction_span=1,sr_blas_threads=threads,sr_scratch_dir=None,shift=.05,lr=.01,max_norm=.25,radius=.1,max_backtracks=5,min_ess=.6,control='energy',cg_tol=1e-6,cg_maxiter=100,dual_rows=2048,sr_precondition_rank=64,sr_parameter_row_rank=rank,sr_mixed_iterations=mixed,sr_mixed_dual=bool(dual))
    _norms_once(np.ones((4,4),complex));_norms_once(np.ones((4,4)))
    _center_scale(np.ones((4,4),complex),np.zeros(4,complex),np.ones(4))
    c=sampler(t,sec,opts,2);start=time.perf_counter();cpu=time.process_time()
    final,row=step(t,tp,c,4.,opts,6,1,restriction=p)
    row.update(ns=ns,nf=t.nf,seed=seed,mode=mode,threads=threads,wall=time.perf_counter()-start,cpu=time.process_time()-cpu,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        endpoint_sha=hashlib.sha256(c.occ.tobytes()).hexdigest(),
        rng_sha=hashlib.sha256(repr(c.rng.bit_generator.state).encode()).hexdigest(),
        theta_sha=hashlib.sha256(tp.tobytes()).hexdigest())
    np.save(os.environ['PF_BENCH_THETA'],final)
    return row
def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        sys.path.insert(0,str(Path.cwd()))
        for line in sys.stdin:
            ns,n,seed,mode=line.strip().split('/')
            print(json.dumps(run(int(ns),int(n),seed,mode),default=lambda x:x.item()),flush=True)
        return
    a=argparse.ArgumentParser();a.add_argument('output',type=Path);a.add_argument('--base',type=Path,required=True);a.add_argument('--new',type=Path,required=True);a.add_argument('--cache',type=Path,required=True)
    a.add_argument('--cases',nargs='+',default=['144/8192/lc_opposite','288/8192/lc_opposite','288/16384/ps_co_even']);a.add_argument('--pairs',type=int,default=2);a=a.parse_args()
    workers={};files={};modes={'base':'256:200:1','new':'256:200:1'}
    for mode,root in [('base',a.base),('new',a.new)]:
        path=a.output.resolve().parent/(mode+'_latest_theta.npy');files[mode]=path
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
                 NUMBA_CACHE_DIR=str(a.cache.resolve()/'cache_latest'),
                 PF_BENCH_THETA=str(path),PFOPT_THREADS='3' if mode=='base' else '6')
        workers[mode]=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker'],
            cwd=root.resolve()/'ed_benchmark/vmc_zeroT',env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def call(mode,spec):
        p=workers[mode];p.stdin.write(spec+'/'+modes[mode]+'\n');p.stdin.flush();line=p.stdout.readline()
        if not line:raise RuntimeError('worker stopped '+mode+' '+spec)
        return dict(version=mode,**json.loads(line))
    def check(rows):
        a,b=rows
        for k in ('ns','nf','seed','samples','theta_sha','endpoint_sha','rng_sha'):
            if a[k]!=b[k]:raise ValueError(f'not matched {k}: {a[k]} vs {b[k]}')
        assert abs(a['E_per_site']-b['E_per_site'])<1e-10
        for q in rows:
            if q['sr_shift_effective']!=.05 or q['sr_fixed_shift_relative_residual']>1.002e-6:
                raise ValueError(f'Nonmatching validated SR shift/residual on {q["version"]}')
        d=float(np.linalg.norm(np.load(files['base'])-np.load(files['new'])))
        return d
    try:
        with a.output.open('x') as out:
            for spec in a.cases:
                ns,n,seed=spec.split('/')
                # Small warm state, no performance claim and not compared
                # (different small direct solver may be selected).
                for m in workers:call(m,f'{ns}/64/{seed}')
                print('warmed',spec,flush=True)
                for rep in range(a.pairs):
                    rows=[call(m,spec) for m in (('base','new') if rep%2==0 else ('new','base'))]
                    err=check(rows)
                    for x in rows:print(json.dumps(dict(pair=rep,update_diff_norm=err,**x)),file=out,flush=True)
                    print(spec,rep,[(x['version'],x['wall']) for x in rows],err,flush=True)
    finally:
        for p in workers.values():p.stdin.close();p.wait()
if __name__=='__main__':main()
