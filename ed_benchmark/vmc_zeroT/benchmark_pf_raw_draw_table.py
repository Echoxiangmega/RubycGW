"""Fixed-stream matched sampler test, warm both separate checkouts."""
import os,sys,time,json,argparse,subprocess,hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
@lru_cache(maxsize=2)
def fixture(ns,phase):
    import run_unrestricted_vmc as r
    from fullpf_periodic_projection import periodic_trial,lift
    from fullpf_symmetry import projectors,little_irreps,momentum_vector
    l1,l2={144:(2,1),288:(2,2)}[ns]
    cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',pf_threads=3,random_kind='mixed')
    g,nf=r.geometry(cfg);t=r.make_trial(g,nf,cfg);p=periodic_trial(t,cfg);rng=np.random.default_rng(41)
    tp=p.initialize('lc_opposite',.09,.01,2026);tp[-2*p.nb:]=rng.normal(0,.03,2*p.nb);tp[2*p.norb:2*p.norb+p.nj]=rng.normal(0,.04,p.nj)
    theta=lift(t,p,tp)
    if phase=='raw':sec=projectors(g,'off','none')
    else:
        theta+=np.random.default_rng(123).normal(0,.005,len(theta))
        q='0,1/2' if ns==144 else 'gamma'
        sec=projectors(g,q,little_irreps(g,momentum_vector(g,q))[0],True)
    return t,theta,sec

def run(ns,phase,samples):
    from run_fullpf_vap import sampler
    from types import SimpleNamespace
    t,theta,sec=fixture(ns,phase)
    opts=SimpleNamespace(seed=341,chains=32,micro=120,global_probability=.05,
        balanced_probability=0.,raw_burn=0,correction_span=1)
    c=sampler(t,sec,opts,2);start=time.perf_counter();cpu=time.process_time()
    occ,logs,stats=c.draw(theta,samples,6,1)
    wall=time.perf_counter()-start;cpu=time.process_time()-cpu
    sha=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
    return dict(ns=ns,nf=t.nf,phase=phase,samples=samples,images=len(sec.coeff),
        wall=wall,cpu=cpu,occ_sha=sha(occ),logs_sha=sha(logs),end_sha=sha(c.occ),
        rng_sha=hashlib.sha256(repr(c.rng.bit_generator.state).encode()).hexdigest(),stats=stats)

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        sys.path.insert(0,str(Path.cwd()))
        for line in sys.stdin:
            ns,phase,samples=line.strip().split('/')
            print(json.dumps(run(int(ns),phase,int(samples)),default=lambda x:x.item()),flush=True)
        return
    a=argparse.ArgumentParser();a.add_argument('output',type=Path);a.add_argument('--base',type=Path,required=True);a.add_argument('--new',type=Path,required=True);a.add_argument('--cache',type=Path,required=True)
    a.add_argument('--cases',nargs='+',default=['144/raw/8192','288/raw/8192','144/projected/512','288/projected/512']);a.add_argument('--pairs',type=int,default=3);a=a.parse_args()
    workers={}
    for mode,root in [('base',a.base),('new',a.new)]:
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
                 NUMBA_CACHE_DIR=str(a.cache.resolve()/('cache_base' if mode=='base' else os.environ.get('PFOPT_DRAW_CACHE_NEW','cache_drawtable'))))
        workers[mode]=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker'],
            cwd=root.resolve()/'ed_benchmark/vmc_zeroT',env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def call(mode,spec):
        p=workers[mode];p.stdin.write(spec+'\n');p.stdin.flush();line=p.stdout.readline()
        if not line:raise RuntimeError('worker stopped '+mode+' '+spec)
        return dict(version=mode,**json.loads(line))
    def check(a,b):
        for k in ('ns','nf','phase','samples','images','occ_sha','logs_sha','end_sha','rng_sha','stats'):
            if a[k]!=b[k]:raise ValueError(f'not exact {k}: {a[k]} vs {b[k]}')
    try:
        with a.output.open('x') as out:
            for spec in a.cases:
                ns,phase,n=spec.split('/')
                check(*[call(m,f'{ns}/{phase}/64') for m in workers])
                print('warmed',spec,flush=True)
                for rep in range(a.pairs):
                    rows=[call(m,spec) for m in (('base','new') if rep%2==0 else ('new','base'))]
                    check(*rows)
                    for x in rows:print(json.dumps(dict(pair=rep,**x)),file=out,flush=True)
                    print(spec,rep,[(x['version'],x['wall']) for x in rows],flush=True)
    finally:
        for p in workers.values():p.stdin.close();p.wait()
if __name__=='__main__':main()
