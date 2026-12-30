"""Replay 8192 raw chain frames with a supplied pre-row-cache kernel.
Use git show BASE:ed_benchmark/vmc_zeroT/fullpf_kernels.py > baseline.py.
Run from repository root or this directory; no physical state is optimized.
"""
import json,time,hashlib,sys,importlib.util
import numpy as np
from test_slater_periodic_chart import chart_setup
from slater_correlations import embedded
import fullpf_kernels as new
spec=importlib.util.spec_from_file_location("baseline_fullpf_kernels",sys.argv[1]);old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
for l1,l2 in [(2,1),(2,2)]:
    t,c,tp,r,_=chart_setup(l1,l2,22*l1*l2,'random_0005')
    pf,theta=embedded(t,c.lift(tp));pf.pf_threads=3
    # Perturb full pair matrix, keeping rank >Nf, and retain bond backflow.
    rng=np.random.default_rng(8);theta[:2*pf.norb]+=rng.normal(size=2*pf.norb)*.001
    s=old.parameters(pf.prepare(theta));chains=32;frames=256;sweep=124
    start=np.stack([np.sort(rng.choice(t.g.Ns,t.nf,replace=False)) for i in range(chains)])
    slots,empty,gi,repl,logu=old.proposals(rng,chains,frames*sweep,t.g.Ns,t.nf,.01)
    for balprob,filtering in [(0.,False),(.4,True)]:
        balance=old.balance_choices(rng,slots.shape,balprob,.01)
        args=[(s,start[i],slots[i],empty[i],gi[i],repl,logu[i],sweep,0,1,frames,False,balance[i],filtering,filtering) for i in range(chains)]
        results=[]
        for module in (old,new):
            module._chain(*args[0])
            st=time.perf_counter();res=old._map(lambda z:module._chain(*z),args,3);elapsed=time.perf_counter()-st
            arr=np.stack([z[0] for z in res]);stats=np.sum([z[2:] for z in res],axis=0);results.append((arr,stats))
            print(json.dumps(dict(Ns=t.g.Ns,kernel=module.__name__,balanced=balprob,filters=filtering,seconds=elapsed,endpoint=hashlib.sha256(arr.tobytes()).hexdigest(),stats=stats.tolist())),flush=True)
        x,stats=results[0];y,other=results[1]
        print(json.dumps(dict(Ns=t.g.Ns,balanced=balprob,paths_exact=bool(np.array_equal(x,y)),stats_exact=bool(np.array_equal(stats,other)))),flush=True)
