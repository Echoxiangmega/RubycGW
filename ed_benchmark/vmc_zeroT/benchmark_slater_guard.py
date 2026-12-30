"""Matched actual projected Slater pool; baseline module supplied explicitly."""
import time,json,hashlib,sys,importlib.util
import numpy as np
from test_slater_periodic_chart import chart_setup
from fullpf_symmetry import projectors
from fullpf_projected import ProjectedPool
import slater_projected as new
spec=importlib.util.spec_from_file_location("baseline_slater_projected",sys.argv[1]);old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
for l1,l2 in [(2,1),(2,2)]:
    t,c,tp,r,_=chart_setup(l1,l2,22*l1*l2,'random_0005');t.pf_threads=3
    full=c.lift(tp);sec=c.quotient(projectors(t.g,r['target_momentum'],'none'))
    raw=old.SlaterSampler(t,sec,2026,32,124)
    x,logs,_=raw.draw(full,2048,6,1);pool=ProjectedPool(sec,x,logs)
    results=[]
    for m in (old,new):
        m.evaluate(t,full,sec,pool.occ[:4],pool.logs[:4],4.,True,8192,c)
        start=time.perf_counter();e,z,j=m.evaluate(t,full,sec,pool.occ,pool.logs,4.,True,8192,c);elapsed=time.perf_counter()-start
        results.append((e,z,j));print(json.dumps(dict(Ns=t.g.Ns,mode='gradient',images=len(sec.coeff),unique=len(e),kernel=m.__name__,seconds=elapsed)),flush=True)
    a,b=results
    print(json.dumps(dict(Ns=t.g.Ns,mode='gradient',E_diff=float(np.max(abs(a[0]-b[0]))),z_diff=float(np.max(abs(a[1]-b[1]))),j_diff=float(np.max(abs(a[2]-b[2]))))),flush=True)
    results=[]
    for m in (old,new):
        warm=m.SlaterSampler(t,sec,42,32,124);warm.draw(full,64,2,1)
        sampler=m.SlaterSampler(t,sec,2026,32,124);start=time.perf_counter()
        x,logs,stats=sampler.draw(full,2048,6,1);elapsed=time.perf_counter()-start;results.append((x,logs,stats))
        print(json.dumps(dict(Ns=t.g.Ns,mode='sampler',images=len(sec.coeff),kernel=m.__name__,seconds=elapsed,endpoint=hashlib.sha256(x.tobytes()).hexdigest(),**stats)),flush=True)
    a,b=results
    print(json.dumps(dict(Ns=t.g.Ns,mode='sampler',exact_paths=bool(np.array_equal(a[0],b[0])),log_diff=float(np.max(abs(a[1]-b[1]))))),flush=True)
