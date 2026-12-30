"""Alternating single-thread CPU time on identical healthy Slater roots."""
import time,json,sys,importlib.util
import numpy as np
from test_slater_periodic_chart import chart_setup
from slater_projected import _matrix,_filled
from fullpf_kernels import parameters
import slater_projected as new
spec=importlib.util.spec_from_file_location("baseline_slater_projected",sys.argv[1]);old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
for l1,l2 in [(1,1),(2,1),(2,2)]:
 t,c,tp,r,x=chart_setup(l1,l2,22*l1*l2,'random_0005')
 s=parameters(t.prepare(c.lift(tp)))
 mats=[_matrix(s,u,_filled(t.g.Ns,u)) for u in x]
 for m in (old,new):m._checked(mats[0])
 for rep in range(5):
  for m in ((old,new) if rep%2==0 else (new,old)):
   st=time.thread_time();last=None
   for i in range(20):
    for a in mats:last=m._checked(a)
   elapsed=time.thread_time()-st
   print(json.dumps(dict(Ns=t.g.Ns,repeat=rep,module=m.__name__,ms_per_root=elapsed/20/len(mats)*1000)),flush=True)
 for a in mats:
  x,ok=old._checked(a);y,ok2=new._checked(a);np.testing.assert_array_equal(x,y);assert ok==ok2
