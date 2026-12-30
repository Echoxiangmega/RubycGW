#!/usr/bin/env python3
"""Replay RNG and time same roots against a previous Slater module.
Extract baseline: git show d1aa45d:ed_benchmark/vmc_zeroT/slater_projected.py > /tmp/old_slater.py
"""
import argparse,importlib.util,sys,time
import numpy as np
from test_slater_periodic_chart import chart_setup
from fullpf_symmetry import projectors
from slater_projected import SlaterSampler,evaluate
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('baseline');p.add_argument('--samples',type=int,default=64);p.add_argument('--repeats',type=int,default=3);p.add_argument('--geometries',nargs='+',default=['1x1','2x1','2x2']);a=p.parse_args()
    spec=importlib.util.spec_from_file_location('old_slater',a.baseline)
    old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    for geom in a.geometries:
        l1,l2=map(int,geom.split("x"))
        t,c,tp,r,_=chart_setup(l1,l2,22*l1*l2,'random_0005');q=c.lift(tp);t.pf_threads=3
        for mom in ('off',r['target_momentum']):
            sec=c.quotient(projectors(t.g,mom,'none'))
            for bal,lf,gf in [(0.,False,False),(.4,True,True)]:
                def run(cls):return cls(t,sec,11,8,55,balanced_probability=bal,local_filter=lf,global_filter=gf).draw(q,a.samples,2,1)
                x,al,ast=run(old.SlaterSampler);y,bl,bst=run(SlaterSampler)
                np.testing.assert_array_equal(x,y);np.testing.assert_allclose(np.exp(al-bl),1.,rtol=1e-8,atol=1e-8)
                assert ast==bst,(ast,bst)
            a1=old.evaluate(t,q,sec,x,al,4.,True,chart=c);a2=evaluate(t,q,sec,x,al,4.,True,chart=c)
            for u,v in zip(a1,a2):np.testing.assert_allclose(u,v,rtol=1e-8,atol=1e-8)
            ts=[[],[]];te=[[],[]]
            for repeat in range(a.repeats):
                for i in (range(2) if repeat%2==0 else (1,0)):
                    cls,fn=[(old.SlaterSampler,old.evaluate),(SlaterSampler,evaluate)][i]
                    st=time.perf_counter();run(cls);ts[i].append(time.perf_counter()-st)
                    st=time.perf_counter();fn(t,q,sec,x,al,4.,True,chart=c);te[i].append(time.perf_counter()-st)
            print(t.g.Ns,mom,'same replay',len(sec.coeff),'sampling',[np.median(x) for x in ts],
                'gradient',[np.median(x) for x in te],'maxerr',max(np.max(abs(u-v)) for u,v in zip(a1,a2)),flush=True)
if __name__=='__main__':main()
