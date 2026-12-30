#!/usr/bin/env python3
"""Alternate previous and current determinant kernels on the same state,
RNG, chart, physical sector, and sampled budget; exclude JIT warm-up."""
import argparse,importlib.util,sys,time,gc,json,hashlib
import numpy as np
import run_slater_symmetry_vscan as driver
from test_slater_periodic_chart import chart_setup
from fullpf_symmetry import projectors
import slater_projected as new

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline');p.add_argument('--geom',default='2x2');p.add_argument('--samples',type=int,default=8192)
    p.add_argument('--chains',type=int,default=32);p.add_argument('--threads',type=int,default=3)
    p.add_argument('--micro',type=int,default=124);p.add_argument('--burn',type=int,default=6)
    p.add_argument('--seed',default='random_0005');p.add_argument('--modes',nargs='+',default=['raw_bloch','vap_bloch'])
    p.add_argument('--repeats',type=int,default=1);a=p.parse_args()
    spec=importlib.util.spec_from_file_location('old_slater',a.baseline)
    old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    l1,l2=map(int,a.geom.split('x'));t,c,tp,r,_=chart_setup(l1,l2,22*l1*l2,a.seed);t.pf_threads=a.threads
    q=c.lift(tp);opts=driver.parser().parse_args(['--chains',str(a.chains),'--threads',str(a.threads),
             '--sr-blas-threads',str(a.threads),'--micro',str(a.micro),'--burn',str(a.burn),'--raw-burn','0'])
    def use(mod):
        for k in ('SlaterSampler','evaluate','image_logs','image_energy_logs','screen'):
            setattr(driver,k,getattr(mod,k))
    for mode in a.modes:
        chart=c if mode.endswith('bloch') else None;theta=tp if chart is not None else q
        physical=projectors(t.g,'off' if mode.startswith('raw') else r['target_momentum'],'none')
        sec=physical if chart is None else chart.quotient(physical)
        for mod in (old,new):
            use(mod);c1=driver.chain(t,sec,opts,42,0)
            driver.step(t,theta.copy(),c1,4.,opts,a.chains*2,opts.lr,opts.shift,1,chart)
        for k in range(a.repeats):
            result={}
            for name,mod in ([('baseline',old),('optimized',new)] if k%2==0 else [('optimized',new),('baseline',old)]):
                use(mod);chain=driver.chain(t,sec,opts,2026+k,0);st=time.perf_counter()
                u,row=driver.step(t,theta.copy(),chain,4.,opts,a.samples,opts.lr,opts.shift,a.burn,chart)
                result[name]=(u.copy(),chain.occ.copy(),row)
                print(json.dumps(dict(version=name,repeat=k,Ns=t.g.Ns,Nf=t.nf,mode=mode,
                    images=len(sec.coeff),parameters=len(theta),chains=a.chains,threads=a.threads,micro=a.micro,
                    wall=time.perf_counter()-st,endpoint=hashlib.sha256(chain.occ.tobytes()).hexdigest(),**row),
                    default=lambda v:v.item()),flush=True)
                gc.collect()
            u,x,row=result['baseline'];v,y,second=result['optimized']
            np.testing.assert_array_equal(x,y);np.testing.assert_allclose(row['E_per_site'],second['E_per_site'],atol=1e-11,rtol=1e-11)
            print(json.dumps(dict(mode=mode,repeat=k,endpoint_exact=True,theta_max_difference=float(np.max(abs(u-v))),
                original_reweighted=row['reweighted_E_per_site'],optimized_reweighted=second['reweighted_E_per_site'],
                speedup=row['total_seconds']/second['total_seconds'])),flush=True)
if __name__=='__main__':main()
