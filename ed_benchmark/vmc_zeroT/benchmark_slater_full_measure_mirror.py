#!/usr/bin/env python3
"""Whole standalone Slater order measurement on a matched raw pool."""
import argparse,json,time
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare,read
from slater_projected import SlaterSampler
from fullpf_symmetry import projectors
import slater_correlations_native as native
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--samples',type=int,default=1024);p.add_argument('--threads',type=int,default=2);p.add_argument('--chains',type=int,default=32)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);r=read(a.source/'summary.json');c=source(dict(run_dir=str(a.source),V=r['V'],E_per_site=r['E_per_site']))
 t,theta,_,_=prepare(c,a.threads);sec=projectors(t.g,'off','none')
 start,cpu=time.perf_counter(),time.process_time();x,logs,info=SlaterSampler(t,sec,9923,a.chains,124,raw_burn=64).draw(theta,a.samples,32,2)
 sampling_wall,sampling_cpu=time.perf_counter()-start,time.process_time()-cpu
 fun=native._corr;result={}
 def kernel(*args,**kwargs):return fun(*args,False,**kwargs)
 try:
    # Warm both compiled kernel pathways on the same small pool; then
    # restore exact original complete output calculations and plotting.
    (a.output/'warm_old').mkdir(exist_ok=True);(a.output/'warm_new').mkdir(exist_ok=True)
    native._corr=kernel;native.measure_native(t,theta,x[:a.chains],logs[:a.chains],sec,a.output/'warm_old',a.chains)
    native._corr=fun;native.measure_native(t,theta,x[:a.chains],logs[:a.chains],sec,a.output/'warm_new',a.chains)
    for tag,method in [('old',kernel),('new',fun)]:
        native._corr=method;dest=a.output/tag;dest.mkdir(exist_ok=True)
        st,ct=time.perf_counter(),time.process_time()
        d=native.measure_native(t,theta,x,logs,sec,dest,a.chains)
        result[tag]=dict(cpu=time.process_time()-ct,wall=time.perf_counter()-st,report=d)
 finally:native._corr=fun
 errors={}
 for name in ('correlations.npz','pseudospin_co_correlations.npz'):
    with np.load(a.output/'old'/name,allow_pickle=False) as z,np.load(a.output/'new'/name,allow_pickle=False) as y:
        assert set(z)==set(y)
        for k in z:
            if not np.issubdtype(z[k].dtype,np.number):continue
            np.testing.assert_allclose(z[k],y[k],atol=1e-10,rtol=1e-9,equal_nan=True)
            errors[f'{name}:{k}']=float(np.nanmax(abs(z[k]-y[k]))) if z[k].size else 0.
 data=dict(Ns=t.g.Ns,Nf=t.nf,samples=a.samples,threads=a.threads,chains=a.chains,sampling_cpu=sampling_cpu,sampling_wall=sampling_wall,
    old_measurement_cpu=result['old']['cpu'],new_measurement_cpu=result['new']['cpu'],old_measurement_wall=result['old']['wall'],new_measurement_wall=result['new']['wall'],
    measurement_CPU_speedup=result['old']['cpu']/result['new']['cpu'],including_sample_CPU_speedup=(sampling_cpu+result['old']['cpu'])/(sampling_cpu+result['new']['cpu']),
    numeric_errors=errors,note='Raw full order measurement including standard output, not VAP training')
 (a.output/'benchmark.json').write_text(json.dumps(data,indent=2)+'\n');print(json.dumps(data,indent=2),flush=True)
if __name__=='__main__':main()
