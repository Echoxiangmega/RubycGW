"""Matched full exact competition LC kernel replay with/without reusable minors."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare
from fullpf_projected_sampler import ProjectedSampler
from fullpf_projected_correlations import plans,_corr_kernel
from fullpf_symmetry import projectors
from fullpf_kernels import parameters
from unrestricted_observables import OrderAccumulator
from fullpf_periodic_projection import periodic_trial,quotient,restrict

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('sources',nargs='+',type=Path);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--samples',type=int,default=64);ap.add_argument('--chains',type=int,default=8)
    ap.add_argument('--micro',type=int,default=124);ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--embedded-projectors',nargs='*',default=[],help='Explicit momentum:point for each raw Slater fixture in order')
    a=ap.parse_args();rows=[];embedded_index=0
    for path in a.sources:
        rep=json.loads((path/'summary.json').read_text());cfg=json.loads((path/'config.json').read_text())
        c=source(dict(run_dir=str(path),V=rep['V'],E_per_site=rep['E_per_site']))
        t,theta,sec,physical=prepare(c,1)
        if c['ansatz']=='slater':
            from slater_correlations import embedded
            t,theta=embedded(t,theta);t.pf_threads=1
            if embedded_index>=len(a.embedded_projectors):
                raise ValueError('Specify an actual supported projector for every embedded Slater fixture; no default Gamma')
            mom,point=a.embedded_projectors[embedded_index].split(':');embedded_index+=1
            physical=projectors(t.g,mom,point)
            p=periodic_trial(t,dict(cfg,ansatz='pfaffian',trial_kind='fullpf_only'))
            try:restrict(t,p,theta);sec=quotient(p,physical)
            except ValueError:sec=physical
            physical=physical.description()
        x,logs,_=ProjectedSampler(t,sec,2026,a.chains,a.micro,False,.01,.4,0,1).draw(theta,a.samples,12,1)
        prep=t.prepare(theta);s=parameters(prep)
        _,first,ids,count=np.unique(x,axis=0,return_index=True,return_inverse=True,return_counts=True)
        if np.array_equal(logs,logs[first][ids.reshape(-1)]):
            x,logs,weights=x[first],logs[first],count/len(x)
        else:weights=np.ones(len(x))/len(x)
        sites,op,anchors,_=plans(t,OrderAccumulator(t,weights),sec.q is not None)
        edges=np.empty((0,2),np.int64)
        args=(s,x,logs,sec.inverse,sec.coeff,sec.real,prep.jconstant,sites,op,anchors,edges,weights,0,np.zeros(len(x)),None,None,True,getattr(sec,'gauge_mask',None))
        run=lambda reuse:_corr_kernel(*args,reuse)
        old,new=run(False),run(True)
        errors=[]
        for z,w in zip(old,new):
            np.testing.assert_allclose(z,w,rtol=1.e-9,atol=1.e-10)
            errors.append(float(np.max(abs(z-w),initial=0.)))
        times={0:[],1:[]};cpu={0:[],1:[]}
        for rep in range(a.repeats):
            for reuse in (False,True) if rep%2==0 else (True,False):
                start,proc=time.perf_counter(),time.thread_time();run(reuse)
                times[int(reuse)].append(time.perf_counter()-start);cpu[int(reuse)].append(time.thread_time()-proc)
        row=dict(Ns=t.g.Ns,Nf=t.nf,seed=c['seed'],samples=a.samples,unique=len(x),images=len(sec.coeff),
                 anchors=len(anchors),physical=physical,input_sha=hashlib.sha256(x.tobytes()).hexdigest(),errors=errors,
                 times=times,cpu=cpu,speedup=float(np.median(times[0])/np.median(times[1])),
                 cpu_speedup=float(np.median(cpu[0])/np.median(cpu[1])))
        print(json.dumps(row),flush=True);rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':main()
