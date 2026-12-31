"""Exact all-channel triangle Gram mirror and one-hop reuse: matched replay."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare
from fullpf_projected_sampler import ProjectedSampler
from fullpf_projected_correlations import plans,_corr_kernel
from fullpf_symmetry import projectors
from fullpf_kernels import parameters
from unrestricted_observables import OrderAccumulator
from fullpf_order import layout

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sources',type=Path,nargs='+')
    p.add_argument('--samples',type=int,default=64);p.add_argument('--chains',type=int,default=8)
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--modes',nargs='+',default=['raw','projected','joint'])
    p.add_argument('--embedded-projectors',nargs='*',default=[],help='Explicit supported momentum:point for each raw Slater fixture')
    a=p.parse_args();rows=[];embedded_index=0
    for path in a.sources:
        rep=json.loads((path/'summary.json').read_text());c=source(dict(run_dir=str(path),V=rep['V'],E_per_site=rep['E_per_site']))
        t,theta,physical,desc=prepare(c,1)
        if c['ansatz']=='slater':
            from slater_correlations import embedded
            from fullpf_periodic_projection import periodic_trial,restrict,quotient
            if embedded_index>=len(a.embedded_projectors):raise ValueError('Specify actual supported projector')
            mom,point=a.embedded_projectors[embedded_index].split(':');embedded_index+=1
            t,theta=embedded(t,theta);t.pf_threads=1
            physical=projectors(t.g,mom,point);desc=physical.description()
            try:
                cfg=json.loads((path/'config.json').read_text())
                chart=periodic_trial(t,dict(cfg,ansatz='pfaffian',trial_kind='fullpf_only'))
                restrict(t,chart,theta);physical=quotient(chart,physical)
            except ValueError:pass
        for mode in a.modes:
            sec=projectors(t.g,'off','none') if mode=='raw' else physical
            x,logs,_=ProjectedSampler(t,sec,20261231,a.chains,124,False,.01,.4,0,1).draw(theta,a.samples,12,1)
            # Keep every visit for joint measurement to avoid changing pair origins.
            if mode!='joint':
                _,first,ids,count=np.unique(x,axis=0,return_index=True,return_inverse=True,return_counts=True)
                if np.array_equal(logs,logs[first][ids.reshape(-1)]):x,logs,w=x[first],logs[first],count/len(x)
                else:w=np.full(len(x),1./len(x))
            else:w=np.full(len(x),1./len(x))
            prep=t.prepare(theta);s=parameters(prep);sites,op,anchors,_=plans(t,OrderAccumulator(t,w),sec.q is not None)
            edges=np.asarray([(e.i,e.j) for e in t.g.edges],np.int64)
            args=(s,x,logs,sec.inverse,sec.coeff,sec.real,prep.jconstant,sites,op,anchors,edges,w,0,np.zeros(len(x)))
            if mode=='joint':
                bonds,dr,_=layout(t.g,'ab');origins=np.random.default_rng(3137).integers(t.g.num_cells,size=(len(x),1))
            def run(cache,mirror):
                if mode=='joint':
                    spatial=np.zeros((t.g.Ns,t.g.Ns),complex)
                    pair=np.zeros((bonds.shape[0],bonds.shape[1],bonds.shape[1]),complex)
                    rho=np.zeros((bonds.shape[0],6,6),complex)
                    order=(origins,bonds,dr,spatial,pair,rho)
                else:order=None
                res=_corr_kernel(*args,order,None,False,getattr(sec,'gauge_mask',None),cache,mirror)
                return (*res,*order[-3:]) if order is not None else res
            ref=run(False,False);fast=run(True,True)
            errors=[]
            for z,q in zip(ref,fast):
                np.testing.assert_allclose(z,q,rtol=1.e-9,atol=1.e-10)
                errors.append(float(np.max(abs(z-q),initial=0.)))
            times={0:[],1:[]};cpus={0:[],1:[]}
            for rep in range(a.repeats):
                for k in (0,1) if rep%2==0 else (1,0):
                    st,pc=time.perf_counter(),time.thread_time();run(bool(k),bool(k))
                    times[k].append(time.perf_counter()-st);cpus[k].append(time.thread_time()-pc)
            row=dict(seed=c['seed'],Ns=t.g.Ns,Nf=t.nf,mode=mode,samples=a.samples,unique=len(x),
                physical=sec.description(),source_ansatz=c["ansatz"],full_physical=desc,images=len(sec.coeff),anchors=len(anchors),errors=errors,
                input_sha=hashlib.sha256(x.tobytes()).hexdigest(),wall=times,cpu=cpus,
                cpu_speedup=float(np.median(cpus[0])/np.median(cpus[1])))
            print(json.dumps(row),flush=True);rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
