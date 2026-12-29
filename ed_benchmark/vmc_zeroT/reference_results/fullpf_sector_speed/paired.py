"""Alternate warm VMC workers on the same CPU. Invoke without PYTHONPATH."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import numpy as np


def order_evaluator(t,theta,sec,x,logs,seed,with_pairs):
    from fullpf_kernels import parameters
    from fullpf_projected_correlations import OrderAccumulator,plans,_corr_kernel
    from fullpf_projected_order import ProjectedObservables
    import fullpf_projected_correlations as corr
    from fullpf_order import layout
    import fullpf_order as order
    prep=t.prepare(theta)
    s=parameters(prep)
    acc=OrderAccumulator(t,np.ones(len(x))/len(x))
    sites,ops,anchors,_=plans(t,acc,True)
    edges=np.asarray([(e.i,e.j) for e in t.g.edges],np.int64)
    chains=16
    offsets=np.zeros(len(x))
    projection=ProjectedObservables(sec,logs,chains,seed+2)
    bonds,dr,_=layout(t.g,'ab')
    rng=np.random.default_rng(seed+1)
    ids=np.array([rng.choice(t.g.num_cells,1,replace=False) for _ in x])
    shared=hasattr(corr,'_chain_correlations')

    def measure():
        joint=order.JointOrder(t,x,chains,1,seed+1,'ab') if shared and with_pairs else None
        results=[]
        for i in range(chains):
            rows=x[i::chains].copy()
            amp=logs[i::chains].copy()
            u=offsets[i::chains].copy()
            if shared:
                buffers=joint.buffers(i) if joint is not None else None
                values=corr._chain_correlations(s,rows,amp,sec,prep.jconstant,
                    sites,ops,anchors,edges,0,u,buffers)
            else:
                values=_corr_kernel(s,rows,amp,sec.inverse,sec.coeff,sec.real,prep.jconstant,
                    sites,ops,anchors,edges,np.full(len(rows),1./len(rows)),0,u)
            results.extend(values)
        if joint is not None:
            joint.finish()
            results.extend((joint.pair,joint.rho,joint.inputs[-1]))
        elif with_pairs:
            spatial=np.zeros((chains,t.g.Ns,t.g.Ns),complex)
            arrays=[projection.accumulate(i,prep.jconstant,s,x[i::chains].copy(),
                  ids[i::chains].copy(),bonds,dr,spatial[i],None) for i in range(chains)]
            pair,rho=map(np.stack,zip(*arrays))
            results.extend((pair,rho,spatial))
        return results

    return measure


def worker():
    import run_fullpf_vap as v
    from fullpf_periodic_projection import periodic_trial,restrict,quotient,release_perturbation
    from fullpf_projected_sampler import ProjectedSampler

    for line in sys.stdin:
        cmd=json.loads(line)
        if 'raw' in cmd:
            t,theta,cfg,sha=v.read_start(Path(cmd['raw']),1)
            t.global_probability=.01
            t.balanced_probability=.4
            t.global_filter=t.local_filter=False
            period=periodic_trial(t,cfg)
            print(json.dumps(dict(sha=sha,ns=t.g.Ns,nf=t.nf)),flush=True)
            continue
        mode=cmd['mode']
        seed=cmd['seed']
        n=cmd['n']
        if cmd['first']:
            momentum,pt,tr=cmd['momentum'],cmd['point'],cmd['tr']
            physical=v.projectors(t.g,momentum,pt,tr)
            p=period if cmd['tie'] else None
            sec=quotient(p,physical) if p else physical
            options=SimpleNamespace(chains=16,seed=seed,micro=cmd['micro'],raw_burn=16,
                thin=2,global_probability=.01,balanced_probability=.4,correction_span=cmd['span'],
                probes=0,full_from=0,batch=64,max_mib=3072,sr_scratch_dir=None,
                samples=16,shift=.05,cg_tol=1.e-6,cg_maxiter=100,dual_rows=2048,
                lr=.01,max_norm=.25,radius=.1,max_backtracks=5,min_ess=.6,control='energy')
            if mode=='sr':
                th=restrict(t,p,theta) if p else release_perturbation(t,period,theta,.005,1122)[0]
                v.step(t,th.copy(),v.sampler(t,sec,options,133),cfg['V'],options,2,1,restriction=p)
                options.samples=n
                chain=v.sampler(t,sec,options,0)
            elif mode=='draw':
                def make(rng):
                    return ProjectedSampler(t,sec,rng,16,options.micro,False,.01,.4,0,options.correction_span)
                make(901).draw(theta,16,1,1)
                chain=make(seed)
            elif mode=='order':
                chain=v.sampler(t,sec,options,0)
                x,logs,stats=chain.draw(theta,n,12,2)
                measure=order_evaluator(t,theta,sec,x,logs,seed,cmd['case']=='pairs')
                measure()
            else:
                raise ValueError(mode)
        k=cmd['k']
        start=time.process_time()
        wall=time.perf_counter()
        if mode=='draw':
            x,logs,stats=chain.draw(theta,n,12,2)
        elif mode=='order':
            values=measure()
        else:
            th,stats=v.step(t,th,chain,cfg['V'],options,16 if k==0 else 6,k+1,restriction=p)
            x=chain.occ
        row=dict(cpu=time.process_time()-start,wall=time.perf_counter()-wall,images=len(sec.coeff),sha=sha)
        row['occ']=hashlib.sha256(x.tobytes()).hexdigest()
        row['rng']=hashlib.sha256(json.dumps(chain.rng.bit_generator.state).encode()).hexdigest()
        if mode in ('draw','order'):
            if mode=='order':
                np.save(Path(cmd['file']),np.concatenate([r.ravel() for r in values]))
                row['max_tensor_error']=0.
            row['logs']=hashlib.sha256(logs.tobytes()).hexdigest()
            row.update(stats)
        else:
            row.update({k:stats[k] for k in ['E_per_site','reweighted_E_per_site','unique','moved',
                'accepted','backtracks','ess_fraction','sampling_seconds','energy_gradient_seconds',
                'sr_seconds','control_seconds']})
            np.save(Path(cmd['file']),th)
            row['max_theta_error']=0.
        print(json.dumps(row,default=lambda x:x.item()),flush=True)


def ask(proc,cmd):
    proc.stdin.write(json.dumps(cmd)+'\n')
    proc.stdin.flush()
    line=proc.stdout.readline()
    if not line:
        raise RuntimeError('Worker stopped, inspect stderr')
    return json.loads(line)


def run(a):
    import tempfile
    mode=a.mode
    seed=381776 if mode=='draw' else 111751
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
             BLIS_NUM_THREADS='1')
    specs=[]
    for spec in a.trees:
        name,folder=spec.split('=',1)
        path=Path(folder).resolve()
        if not (path/'run_fullpf_vap.py').is_file():
            raise ValueError(path)
        specs.append((name,path))
    procs={}
    with tempfile.TemporaryDirectory() as scratch,a.output.open('x',newline='') as f:
        writer=None
        try:
            for name,path in specs:
                cache=a.cache/name
                cache.mkdir(exist_ok=True,parents=True)
                proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker'],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,
                    env=dict(env,PYTHONPATH=str(path),NUMBA_CACHE_DIR=str(cache.resolve())))
                procs[name]=proc
                if a.cpu is not None:
                    os.sched_setaffinity(proc.pid,{a.cpu})
            for raw in a.raw:
                loaded=[ask(p,dict(raw=str(raw.resolve()))) for p in procs.values()]
                assert all(x==loaded[0] for x in loaded)
                ns=loaded[0]['ns']
                samples=a.samples or (256 if ns==144 else 128)
                q,pt=('0,1/2','lg_A1') if ns==144 else ('gamma','lg_E1')
                if mode=='sr':
                    cases=[('raw','off','none',False,True,55,1),('complex',q,pt,False,True,55,1),
                           ('tr',q,pt,True,True,55,1),('release',q,pt,False,False,55,1)]
                elif mode=='order':
                    cases=[('correlations',q,pt,False,True,55,1),('pairs',q,pt,False,True,55,1)]
                else:
                    cases=[('raw55','off','none',False,True,55,1),('raw124','off','none',False,True,124,1),
                           ('raw8','off','none',False,True,8,2),('translation','gamma','none',False,True,55,1),
                           ('point','gamma','lg_A1',False,True,55,1)]
                for label,q,point,tr,tie,micro,span in cases:
                    if a.only and label not in a.only:continue
                    print(ns,label,flush=True)
                    totals=np.zeros(len(procs))
                    for k in range(a.steps):
                        result={}
                        order=list(procs)
                        if k%2:order.reverse()
                        for name in order:
                            msg=dict(mode=mode,seed=seed,k=k,first=k==0,n=samples,
                                    momentum=q,point=point,tr=tr,tie=tie,micro=micro,span=span,
                                    file=str(Path(scratch)/(name+'.npy')),case=label)
                            result[name]=ask(procs[name],msg)
                        ref=result[specs[0][0]]
                        if mode in ('sr','order'):
                            ref_th=np.load(Path(scratch)/(specs[0][0]+'.npy'))
                        for name,row in result.items():
                            for key in ['occ','rng','images','sha','moved','accepted','backtracks','unique',
                                        'logs','raw_hops','acceptance','inner_acceptance','proposed_nodes']:
                                assert ref.get(key)==row.get(key),(label,k,key,name)
                            for key in ['E_per_site','reweighted_E_per_site','ess_fraction']:
                                if ref.get(key) is not None or row.get(key) is not None:
                                    np.testing.assert_allclose(ref[key],row[key],atol=1e-9,rtol=1e-10)
                            if mode in ('sr','order'):
                                candidate=np.load(Path(scratch)/(name+'.npy'))
                                np.testing.assert_allclose(candidate,ref_th,atol=1e-9,rtol=1e-10)
                                row['max_theta_error' if mode=='sr' else 'max_tensor_error']=float(np.max(abs(candidate-ref_th)))
                            data=dict(version=name,ns=ns,nf=loaded[0]['nf'],case=label,q=q,point=point,
                                      tr=tr,restricted=tie,samples=samples,seed=seed,micro=micro,span=span,
                                      step=k+1,**row)
                            if writer is None:
                                writer=csv.DictWriter(f,fieldnames=list(data),lineterminator='\n')
                                writer.writeheader()
                            writer.writerow(data)
                        dt=np.array([result[n]['cpu'] for n in procs])
                        print('  ',k+1,dt.round(3),flush=True)
                        totals+=dt
                        f.flush()
                    print('total',ns,label,totals.round(3),(totals[0]/totals).round(3),flush=True)
        finally:
            for proc in procs.values():
                proc.stdin.close()
                proc.wait()


if __name__=='__main__':
    if '--worker' in sys.argv:
        worker()
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--trees',nargs='+',required=True,help='name=path/to/vmc_zeroT, baseline first')
        parser.add_argument('--raw',type=Path,nargs='+',required=True)
        parser.add_argument('--output',type=Path,required=True)
        parser.add_argument('--cache',type=Path,required=True)
        parser.add_argument('--mode',choices=('draw','sr','order'),required=True)
        parser.add_argument('--only',nargs='+')
        parser.add_argument('--samples',type=int)
        parser.add_argument('--steps',type=int,default=3)
        parser.add_argument('--cpu',type=int)
        run(parser.parse_args())
