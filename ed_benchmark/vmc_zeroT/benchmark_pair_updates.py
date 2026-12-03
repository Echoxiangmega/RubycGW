#!/usr/bin/env python3
"""Equal-sample full/cached pair measurements, with cold JIT excluded."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np

import run_unrestricted_vmc as runner
from unrestricted_ansatz import FullSpaceTrial,Metropolis
from unrestricted_observables import pair_matrices_samples


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--L1',type=int,default=2,help='72-site repeats')
    parser.add_argument('--L2',type=int,default=2,help='72-site repeats')
    parser.add_argument('--samples',type=int,default=1024)
    parser.add_argument('--origins',type=int,default=4)
    parser.add_argument('--chains',type=int,default=16)
    parser.add_argument('--chunk',type=int,default=32)
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--run-dir',type=Path,help='Optional saved worker with config.json and final_params.npz')
    parser.add_argument('--backend',choices=['auto','numpy','numba'],default='auto')
    parser.add_argument('--ansatz',choices=['pfaffian','slater'],default='pfaffian')
    parser.add_argument('--backflow',choices=['bond','none'],default='bond')
    parser.add_argument('--output',type=Path)
    a=parser.parse_args()
    if min(a.L1,a.L2,a.samples,a.origins,a.chains,a.chunk,a.repeats)<1 or a.samples%a.chains:
        raise ValueError('Positive dimensions/counts required; samples must be a multiple of chains')
    rng=np.random.default_rng(371)
    if a.run_dir:
        config=json.loads((a.run_dir/'config.json').read_text());config['kernel_backend']=a.backend
        g,nf=runner.geometry(config);trial=runner.make_trial(g,nf,config)
        with np.load(a.run_dir/'final_params.npz',allow_pickle=False) as z:theta=z['theta'].copy()
    else:
        config=dict(geometry='ring3',L1=2*a.L1,L2=2*a.L2,t=1.,t1=-.5,t2=.5,filling='1/4',nf=None)
        g,nf=runner.geometry(config)
        trial=FullSpaceTrial(g,nf,a.ansatz,a.backflow=='bond',kernel_backend=a.backend)
        matrix,_,_=trial.unpack(trial.initialize('random_pair' if a.ansatz=='pfaffian' else 'random',jitter=.04))
        theta=trial.pack(matrix,rng.normal(size=trial.nj)*.02,
            (rng.normal(size=trial.nb)+1j*rng.normal(size=trial.nb))*.015)
    trial.amplitude_kernel='cached'
    print(f'[benchmark] Ns={g.Ns}, Nf={nf}, {a.samples} states, {a.origins} origins, backend={trial.kernel_backend}',flush=True)
    occ,_=Metropolis(trial,theta,421,a.chains).draw(theta,a.samples,16,2)
    origins=np.linspace(0,g.num_cells-1,min(a.origins,g.num_cells),dtype=int)
    centers=g.positions.reshape(-1,6,2)[:,:3].mean(axis=1)
    shifts=np.array([g.B@np.array([i,j]) for i in range(-2,3) for j in range(-2,3)])
    pairs=[]
    for ci in origins:
        dist=np.linalg.norm(centers[None,:,:]-centers[ci]+shifts[:,None,:],axis=2).min(axis=0)
        pairs.append((int(ci),int(np.argmax(dist))))
    warmup=min(a.chunk,len(occ));warm_started=time.perf_counter()
    for kernel in ('cached','full'):pair_matrices_samples(trial,theta,occ[:warmup],pairs[:1],a.chunk,kernel=kernel)
    warm_seconds=time.perf_counter()-warm_started
    elapsed={'full':[],'cached':[]};results={};stats={}
    for repeat in range(a.repeats):
        for kernel in (('full','cached') if repeat%2==0 else ('cached','full')):
            data={};started=time.perf_counter()
            result=pair_matrices_samples(trial,theta,occ,pairs,a.chunk,kernel=kernel,stats=data)
            elapsed[kernel].append(time.perf_counter()-started);results[kernel]=result;stats[kernel]=data
            print(f'[benchmark] {kernel}: {elapsed[kernel][-1]:.3f}s, full fallbacks={data["pair_full_fallbacks"]}',flush=True)
    difference=abs(results['full']-results['cached'])
    np.testing.assert_allclose(results['cached'],results['full'],rtol=2e-8,atol=2e-8)
    report=dict(Ns=g.Ns,Nf=nf,ansatz=trial.ansatz,backflow_channels=trial.nb,samples=len(occ),
        cell_pairs=pairs,chunk=a.chunk,backend=trial.kernel_backend,repeats=a.repeats,
        blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),sampling_excluded=True,warmup_seconds=warm_seconds,
        times=elapsed,speedup=float(np.median(elapsed['full'])/np.median(elapsed['cached'])),
        maximum_absolute_error=float(difference.max()),rms_absolute_error=float(np.sqrt(np.mean(difference**2))),
        root_parameter_sha256=hashlib.sha256(theta.tobytes()).hexdigest(),
        sample_sha256=hashlib.sha256(occ.tobytes()).hexdigest(),stats=stats,
        source_sha256=runner.source_hashes(dict(config,measure_orders=True)))
    print(json.dumps(report,indent=2),flush=True)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
