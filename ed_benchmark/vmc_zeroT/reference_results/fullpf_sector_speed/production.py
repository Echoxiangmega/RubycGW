"""One warm, full-image SR update at the large production sample count."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import time
import json
import numpy as np
import run_fullpf_vap as vap
from fullpf_periodic_projection import periodic_trial,restrict,quotient


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('raw',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--compare',type=Path)
    ap.add_argument('--seed',type=int,default=111751)
    ap.add_argument('--samples',type=int,default=8192)
    ap.add_argument('--threads',type=int,default=3)
    ap.add_argument('--scratch',type=Path)
    a=ap.parse_args()
    t,theta,cfg,sha=vap.read_start(a.raw,a.threads)
    momentum,point={144:('0,1/2','lg_A1'),216:('0,0','lg_E1'),
                    288:('5/6,1/3','lg_A1')}[t.g.Ns]
    physical=vap.projectors(t.g,momentum,point)
    p=periodic_trial(t,cfg) if cfg.get('restricted_periodic72') else None
    th=restrict(t,p,theta) if p is not None else theta
    sector=quotient(p,physical) if p is not None else physical
    t.global_probability=.01
    t.balanced_probability=.4
    t.global_filter=t.local_filter=False
    options=SimpleNamespace(chains=32,seed=a.seed,micro=55,raw_burn=64,
        thin=2,global_probability=.01,balanced_probability=.4,correction_span=1,
        probes=0,full_from=0,batch=64,max_mib=4096,sr_scratch_dir=a.scratch,
        samples=32,shift=.05,cg_tol=1.e-6,cg_maxiter=100,dual_rows=2048,
        lr=.01,max_norm=.25,radius=.1,max_backtracks=5,min_ess=.6,control='energy',
        sr_blas_threads=a.threads,sr_precondition_rank=64)
    print('warm-up',t.g.Ns,theta.size,th.size,len(sector.coeff),flush=True)
    vap.step(t,th.copy(),vap.sampler(t,sector,options,133),cfg['V'],options,2,1,restriction=p)
    options.samples=a.samples
    chain=vap.sampler(t,sector,options,0)
    print('sampling',options.samples,'samples',flush=True)
    start=time.process_time()
    clock=time.perf_counter()
    th,stats=vap.step(t,th,chain,cfg['V'],options,48,1,restriction=p)
    result=dict(cpu_s=time.process_time()-start,wall_s=time.perf_counter()-clock,
                Ns=t.g.Ns,Nf=t.nf,momentum=momentum,point=point,restricted=p is not None,raw_sha=sha,
                chains=options.chains,micro=options.micro,thin=options.thin,seed=options.seed,
                threads=a.threads,images=len(sector.coeff),physical_images=len(physical.coeff),
                nparam=len(th),**stats)
    rng=np.asarray(json.dumps(chain.rng.bit_generator.state))
    if a.compare:
        with np.load(a.compare.with_suffix('.npz')) as ref:
            np.testing.assert_array_equal(rng,ref['rng'])
            np.testing.assert_array_equal(chain.occ,ref['occ'])
            result['max_theta_error']=float(np.max(abs(th-ref['theta'])))
            np.testing.assert_allclose(th,ref['theta'],atol=1e-9,rtol=1e-10)
        old=json.loads(a.compare.with_suffix('.json').read_text())
        for k in ('raw_sha','seed','images','unique','backtracks','accepted','moved'):
            assert result[k]==old[k],(k,result[k],old[k])
        for k in ('E_per_site','reweighted_E_per_site','ess_fraction'):
            np.testing.assert_allclose(result[k],old[k],atol=1e-9,rtol=1e-10)
    np.savez(a.output.with_suffix('.npz'),theta=th,occ=chain.occ,rng=rng)
    msg=json.dumps(result,indent=2,default=lambda x:x.item())
    a.output.with_suffix('.json').write_text(msg+'\n')
    print(msg,flush=True)


if __name__=='__main__':
    main()
