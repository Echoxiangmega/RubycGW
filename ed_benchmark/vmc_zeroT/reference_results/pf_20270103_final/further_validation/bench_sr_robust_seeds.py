"""Actual raw trial pools across seed types and physical V/shift, fixed-shift SR checks."""
import os,sys,time,json,argparse,hashlib,resource
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('output',type=Path)
p.add_argument('--cases',nargs='+',default=['144/8192/normal','288/8192/pf_dplus','288/8192/fulltarget','288/16384/normal'])
a=p.parse_args();sys.path.insert(0,str(a.repo.resolve()/'ed_benchmark'/'vmc_zeroT'))
import numpy as np
from types import SimpleNamespace
import run_unrestricted_vmc as r
from fullpf_periodic_projection import periodic_trial,lift
from fullpf_symmetry import projectors
from fullpf_projected import ProjectedPool,evaluate,sr_system
from run_fullpf_vap import sampler
from unrestricted_ansatz import sr_direction
from threadpoolctl import threadpool_limits
out=[]
for case in a.cases:
    ns,n,seed=case.split('/');ns,n=int(ns),int(n)
    l1,l2={144:(2,1),288:(2,2)}[ns]
    cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',pf_threads=3,random_kind='mixed')
    geom,nf=r.geometry(cfg);t=r.make_trial(geom,nf,cfg);chart=periodic_trial(t,cfg);rng=np.random.default_rng(41)
    target=None
    if seed=='fulltarget':
        from slater_sector_seeds import pf_plan,roster
        from momentum_stratified_seeds import initialize
        from periodic72_ansatz import branch_rng_seed
        for i in range(len(roster(geom,True,nf))):
            label=f'random_{i:04d}';plan=pf_plan(geom,label,True,nf)
            if not plan['compatible_periodic72']:break
        else:raise ValueError('No incompatible gauge-aware random seed')
        theta,diagnostics=initialize(t,plan,.09,.5,branch_rng_seed(2026,label),periodic=None,irrep_trials=0)
        theta[-2*t.nb:]=rng.normal(0,.03,2*t.nb)
        theta[2*t.norb:2*t.norb+t.nj]=rng.normal(0,.04,t.nj)
        chart=None;target=dict(label=label,q=plan['target_momentum'],point=plan['target_point'],background=plan['background'])
    else:
        tp=chart.initialize(seed,.09,.01,2026);tp[-2*chart.nb:]=rng.normal(0,.03,2*chart.nb);tp[2*chart.norb:2*chart.norb+chart.nj]=rng.normal(0,.04,chart.nj)
        theta=lift(t,chart,tp)
    sec=projectors(geom,'off','none')
    opts=SimpleNamespace(seed=341,chains=32,micro=120,samples=n,batch=64,max_mib=8192,probes=0,full_from=0,thin=1,burn=6,global_probability=.05,balanced_probability=0.,raw_burn=0,correction_span=1)
    occ,logs,stats=sampler(t,sec,opts,2).draw(theta,n,6,1);pool=ProjectedPool(sec,occ,logs)
    el,z,j=evaluate(t,theta,sec,pool.occ,pool.logs,4.,True,64,8192,restriction=chart)
    with threadpool_limits(limits=3,user_api='blas'):
        design,_,_=sr_system(t if chart is None else chart,sec,pool.weights,el,z,j,8192)
    del z,j
    # In raw identity sector the diagonal V term is exactly the number
    # of occupied intratriangle pairs for each configuration.
    counts=np.array([np.sum((v:=np.bincount(x//3,minlength=ns//3))*(v-1))/2 for x in pool.occ])
    for V,shift in ((2.,.1),(4.5,.02)):
        local=el+(V-4.)*counts
        force=2*np.sqrt(pool.weights)*(local-pool.weights@local);f=np.r_[force.real,force.imag]
        gradient=design.T@f
        modes=('base','new') if shift==.1 else ('new','base');vec={}
        for mode in modes:
            st=time.perf_counter();cpu=time.process_time()
            with threadpool_limits(limits=3,user_api='blas'):
                d,info=sr_direction(design,gradient,shift,tol=1.e-6,maxiter=100,solver='auto',dual_max_rows=2048,
                    sample_force=f,precondition_rank=64,parameter_row_rank=64 if mode=='base' else 256,
                    mixed_until=0 if mode=='base' else 200,mixed_dual=mode=='new',mixed_max_mib=8192)
            elapsed=time.perf_counter()-st;cost=time.process_time()-cpu
            residual=float(np.linalg.norm(design.T@(design@d)+shift*d-gradient)/max(1e-30,np.linalg.norm(gradient)))
            vec[mode]=d
            assert residual<=1.002e-6 and info['sr_shift_effective']==shift,(case,V,shift,mode,residual,info)
            row=dict(case=case,Ns=ns,Nf=nf,samples=n,seed=seed,target=target,unique=len(pool.occ),V=V,shift=shift,
                mode=mode,wall=elapsed,cpu=cost,residual=residual,energy=float(pool.weights@local.real),
                pool_sha=hashlib.sha256(pool.occ.tobytes()).hexdigest(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**info)
            out.append(row);print(row,flush=True)
        for row in out[-2:]:row['direction_diff_norm']=float(np.linalg.norm(vec['base']-vec['new']))
        a.output.write_text(json.dumps(out,default=lambda v:v.item(),indent=2))
    del design,el
