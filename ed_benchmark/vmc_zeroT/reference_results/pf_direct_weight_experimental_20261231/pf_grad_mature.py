import os,json,time,hashlib
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from remeasure_vmc_competitors import source,prepare
from slater_correlations import embedded
from fullpf_symmetry import projectors
from run_fullpf_vap import sampler
from fullpf_projected import ProjectedPool,evaluate,sr_system
from fullpf_projected_sampler import _parts

def measure(fn):
    st,cp=time.perf_counter(),time.process_time()
    ret=fn();return ret,dict(wall=time.perf_counter()-st,cpu=time.process_time()-cp)
rows=[]
for seed,mom in [('lc_opposite','0,1/2'),('ps_co_even','gamma')]:
    path=Path('/tmp/slater_trained144_fast/V_4')/seed/'raw'
    report=json.loads((path/'summary.json').read_text())
    cand=source(dict(run_dir=str(path),V=4.,E_per_site=report['E_per_site']))
    sl,th,_,_=prepare(cand,3)
    pf,theta=embedded(sl,th);pf.fused_pf=True
    sec=projectors(pf.g,mom,'lg_A1',True)
    opts=SimpleNamespace(seed=2026,chains=32,micro=124,global_probability=.05,balanced_probability=.4,
                         raw_burn=8,correction_span=1)
    poolpath=Path('/tmp')/f'pf_grad_mature_{seed}.npz'
    if poolpath.exists():
        saved=np.load(poolpath);assert np.array_equal(saved['theta'],theta)
        x,logs=saved['occ'],saved['logs']
    else:
        x,logs,_=sampler(pf,sec,opts,2).draw(theta,512,8,1)
        np.savez(poolpath,theta=theta,occ=x,logs=logs)
    pool=ProjectedPool(sec,x,logs)
    coh=[]
    for lo in pool.logs:
        a,den,scale,norm=_parts(lo,sec.coeff,sec.real);coh.append(abs(den)/sum(abs(a)))
    args=(pf,theta,sec,pool.occ,pool.logs,4.)
    fn=lambda flag:evaluate(*args,grad=True,batch=64,direct_weight=flag)
    fn(False);fn(True)
    old=[];new=[]
    for k in range(3):
        if k%2==0:
            (e,z,j),a=measure(lambda:fn(False));(ee,zz,jj),b=measure(lambda:fn(True))
        else:
            (ee,zz,jj),b=measure(lambda:fn(True));(e,z,j),a=measure(lambda:fn(False))
        old.append(a);new.append(b)
    errors={name:float(np.max(abs(a-b)/np.maximum(1.,abs(a)))) for name,a,b in [('e',e,ee),('z',z,zz),('j',j,jj)]}
    _,g1,_=sr_system(pf,sec,pool.weights,e,z.copy(),j.copy(),8192)
    _,g2,_=sr_system(pf,sec,pool.weights,ee,zz.copy(),jj.copy(),8192)
    row=dict(seed=seed,q=mom,images=len(sec.coeff),samples=len(x),unique=len(pool.occ),
             source_parameter_sha256=cand['parameter_sha256'],source_E=report['E_per_site'],
             input_sha=hashlib.sha256(x.tobytes()).hexdigest(),
             exact_projected_E=float((pool.weights@e).real/pf.g.Ns),backflow_norm=float(np.linalg.norm(pf.unpack(theta)[-1])),
             coherence_min=min(coh),coherence_median=float(np.median(coh)),direct_guard_fraction=float(np.mean(np.asarray(coh)>=1.e-3)),
             old=old,new=new,errors=errors,gradient_rel=float(np.linalg.norm(g1-g2)/np.linalg.norm(g1)))
    assert max(errors.values())<1.e-9
    rows.append(row);print(json.dumps(row),flush=True)
    Path('/tmp/pf_grad_mature.json').write_text(json.dumps(rows,indent=2))
