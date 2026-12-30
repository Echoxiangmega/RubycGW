import argparse,os,json,hashlib,time
from pathlib import Path
from types import SimpleNamespace
os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import run_unrestricted_vmc as r
from fullpf_periodic_projection import periodic_trial,lift,quotient,release_perturbation
from fullpf_symmetry import projectors
from fullpf_projected import ProjectedPool,evaluate,image_energy_logs
from run_fullpf_vap import sampler
from fullpf_projected_sampler import image_logs

def run(fn):
    start,cpu=time.perf_counter(),time.process_time()
    result=fn()
    return result,dict(wall=time.perf_counter()-start,cpu=time.process_time()-cpu)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pool-dir',type=Path,required=True)
    p.add_argument('--sites',nargs='+',type=int,default=[72,144,288])
    p.add_argument('--phases',nargs='+',default=['raw','quotient','release'])
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--samples',type=int,default=128)
    p.add_argument('--reference',type=Path,default=None)
    a=p.parse_args()
    a.pool_dir.mkdir(exist_ok=True,parents=True)
    a.output.mkdir(exist_ok=True,parents=True)
    results=[]
    for ns in a.sites:
        l1,l2={72:(1,1),144:(2,1),288:(2,2)}[ns]
        cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',
            ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',
            kernel_backend='numba',pf_threads=a.threads,random_kind='mixed')
        g,nf=r.geometry(cfg);t=r.make_trial(g,nf,cfg);p=periodic_trial(t,cfg)
        rng=np.random.default_rng(41);tp=p.initialize('lc_opposite',.09,.01,2026)
        tp[-2*p.nb:]=rng.normal(0,.03,2*p.nb)
        tp[2*p.norb:2*p.norb+p.nj]=rng.normal(0,.04,p.nj)
        theta=lift(t,p,tp)
        mom={72:'K',144:'0,1/2',288:'K'}[ns];point='lg_A1' if ns==144 else 'lg_A2';tr=ns==144
        spatial=projectors(g,mom,point,tr)
        opts=SimpleNamespace(seed=341,chains=32,micro=55,global_probability=.05,
            balanced_probability=0.,raw_burn=0,correction_span=1)
        for phase in a.phases:
            chart=p if phase!='release' else None;th=theta if chart else release_perturbation(t,p,theta,.005,123)[0]
            sec=projectors(g,'off','none') if phase=='raw' else quotient(p,spatial) if chart else spatial
            file=a.pool_dir/f'{ns}_{phase}.npz'
            if file.exists():
                data=np.load(file);occ=data['occ'];logs=data['logs']
                assert np.array_equal(th,data['theta'])
            else:
                occ,logs,_=sampler(t,sec,opts,2).draw(th,a.samples,4,1)
                np.savez(file,occ=occ,logs=logs,theta=th)
            pool=ProjectedPool(sec,occ,logs)
            prep=t.prepare(th)
            args=(t,th,sec,pool.occ,pool.logs,4.)
            f=lambda:evaluate(*args,grad=True,batch=64,restriction=chart)
            c=lambda:image_energy_logs(prep,sec,pool.occ,4.,64)
            f();c()
            times=[];ctimes=[]
            for k in range(a.repeats):
                (e,z,j),tim=run(f);times.append(tim)
                (amp,energy),ct=run(c);ctimes.append(ct)
            out=a.output/f'{ns}_{phase}.npz'
            np.savez(out,e=e,z=z,j=j,amp=amp,energy=energy)
            errors={}
            if a.reference:
                ref=np.load(a.reference/out.name)
                for name,val in [('e',e),('z',z),('j',j),('amp',amp),('energy',energy)]:
                    old=ref[name];mask=np.isfinite(old)
                    assert np.array_equal(mask,np.isfinite(val))
                    err=0 if not mask.any() else float(np.max(abs(val[mask]-old[mask]))/max(1.,np.max(abs(old[mask]))))
                    assert err<2.e-10,(ns,phase,name,err)
                    errors[name]=err
            row=dict(Ns=ns,Nf=nf,phase=phase,images=len(sec.coeff),samples=a.samples,unique=len(pool.occ),
                     input_sha=hashlib.sha256(occ.tobytes()).hexdigest(),times=times,candidate_times=ctimes,errors=errors)
            results.append(row);print(json.dumps(row),flush=True)
            (a.output/'timings.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
