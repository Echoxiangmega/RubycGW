import argparse,os,json,hashlib,time
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import run_unrestricted_vmc as r
from fullpf_periodic_projection import periodic_trial,lift,quotient,release_perturbation
from fullpf_symmetry import projectors
from fullpf_projected import ProjectedPool,evaluate,sr_system

def run(fn):
    start,cpu=time.perf_counter(),time.process_time()
    result=fn()
    return result,dict(wall=time.perf_counter()-start,cpu=time.process_time()-cpu)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pool-dir',type=Path,required=True)
    p.add_argument('--sites',nargs='+',type=int,default=[72,144,288])
    p.add_argument('--phases',nargs='+',default=['quotient','release'])
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--threads',type=int,default=3)
    a=p.parse_args()
    results=[]
    for ns in a.sites:
        l1,l2={72:(1,1),144:(2,1),288:(2,2)}[ns]
        cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',
            ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',
            kernel_backend='numba',pf_threads=a.threads,random_kind='mixed')
        g,nf=r.geometry(cfg);t=r.make_trial(g,nf,cfg);p=periodic_trial(t,cfg)
        mom={72:'K',144:'0,1/2',288:'K'}[ns];point='lg_A1' if ns==144 else 'lg_A2';tr=ns==144
        spatial=projectors(g,mom,point,tr)
        for phase in a.phases:
            chart=p if phase!='release' else None
            sec=quotient(p,spatial) if chart else spatial
            data=np.load(a.pool_dir/f'{ns}_{phase}.npz')
            occ=data['occ'];logs=data['logs'];th=data['theta']
            pool=ProjectedPool(sec,occ,logs)
            args=(t,th,sec,pool.occ,pool.logs,4.)
            fn=lambda flag:evaluate(*args,grad=True,batch=64,restriction=chart,direct_weight=flag)
            fn(False);fn(True)
            old=[];new=[]
            for k in range(a.repeats):
                if k%2==0:
                    (e,z,j),tim=run(lambda:fn(False));(ee,zz,jj),tim2=run(lambda:fn(True))
                else:
                    (ee,zz,jj),tim2=run(lambda:fn(True));(e,z,j),tim=run(lambda:fn(False))
                old.append(tim);new.append(tim2)
            diff={}
            for tag,x,y in [('e',e,ee),('z',z,zz),('j',j,jj)]:
                d=abs(x-y)
                diff[tag]=dict(max_abs=float(np.max(d)),scaled_global=float(np.max(d)/max(1.,np.max(abs(x)))),
                               max_scaled_element=float(np.max(d/np.maximum(1.,abs(x)))))
                assert diff[tag]['max_scaled_element']<1.e-10,(ns,phase,tag,diff[tag])
            # Actual weighted force and covariance geometry comparison.
            # sr_system mutates input z/j; use copies.
            _,g1,_=sr_system(t if chart is None else chart,sec,pool.weights,e,z.copy(),j.copy(),8192)
            _,g2,_=sr_system(t if chart is None else chart,sec,pool.weights,ee,zz.copy(),jj.copy(),8192)
            grad_rel=float(np.linalg.norm(g1-g2)/np.linalg.norm(g1))
            row=dict(Ns=ns,Nf=nf,phase=phase,images=len(sec.coeff),unique=len(pool.occ),
                     input_sha=hashlib.sha256(occ.tobytes()).hexdigest(),old=old,new=new,errors=diff,gradient_relative=grad_rel)
            results.append(row);print(json.dumps(row),flush=True)
            a.output.write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
