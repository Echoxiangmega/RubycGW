"""Fixed-pool error/cost audit of optional early projected image probes."""
import argparse,json,time
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare,read
from fullpf_projected import ProjectedPool,evaluate,sr_system
from fullpf_projected_sampler import ProjectedSampler
from fullpf_periodic_projection import periodic_trial,restrict
from unrestricted_ansatz import sr_direction
from threadpoolctl import threadpool_limits
def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--samples',type=int,default=512);p.add_argument('--threads',type=int,default=1);p.add_argument('--repeat',type=int,default=2);p.add_argument('--probes',type=int,nargs='+',default=[4,8,16]);a=p.parse_args()
    cfg=read(a.source/'config.json');rep=read(a.source/'summary.json');c=source(dict(run_dir=str(a.source),V=rep['V'],E_per_site=rep['E_per_site']))
    assert c['ansatz']=='pfaffian'
    t,theta,sec,physical=prepare(c,a.threads)
    chart=None
    if c['restricted_periodic72']:
        chart=periodic_trial(t,cfg);restrict(t,chart,theta)
    V=c['model']['V'];t.global_probability=.01;t.balanced_probability=.4
    ch=ProjectedSampler(t,sec,2026,16,124,False,.01,.4,16,1)
    x,ll,stats=ch.draw(theta,a.samples,16,1);pool=ProjectedPool(sec,x,ll)
    rng=np.random.default_rng(571);out=[]
    with threadpool_limits(limits=a.threads,user_api='blas'):
        # Warm JIT calls on small pool before recording.
        evaluate(t,theta,sec,pool.occ[:2],pool.logs[:2],V,True,64,8192,restriction=chart)
        # Compile the quadrature path before timing, too.
        if any(n<len(sec.coeff) for n in a.probes):
            evaluate(t,theta,sec,pool.occ[:2],pool.logs[:2],V,True,64,8192,2,np.random.default_rng(0).random((2,2)),restriction=chart)
        for k in [0]+[n for n in a.probes if n<len(sec.coeff)]:
            for r in range(1 if k==0 else a.repeat):
                offsets=None if k==0 else rng.random((len(pool.occ),2))
                start,cpu=time.perf_counter(),time.process_time()
                el,z,j=evaluate(t,theta,sec,pool.occ,pool.logs,V,True,64,8192,k,offsets,restriction=chart)
                dt,dcpu=time.perf_counter()-start,time.process_time()-cpu
                design,g,f=sr_system(t if chart is None else chart,sec,pool.weights,el,z,j,8192)
                direction,info=sr_direction(design,g,.05,tol=1e-6,maxiter=100,solver='auto',dual_max_rows=2048,sample_force=f,precondition_rank=64)
                mean=(pool.weights@el).real/t.g.Ns;trace=float(design.norms(0).sum() if hasattr(design,"norms") else np.linalg.norm(design)**2)
                if k==0:g0=g.copy();d0=direction.copy();e0=el.copy();trace0=trace;base_dt=dt;base_cpu=dcpu
                v=dict(probes=k,rep=r,images=len(sec.coeff),samples=a.samples,unique=len(pool.occ),Ns=t.g.Ns,source=str(a.source),physical_projection=physical,
                  grad_eval_wall=dt,grad_eval_cpu=dcpu,wall_speedup=base_dt/dt,cpu_speedup=base_cpu/dcpu,E_per_site=mean,
                  energy_error_per_site=float((pool.weights@(el-e0)).real/t.g.Ns),local_energy_error_rms_per_site=float(np.sqrt(pool.weights@(abs(el-e0)**2))/t.g.Ns),
                  gradient_relative_error=float(np.linalg.norm(g-g0)/np.linalg.norm(g0)),gradient_cosine=float(g@g0/(np.linalg.norm(g)*np.linalg.norm(g0))),
                  SR_direction_cosine=float(direction@d0/(np.linalg.norm(direction)*np.linalg.norm(d0))),SR_direction_relative_error=float(np.linalg.norm(direction-d0)/np.linalg.norm(d0)),
                  exact_force_predicted_descent_ratio=float(g0@direction/(g0@d0)),metric_trace_ratio=trace/trace0,
                  sr_residual=info.get('cg_relative_residual'))
                out.append(v);print(json.dumps(v),flush=True);a.output.write_text(json.dumps(out,indent=2)+'\n')
                del design,z,j,el

if __name__=="__main__":main()
