#!/usr/bin/env python3
"""Matched actual Jacobian benchmark; never changes production optimizer."""
import argparse,sys,time,json
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.sparse.linalg import cg,LinearOperator
from fullpf_sr import PfDesign,RealTRDesign
from unrestricted_sr import sample_cg_direction,parameter_row_cg_direction
from unrestricted_ansatz import sr_direction as default_sr
import run_fullpf_vap as vap
import benchmark_vmc_actual_thread_scaling as bench

def selected_rows(d,ids):
    if isinstance(d,PfDesign):
        n=len(d.z);z=d.z[ids%n];r=ids<n
        a=np.where(r[:,None],z.real,z.imag);b=np.where(r[:,None],-z.imag,z.real)
        j=np.where(r[:,None],d.j[ids%n],0.)
        return np.concatenate((a[:,:d.n],b[:,:d.n],j,a[:,d.n:],b[:,d.n:]),axis=1)
    if isinstance(d,RealTRDesign):
        a=np.ascontiguousarray(d.x[ids]);j=d.j[ids]
        return np.concatenate((a[:,:2*d.n:2],-a[:,1:2*d.n:2],j,a[:,2*d.n::2],-a[:,2*d.n+1::2]),axis=1)
    return d[ids].copy()

def parameter_rows(d,g,shift,tol,rank,budget=900):
    st=time.perf_counter();cn,rn=d.preconditioner_norms()
    k=min(rank,len(d),len(g));ids=np.argsort(rn,kind='stable')[-k:];R=selected_rows(d,ids)
    # Diagonal for the remaining rows + exact selected outer products.
    diag=np.maximum(cn-np.sum(R*R,axis=0),0.)+shift
    inv=1/np.sqrt(diag);B=R*inv[None,:]
    G=B@B.T;G.flat[::k+1]+=1;F=cho_factor(G,lower=True,check_finite=False,overwrite_a=True)
    def pre(v):
        w=inv*v;return inv*(w-B.T@cho_solve(F,B@w,check_finite=False))
    def mv(v):return d.T@(d@v)+shift*v
    end=time.perf_counter();count=[0]
    def callback(x):count[0]+=1
    vec,code=cg(LinearOperator((len(g),len(g)),matvec=mv,dtype=float),g,M=LinearOperator((len(g),len(g)),matvec=pre,dtype=float),
               rtol=tol,atol=0.,maxiter=budget,callback=callback)
    residual=float(np.linalg.norm(mv(vec)-g)/np.linalg.norm(g))
    if residual>tol*1.001+1e-12:raise ValueError(f'row rank{rank} residual {residual} iterations {count[0]}')
    return vec,dict(sr_solver_used='cg',sr_cg_space='parameter',sr_preconditioner='row_low_rank',sr_precondition_rank=k,
        cg_iterations=count[0],cg_info=code,cg_relative_residual=residual,sr_fixed_shift_relative_residual=residual,
        sr_shift_effective=shift,sr_shift_requested=shift,sr_relative_shift=0.,sr_regularization_retries=0,setup_wall=end-st)

def main():
 p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);p.add_argument('--samples',type=int,default=8192);p.add_argument('--output',type=Path,required=True);p.add_argument('--momentum');p.add_argument('--point',default='none');p.add_argument('--methods',nargs='+',default=['default','sample64','primal','rows64']);a=p.parse_args()
 output=a.output;output.parent.mkdir(parents=True,exist_ok=True)
 old=vap.sr_direction
 def compare(d,g,shift,**kw):
    if len(d)<1000:return old(d,g,shift,**kw) # JIT warm-up
    rows=[];base=None;exact=None
    for name in a.methods:
        st,ct=time.perf_counter(),time.process_time()
        try:
            if name=='default':vec,info=old(d,g,shift,**kw);base=(vec,info)
            elif name=='primal':vec,info=d.primal_direction(g,shift,kw['tol'])
            elif name.startswith('sample'):
                vec,info=sample_cg_direction(d,g,kw['sample_force'],shift,kw['tol'],kw['maxiter'],int(name[6:]))
            elif name.startswith('prodrows'):vec,info=parameter_row_cg_direction(d,g,shift,kw['tol'],kw['maxiter'],int(name[8:]),kw.get('mixed_max_mib'))
            elif name.startswith('rows'):vec,info=parameter_rows(d,g,shift,kw['tol'],int(name[4:]))
            else:raise ValueError(name)
            fixed=float(np.linalg.norm(d.T@(d@vec)+shift*vec-g)/np.linalg.norm(g))
            r=dict(method=name,wall=time.perf_counter()-st,cpu=time.process_time()-ct,shape=d.shape,design_bytes=d.nbytes,
                   original_shift_residual=fixed,**info)
            if fixed<=kw['tol']*1.001+1e-12:
                if exact is None:exact=vec.copy()
                r['relative_to_first_exact']=float(np.linalg.norm(vec-exact)/max(np.linalg.norm(exact),1e-300))
        except Exception as exc:r=dict(method=name,error=str(exc),wall=time.perf_counter()-st,cpu=time.process_time()-ct)
        rows.append(r);output.write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(r),flush=True)
    # Deliberately keep the default training result; all other solves experimental.
    return base if base is not None else old(d,g,shift,**kw)
 vap.sr_direction=compare
 sys.argv=[sys.argv[0],str(a.checkpoint),'--mode','projected' if a.momentum is not None else 'raw','--samples',str(a.samples),'--threads','3','--output',str(output.with_suffix('.step.json'))]
 if a.momentum is not None:sys.argv+=['--momentum',a.momentum,'--point',a.point]
 bench.main()
if __name__=='__main__':main()
