"""Experimental exact elimination of the small Jastrow/backflow SR block."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.sparse.linalg import cg,LinearOperator
from unrestricted_sr import _parameter_selected_rows
from fullpf_sr import PfDesign,RealTRDesign
from time import perf_counter

def schur_direction(design,g,shift,tol=1.e-6,rank=256):
    if not isinstance(design,(PfDesign,RealTRDesign)) or shift<=0:raise ValueError('bad Schur layout')
    n=2*design.n;p=len(g);k=p-n
    if not 0<k<=64:raise ValueError('expected a small non-F block')
    start=perf_counter()
    A=lambda v:design.T@(design@v)+shift*v
    # A(:,small): use the checked original double operator; do not
    # approximate the cross block of the exact Schur complement.
    block=np.empty((p,k));unit=np.zeros(p)
    for j in range(k):
        unit[n+j]=1.;block[:,j]=A(unit);unit[n+j]=0.
    B=block[:n];C=block[n:];C=.5*(C+C.T)
    factor=cho_factor(C,lower=True,check_finite=True)
    cb=cho_solve(factor,B.T,check_finite=False)
    rhs=g[:n]-B@cho_solve(factor,g[n:],check_finite=False)
    def mv(u):
        v=np.r_[u,np.zeros(k)]
        return A(v)[:n]-B@(cb@u)
    cn,rn=design.preconditioner_norms()
    schurdiag=cn[:n]+shift-np.einsum('ij,ji->i',B,cb)
    ids=np.argsort(rn,kind='stable')[-rank:]
    rows=np.ascontiguousarray(_parameter_selected_rows(design,ids)[:,:n])
    remainder=schurdiag-np.einsum('ij,ij->j',rows,rows)
    # This is just an SPD preconditioner: the Schur operator is exact.
    invroot=1/np.sqrt(np.maximum(remainder,shift))
    rows*=invroot[None,:]
    gram=rows@rows.T;gram.flat[::len(rows)+1]+=1.
    chol=cho_factor(gram,lower=True,check_finite=True)
    def pre(v):
        w=invroot*v
        return invroot*(w-rows.T@cho_solve(chol,rows@w,check_finite=False))
    setup=perf_counter()-start;iterations=[0]
    def cbk(_):iterations[0]+=1
    d,code=cg(LinearOperator((n,n),matvec=mv,dtype=float),rhs,
        M=LinearOperator((n,n),matvec=pre,dtype=float),
        rtol=min(tol,tol*np.linalg.norm(g)/max(np.linalg.norm(rhs),1e-30)),atol=0.,maxiter=600,callback=cbk)
    tail=cho_solve(factor,g[n:]-B.T@d,check_finite=False);out=np.r_[d,tail]
    error=np.linalg.norm(A(out)-g)/max(np.linalg.norm(g),1e-30)
    if code<0 or not np.isfinite(error) or error>tol*1.001+1e-12:raise np.linalg.LinAlgError(f'Schur CG failed {error}, {iterations[0]}')
    return out,dict(sr_solver_used='exact_small_block_schur',sr_fixed_shift_relative_residual=float(error),sr_shift_effective=shift,
        cg_iterations=iterations[0],schur_setup_seconds=setup,small_dim=k,small_condition=float(np.linalg.cond(C)),schur_rhs_norm=float(np.linalg.norm(rhs)),gradient_norm=float(np.linalg.norm(g)))
