"""Experimental RAM FP32 inverse for a mapped FP64 design. Full residual checked."""
import time,copy
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.sparse.linalg import LinearOperator,cg
def mapped_sample_refine(design,gradient,force,shift,tol,columns,*,warm_iterations=96,max_corrections=3,callback=None):
    if not isinstance(design.z,np.memmap):raise ValueError('Mapped original required')
    scale=max(1e-30,float(np.linalg.norm(gradient)))
    timings={};st=time.perf_counter()
    # Full double original norms and preconditioner, unchanged shift.
    norms,rowdiag=design.preconditioner_norms()
    ids=np.argsort(norms,kind='stable')[-64:]
    selected=columns(design,ids)
    rowdiag-=np.einsum('ij,ij->i',selected,selected)
    invroot=1/np.sqrt(np.maximum(rowdiag,0.)+shift)
    selected*=invroot[:,None]
    gram=selected.T@selected
    gram.flat[::len(gram)+1]+=1.
    cf=cho_factor(gram,lower=True,check_finite=False)
    def pre(v):
        w=invroot*v
        return invroot*(w-selected@cho_solve(cf,selected.T@w,check_finite=False))
    M=LinearOperator((len(force),len(force)),matvec=pre,dtype=float)
    timings['precondition_seconds']=time.perf_counter()-st
    st=time.perf_counter()
    approximation=copy.copy(design)
    approximation.z=np.empty(design.z.shape,np.complex64)
    approximation.j=np.array(design.j,np.float32)
    # Copy rows in order and never materialize another full-double array.
    for i in range(0,len(design.z),64):
        approximation.z[i:i+64]=design.z[i:i+64]
        if not np.isfinite(approximation.z[i:i+64]).all():raise FloatingPointError('Nonfinite FP32 design')
    approximation.nbytes=approximation.z.nbytes+approximation.j.nbytes
    timings['copy_seconds']=time.perf_counter()-st
    def approx(v):
        v32=np.asarray(v,np.float32)
        p=approximation.transpose_product(v32)
        if p.dtype!=np.float32:raise TypeError('Expected genuine FP32 BLAS')
        w=approximation@p
        if w.dtype!=np.float32:raise TypeError('Expected genuine FP32 BLAS')
        return w.astype(float)+shift*v
    A=LinearOperator((len(force),len(force)),matvec=approx,dtype=float)
    y=np.zeros_like(force);rhs=force.copy()
    checks=[]
    for outer in range(max_corrections+1):
        nit=[0];st=time.perf_counter()
        def count(_):nit[0]+=1
        # Only the approximate inverse has inexact products.
        dy,code=cg(A,rhs,rtol=1.e-7 if not outer else .03,atol=0.,maxiter=warm_iterations,M=M,callback=count)
        y+=dy;warm=time.perf_counter()-st;st=time.perf_counter()
        d=design.T@y
        original=design@d
        rhs=force-original-shift*y
        defect=design.T@original+shift*d-gradient
        err=float(np.linalg.norm(defect)/scale)
        row=dict(outer=outer,approx_iterations=nit[0],approx_cg_code=int(code),approx_seconds=warm,exact_check_seconds=time.perf_counter()-st,original_residual=err,sample_defect=float(np.linalg.norm(rhs)/max(1e-30,np.linalg.norm(force))))
        checks.append(row)
        if callback:callback(row)
        if err<=tol:break
        if not np.isfinite(err) or (outer>0 and err>=checks[-2]['original_residual']):break
    bytes=approximation.nbytes
    del A,approx,approximation
    return d,dict(timings=timings,checks=checks,approx_bytes=bytes,original_residual=err,accepted=bool(np.isfinite(err) and err<=tol),shift=shift)
