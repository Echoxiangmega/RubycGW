"""Research prototype: mixed-precision preconditioned SR inner iterations.
Every block is corrected against the original double precision sample and
parameter normal equations. Not a production method until benchmarked."""
import copy,time
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from unrestricted_sr import SampleSRConvergenceError

def mixed_direction(design,g,force,shift,tol=1e-6,rank=64,block=100,maxiter=800,max_mixed=400):
    start=time.perf_counter()
    if not hasattr(design,'z'):raise ValueError('Prototype needs compact complex design')
    approx=copy.copy(design)
    approx.z=design.z.astype(np.complex64);approx.j=design.j.astype(np.float32)
    if (approx@np.ones(design.shape[1],np.float32)).dtype!=np.float32:
        raise TypeError('Mixed operator did not remain in single precision')
    norm,rows=design.preconditioner_norms()
    ids=np.argsort(norm,kind='stable')[-rank:];selected=design.columns(ids)
    d=rows-np.einsum('ij,ij->i',selected,selected)
    inv=1/np.sqrt(np.maximum(d,0.)+shift);selected*=inv[:,None]
    gram=selected.T@selected;gram.flat[::len(gram)+1]+=1.
    chol=cho_factor(gram,lower=True,overwrite_a=True,check_finite=False)
    def pre(v):
        w=inv*v
        return inv*(w-selected@cho_solve(chol,selected.T@w,check_finite=False))
    setup=time.perf_counter()-start
    y=np.zeros_like(force);x=np.zeros_like(g);r=force.copy();scale=np.linalg.norm(g)
    history=[];count=0;mixed_count=0;previous=np.inf;exact=False
    while count<maxiter:
        dy=np.zeros_like(force);rs=r.copy();z=pre(rs);search=z.copy();rz=float(rs@z)
        exact=exact or count>=max_mixed
        for _ in range(min(block,maxiter-count)):
            if exact:
                product=design@(design.T@search)+shift*search
            else:
                q=search.astype(np.float32)
                p=approx.transpose_product(q)
                product=(approx@p).astype(float)+shift*search
                mixed_count+=1
            denom=float(search@product)
            if not np.isfinite(denom) or denom<=0 or not np.isfinite(rz) or rz<=0:break
            alpha=rz/denom;dy+=alpha*search;rs-=alpha*product;count+=1
            z=pre(rs);nrz=float(rs@z)
            if not np.isfinite(nrz) or nrz<=0:break
            search=z+(nrz/rz)*search;rz=nrz
        # Exact residual replacement and exact parameter update, avoiding
        # forming R.T@y from a large accumulated sample-null component.
        y+=dy;x+=design.T@dy
        r=force-(design@x+shift*y)
        residual=float(np.linalg.norm(design.T@(design@x)+shift*x-g)/scale)
        history.append(dict(count=count,mixed_count=mixed_count,residual=residual,sample_residual=float(np.linalg.norm(r))))
        if residual<=tol*(1+1e-3)+1e-12:
            return x,dict(cg_iterations=count,mixed_iterations=mixed_count,cg_relative_residual=residual,
                sr_shift_effective=shift,precondition_seconds=setup,history=history,approx_design_bytes=approx.nbytes)
        if residual>=.8*previous or residual<2e-5:exact=True
        if not np.isfinite(residual) or len(history)>maxiter//block+3:break
        previous=residual
    raise SampleSRConvergenceError(residual,tol,x,count)
