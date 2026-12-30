"""Sample-space Woodbury SR with the original parameter-space residual check."""
import time
import numpy as np
from scipy.linalg import cho_factor,cho_solve


def diagonal_scaled_direction(design,gradient,shift,tol=1e-6,maxiter=100,
                              diagonal_floor=1e-6,**kwargs):
    """Optional scale-aware SR: (R.T R + lambda D)x=g.

    D_i=max(S_ii, floor*max(S_ii)). All coordinates remain trainable.
    Rescale the existing design in place and restore it even on exceptions,
    avoiding another samples-by-parameters allocation. Solver/preconditioner
    internals are reused; check the residual in the original coordinates.
    This intentionally changes regularization, not the variational family.
    """
    if np.iscomplexobj(design) or not 0 < diagonal_floor <= 1:
        raise ValueError('Diagonal SR requires a real design and floor in (0,1]')
    finite = design.finite() if hasattr(design, 'finite') else np.all(np.isfinite(design))
    if not finite or not np.all(np.isfinite(gradient)):
        raise FloatingPointError('Nonfinite SR derivatives/force')
    diagonal = design.norms(0) if hasattr(design, 'norms') else np.einsum('ij,ij->j',design,design)
    metric_scale = max(float(diagonal.max()),np.finfo(float).tiny)
    damping = np.maximum(diagonal,max(metric_scale*diagonal_floor,np.finfo(float).tiny))
    root = np.sqrt(damping)
    # Bound conversion of the scaled residual into original coordinates.
    inner_tol = tol*np.sqrt(float(damping.min()/damping.max()))
    from unrestricted_ansatz import sr_direction
    design /= root
    try:
        direction,info = sr_direction(design,gradient/root,shift,inner_tol,maxiter,**kwargs)
        direction /= root
    finally:
        design *= root
    regularizer = info['sr_shift_effective']*damping+info['sr_relative_shift']*diagonal
    residual = float(np.linalg.norm(design.T@(design@direction)+regularizer*direction-gradient)
                     /max(float(np.linalg.norm(gradient)),1e-30))
    if not np.isfinite(residual) or residual > tol*(1+1e-3)+1e-12:
        raise np.linalg.LinAlgError(f'Diagonal SR original-coordinate residual {residual:g} exceeds {tol:g}')
    scaled_fixed = info['sr_fixed_shift_relative_residual']
    info.update(sr_regularization='diagonal',sr_diagonal_floor=diagonal_floor,
        sr_metric_diagonal_min=float(diagonal.min()),sr_metric_diagonal_max=float(diagonal.max()),
        sr_scaled_relative_residual=info['cg_relative_residual'],cg_relative_residual=residual,
        sr_scaled_fixed_shift_relative_residual=scaled_fixed,
        sr_fixed_shift_relative_residual=residual if info['sr_regularization_retries']==0 else None)
    return direction,info


class SampleSRConvergenceError(np.linalg.LinAlgError):
    """Exhausted sample-CG budget, preserving its checked parameter iterate."""
    def __init__(self,residual,tol,direction,iterations=None):
        super().__init__(f'Sample SR parameter residual {residual:g} exceeds {tol:g}')
        self.residual = residual
        self.direction = direction
        self.iterations = iterations


def _single_precision_sample_products(design, rank, max_mib):
    """An optional *inexact early Krylov operator*, never the accepted metric.

    Restrict the copy to the compact native layouts. The original design and
    its full-precision preconditioner stay resident. Conservatively bound the
    extra copy and the tall preconditioner/workspace before allocating.
    """
    import copy
    from fullpf_sr import PfDesign,RealTRDesign
    if not isinstance(design,(PfDesign,RealTRDesign)):
        return None,'unsupported_design'
    nbytes=design.nbytes//2
    work=8*(4*len(design)*rank+3*rank*rank+16*sum(design.shape))
    if max_mib is not None and design.nbytes+nbytes+work>max_mib*2**20:
        return None,'memory_limit'
    try:
        approx=copy.copy(design)
        with np.errstate(over='ignore',invalid='ignore'):
            if isinstance(design,PfDesign):
                approx.z=design.z.astype(np.complex64);approx.j=design.j.astype(np.float32)
                approx.nbytes=approx.z.nbytes+approx.j.nbytes
                forward=lambda v:approx@v
                transpose=approx.transpose_product
            else:
                approx.x=design.x.astype(np.float32);approx.j=design.j.astype(np.float32)
                approx.nbytes=approx.x.nbytes+approx.j.nbytes
                def forward(v):
                    z,j=design._parts(v)
                    return approx.x@z.astype(np.float32)+approx.j@j.astype(np.float32)
                def transpose(v):
                    return design._pack(approx.x.T@v,approx.j.T@v)
        if not approx.finite():
            return None,'single_precision_overflow'
        # The implementation and NumPy promotion rules must really use a
        # single-precision BLAS product, not a hidden double-precision copy.
        q=np.zeros(design.shape[1],np.float32)
        if forward(q).dtype!=np.float32 or transpose(np.zeros(len(design),np.float32)).dtype!=np.float32:
            return None,'unsupported_precision_layout'
        return (forward,transpose,approx.nbytes),None
    except (MemoryError,ValueError,FloatingPointError,TypeError):
        return None,'single_precision_setup_failed'


def sample_cg_direction(design, gradient, sample_force, shift, tol=1e-6,
                        maxiter=100, rank=64, progress=None, mixed_until=0, mixed_max_mib=None):
    """Exact ridge SR through sample CG with a column-block preconditioner.

    Solve (R R.T + shift I)y=f, x=R.T y, only when R.T f=g.
    The largest-norm columns are kept exactly in the preconditioner; the
    remaining columns contribute their row diagonal. This captures stiff
    collective Jastrow/backflow directions without increasing the SR shift.
    Low rank approximates ONLY the preconditioner, never the SR matrix/force.
    Acceptance always checks the original parameter-space residual. Optional
    single-precision products accelerate early iterations only; subsequent
    restarts and all accepted directions use the original double precision.
    """
    if not isinstance(mixed_until,(int,np.integer)) or not 0<=mixed_until<=3*maxiter:
        raise ValueError('Early mixed SR iterations must be in [0,3*maxiter]')
    if np.iscomplexobj(design) or shift <= 0 or rank < 1:
        raise ValueError('Sample CG requires real derivatives, positive shift and rank')
    force = np.asarray(sample_force)
    scale = max(1e-30,float(np.linalg.norm(gradient)))
    if force.shape != (len(design),) or not np.all(np.isfinite(force)):
        raise ValueError('Invalid sample force')
    mismatch = float(np.linalg.norm(design.T@force-gradient)/scale)
    if mismatch > max(1e-12,tol*.01):
        raise ValueError('Sample force does not reproduce the full SR gradient')
    start = time.perf_counter()
    row_diagonal = None
    if hasattr(design,'preconditioner_norms'):
        norms,row_diagonal = design.preconditioner_norms()
    else:
        norms = design.norms(0) if hasattr(design, 'norms') else np.einsum('ij,ij->j',design,design)
    k = min(rank,design.shape[1],design.shape[0])
    columns = np.argsort(norms,kind='stable')[-k:]
    if hasattr(design, 'columns'):
        selected = design.columns(columns)
        if row_diagonal is None:
            row_diagonal = design.norms(1)
    else:
        selected = design[:,columns].copy()
        row_diagonal = np.einsum('ij,ij->i',design,design)
    row_diagonal -= np.einsum('ij,ij->i',selected,selected)
    inverse_root = 1/np.sqrt(np.maximum(row_diagonal,0.)+shift)
    selected *= inverse_root[:,None]
    # Woodbury with the small positive Gram matrix produces the same
    # column-block preconditioner as the tall SVD. Since its eigenvalues
    # are at least one, the trace is an upper bound on its condition number.
    # Use the original SVD if the Gram is poorly scaled or fails Cholesky.
    gram = selected.T@selected
    gram.flat[::len(gram)+1] += 1.
    chol = None
    if np.isfinite(gram).all() and np.trace(gram)<1.e6:
        try:
            chol = cho_factor(gram,lower=True,overwrite_a=True,check_finite=False)
        except np.linalg.LinAlgError:
            pass
    if chol is not None:
        def precondition(v):
            w = inverse_root*v
            return inverse_root*(w-selected@cho_solve(chol,selected.T@w,check_finite=False))
        precondition_solver = 'gram_cholesky'
    else:
        u,s,_ = np.linalg.svd(selected,full_matrices=False)
        del selected
        factors = s*s/(1+s*s)
        def precondition(v):
            w = inverse_root*v
            return inverse_root*(w-u@(factors*(u.T@w)))
        precondition_solver = 'svd'
    mixed=None; mixed_skip=None; mixed_used=0; mixed_bytes=0
    if mixed_until:
        mixed,mixed_skip=_single_precision_sample_products(design,k,mixed_max_mib)
        if mixed is not None:mixed_bytes=mixed[2]
    setup_seconds = time.perf_counter()-start
    # Accumulate x alongside sample-space CG. Forming R.T@y only at the end
    # can lose precision when y has a large component in the null space of R.T.
    direction = np.zeros_like(gradient)
    y = np.zeros_like(force)
    residual_sample = force.copy()
    z = precondition(residual_sample)
    search = z.copy()
    rz = float(residual_sample@z)
    first_info,first_residual = None,None
    target = tol*(1+1e-3)+1e-12
    residual = float('inf')
    base_budget = 4*maxiter
    hard_budget = 6*maxiter
    extended = False
    extension_residual = None
    for iteration in range(1,hard_budget+1):
        approximate=mixed is not None and iteration<=mixed_until
        if approximate:
            with np.errstate(over='ignore',invalid='ignore'):
                projected32=mixed[1](search.astype(np.float32))
                product=mixed[0](projected32).astype(float)+shift*search
            projected=projected32.astype(float)
            mixed_used+=1
        else:
            projected = design.T@search
            product = design@projected+shift*search
        denominator = float(search@product)
        if not np.isfinite(denominator) or denominator <= 0 or not np.isfinite(rz) or rz <= 0:
            raise np.linalg.LinAlgError('Sample CG breakdown; use guarded parameter CG')
        alpha = rz/denominator
        direction += alpha*projected
        y += alpha*search
        residual_sample -= alpha*product
        if progress:progress(iteration,float('inf'),f'sample SR CG iterations={iteration}')
        checkpoint = iteration in (1,maxiter,base_budget,5*maxiter,hard_budget)
        check = iteration%8==0 or checkpoint
        if check:
            # R.T times the maintained sample residual is a cheap
            # convergence candidate. Acceptance, periodic drift checks
            # and all retry boundaries still verify the full original SR
            # equation independently of the recursive sample residual.
            candidate = float(np.linalg.norm(design.T@residual_sample)/scale)
            verify = (iteration%32==0 or checkpoint
                      or not np.isfinite(candidate) or candidate <= 2*target)
            if verify:
                residual = float(np.linalg.norm(design.T@(design@direction)+shift*direction-gradient)/scale)
            if first_info is None:first_info,first_residual = iteration,residual
        else:
            verify = False
        if verify and np.isfinite(residual) and residual <= target and approximate:
            # A mixed direction may satisfy the tolerance accidentally
            # before the scheduled transition. Reproject in the original
            # design and check again; otherwise finish with exact CG.
            direction=design.T@y
            residual=float(np.linalg.norm(design.T@(design@direction)+shift*direction-gradient)/scale)
            if not np.isfinite(residual) or residual>target:
                residual_sample=force-(design@direction+shift*y)
                mixed=None
                z=precondition(residual_sample);search=z.copy();rz=float(residual_sample@z)
                continue
        if verify and np.isfinite(residual) and residual <= target:
            if progress:progress(1,1,f'sample SR complete: iterations={iteration}, residual={residual:.3g}')
            info=dict(sr_solver_used='cg',sr_cg_space='sample',
                sr_preconditioner='column_low_rank',sr_precondition_rank=k,
                sr_precondition_solver=precondition_solver,
                sr_sample_extended_near_tolerance=extended,
                sr_sample_base_budget=base_budget,sr_sample_hard_budget=hard_budget,
                sr_precondition_seconds=setup_seconds,sr_sample_force_mismatch=mismatch,
                cg_iterations=iteration,cg_info=0,cg_solver_info=0,
                cg_first_info=0 if iteration<=maxiter else first_info,cg_retried=iteration>maxiter,cg_relative_residual=residual,
                cg_first_relative_residual=first_residual,sr_fixed_shift_relative_residual=residual,
                sr_regularization_retries=0,sr_shift_effective=shift,sr_relative_shift=0.,
                sr_shift_requested=shift,sr_woodbury_fallback=None)
            if mixed_until:
                info.update(sr_mixed_iterations_requested=mixed_until,sr_mixed_iterations_used=mixed_used,
                            sr_mixed_precision_bytes=mixed_bytes,sr_mixed_skip_reason=mixed_skip)
            return direction,info
        if iteration == base_budget:
            # Preserve a nearly converged Krylov sequence for a bounded
            # extra two blocks. In production the old hard cutoff could
            # miss tolerance by 35%, discard 400 iterations, and force
            # an expensive parameter solve plus larger physical damping.
            # Never relax the residual test or prolong a hopeless solve.
            if not np.isfinite(residual) or residual>16*target:
                break
            extended = True
            extension_residual = residual
        if iteration == 5*maxiter and extended and residual>=.9*extension_residual:
            # If a complete extra block has stalled, hand the checked
            # iterate to the warm-start parameter fallback instead.
            break
        if iteration == maxiter or (approximate and iteration==mixed_until):
            if iteration==maxiter:first_info,first_residual = maxiter,residual
            # Reliable restart at the requested shift before extending budget.
            # Remove accumulated single-precision errors in the original R.
            if approximate:
                direction=design.T@y
                if iteration==mixed_until:mixed=None
            residual_sample = force-(design@direction+shift*y)
            z = precondition(residual_sample)
            search = z.copy();rz = float(residual_sample@z)
            continue
        z = precondition(residual_sample)
        next_rz = float(residual_sample@z)
        search = z+(next_rz/rz)*search
        rz = next_rz
    # Do not throw away a nearly converged fixed-shift direction. The
    # parameter-space fallback can finish the same equation from this
    # iterate instead of restarting at zero and unnecessarily damping.
    raise SampleSRConvergenceError(residual,tol,direction,iteration)


def woodbury_direction(design,gradient,shift,tol=1e-6,progress=None,sample_force=None):
    """Solve (R.T R + shift I)x=g for arbitrary real g, including null parts.

    R stacks the real and imaginary centered derivatives. Do not silently
    replace g by R.T f: finite-sample forces need not lie exactly in that range.
    Iterative refinement uses the same small Cholesky factor. The caller falls
    back to checked parameter CG if cancellation prevents the requested accuracy.
    """
    if np.iscomplexobj(design) or shift<=0:
        raise ValueError('Woodbury SR requires a real design and positive shift')
    if progress:progress(0,1,f'Woodbury Gram {design.shape[0]} x {design.shape[0]}')
    start = time.perf_counter()
    if hasattr(design, 'dual_solver'):
        solve = design.dual_solver(shift)
    else:
        gram = design@design.T
        gram.flat[::len(gram)+1] += shift
        factor = cho_factor(gram,lower=True,overwrite_a=True,check_finite=False)
        def solve(v):
            return cho_solve(factor,v,check_finite=False)
    gram_seconds = time.perf_counter()-start
    def apply(rhs):
        dual = solve(design@rhs)
        return (rhs-design.T@dual)/shift
    scale = max(1e-30,float(np.linalg.norm(gradient)))
    compatible_force = (sample_force is not None and len(sample_force)==len(design)
        and np.linalg.norm(design.T@sample_force-gradient)<=max(1e-12,tol*.01)*scale)
    # For an explicitly centered force, minSR avoids subtracting two large
    # parameter vectors. Arbitrary RHS/null components still use general Woodbury.
    direction = (design.T@solve(sample_force)
                 if compatible_force else apply(gradient))
    residual = float('inf')
    for iteration in range(4):
        remainder = gradient-(design.T@(design@direction)+shift*direction)
        residual = float(np.linalg.norm(remainder)/scale)
        if np.isfinite(residual) and residual<=tol*(1+1e-3)+1e-12:
            if progress:progress(1,1,f'Woodbury residual={residual:.3g}, refinements={iteration}')
            return direction,dict(sr_solver_used='woodbury',sr_woodbury_rows=len(design),
                sr_woodbury_sample_force=bool(compatible_force),
                sr_woodbury_gram_seconds=gram_seconds,sr_woodbury_refinements=iteration,
                cg_iterations=0,cg_info=0,cg_solver_info=0,cg_first_info=0,cg_retried=False,
                cg_relative_residual=residual,cg_first_relative_residual=residual,
                sr_fixed_shift_relative_residual=residual,sr_regularization_retries=0,
                sr_shift_effective=shift,sr_relative_shift=0.,sr_shift_requested=shift)
        if not np.isfinite(residual):break
        if iteration<3:direction += apply(remainder)
    raise np.linalg.LinAlgError(f'Woodbury SR residual {residual:g} exceeds tolerance {tol:g}')
