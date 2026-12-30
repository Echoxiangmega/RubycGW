"""Experiment: recycle a previous parameter direction into current exact sample CG."""
import numpy as np,time
from scipy.linalg import cho_factor,cho_solve
from unrestricted_sr import _single_precision_sample_products,SampleSRConvergenceError

def sample_cg_recycled(design, gradient, sample_force, shift, tol=1e-6,
                        maxiter=100, rank=64, progress=None, mixed_until=0, mixed_max_mib=None, warm_parameter=None):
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
    # Optional current-design projection of previous parameter direction.
    # Two possible dual starts, scaled by the optimal 1D parameter-residual
    # correction. Accept only when the ORIGINAL current SR residual falls.
    recycled=False;recycled_method=None;recycled_residual=1.;recycle_seconds=0.
    initial_y=np.zeros_like(force);initial_x=np.zeros_like(gradient)
    if warm_parameter is not None:
        tick=time.perf_counter()
        old=np.asarray(warm_parameter)
        if old.shape==gradient.shape and np.isfinite(old).all():
            q=design@old
            candidates=[('dual_residual',(force-q)/shift),('projected_previous_direction',q)]
            for method,yy in candidates:
                xx=design.T@yy
                Ax=design.T@(design@xx)+shift*xx
                denom=float(Ax@Ax)
                if not np.isfinite(denom) or denom<=0:continue
                coef=float(gradient@Ax)/denom
                rr=float(np.linalg.norm(gradient-coef*Ax)/scale)
                if np.isfinite(rr) and rr<min(.8,recycled_residual):
                    recycled=True;recycled_method=method;recycled_residual=rr
                    initial_y=coef*yy;initial_x=coef*xx
        recycle_seconds=time.perf_counter()-tick
    setup_seconds = time.perf_counter()-start
    # Accumulate x alongside sample-space CG. Forming R.T@y only at the end
    # can lose precision when y has a large component in the null space of R.T.
    direction = initial_x
    y = initial_y
    residual_sample = force-(design@direction+shift*y) if recycled else force.copy()
    z = precondition(residual_sample)
    search = z.copy()
    rz = float(residual_sample@z)
    first_info,first_residual = None,None
    if recycled and recycled_residual<=tol*(1+1e-3)+1e-12:
        return direction,dict(cg_iterations=0,cg_relative_residual=recycled_residual,sr_fixed_shift_relative_residual=recycled_residual,
            sr_shift_effective=shift,sr_recycle_used=True,sr_recycle_method=recycled_method,
            sr_recycle_initial_residual=recycled_residual,sr_recycle_seconds=recycle_seconds,sr_precondition_seconds=setup_seconds)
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
            info.update(sr_recycle_used=recycled,sr_recycle_method=recycled_method,
                        sr_recycle_initial_residual=recycled_residual,sr_recycle_seconds=recycle_seconds)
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
