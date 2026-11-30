"""Sample-space Woodbury SR with the original parameter-space residual check."""
import time
import numpy as np
from scipy.linalg import cho_factor,cho_solve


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
    gram = design@design.T
    gram.flat[::len(gram)+1] += shift
    factor = cho_factor(gram,lower=True,overwrite_a=True,check_finite=False)
    gram_seconds = time.perf_counter()-start
    def apply(rhs):
        dual = cho_solve(factor,design@rhs,check_finite=False)
        return (rhs-design.T@dual)/shift
    scale = max(1e-30,float(np.linalg.norm(gradient)))
    compatible_force = (sample_force is not None and len(sample_force)==len(design)
        and np.linalg.norm(design.T@sample_force-gradient)<=max(1e-12,tol*.01)*scale)
    # For an explicitly centered force, minSR avoids subtracting two large
    # parameter vectors. Arbitrary RHS/null components still use general Woodbury.
    direction = (design.T@cho_solve(factor,sample_force,check_finite=False)
                 if compatible_force else apply(gradient))
    residual = float('inf')
    for iteration in range(4):
        remainder = gradient-(design.T@(design@direction)+shift*direction)
        residual = float(np.linalg.norm(remainder)/scale)
        if np.isfinite(residual) and residual<=tol*(1+1e-3)+1e-12:
            if progress:progress(1,1,f'Woodbury residual={residual:.3g}, refinements={iteration}')
            return direction,dict(sr_solver_used='woodbury',sr_woodbury_rows=len(gram),
                sr_woodbury_sample_force=bool(compatible_force),
                sr_woodbury_gram_seconds=gram_seconds,sr_woodbury_refinements=iteration,
                cg_iterations=0,cg_info=0,cg_solver_info=0,cg_first_info=0,cg_retried=False,
                cg_relative_residual=residual,cg_first_relative_residual=residual,
                sr_fixed_shift_relative_residual=residual,sr_regularization_retries=0,
                sr_shift_effective=shift,sr_relative_shift=0.,sr_shift_requested=shift)
        if not np.isfinite(residual):break
        if iteration<3:direction += apply(remainder)
    raise np.linalg.LinAlgError(f'Woodbury SR residual {residual:g} exceeds tolerance {tol:g}')
