"""Exact row-block preconditioner tests, no approximate accepted metric."""
import numpy as np
from fullpf_sr import PfDesign, RealTRDesign
from unrestricted_sr import _parameter_selected_rows,parameter_row_cg_direction
from unrestricted_ansatz import sr_direction
from run_fullpf_symmetry_stages import resolved
from run_slater_symmetry_vscan import parser

def dense(d):
    return np.column_stack([d@e for e in np.eye(d.shape[1])])

def test():
    rng=np.random.default_rng(9289)
    for design in [
        PfDesign(np.ascontiguousarray(rng.normal(size=(96,20))+1j*rng.normal(size=(96,20))),
                 rng.normal(size=(96,3)),12),
        RealTRDesign(np.ascontiguousarray(rng.normal(size=(96,20))+1j*rng.normal(size=(96,20))),
                     rng.normal(size=(96,3)),12),
        rng.normal(size=(96,43))]:
        D=dense(design)
        ids=np.array([0,2,len(design)//2,len(design)-1])
        np.testing.assert_allclose(_parameter_selected_rows(design,ids),D[ids],rtol=0,atol=1e-14)
        g=rng.normal(size=D.shape[1]);shift=.05
        truth=np.linalg.solve(D.T@D+shift*np.eye(len(g)),g)
        for rank in (1,8,64):
            u,info=parameter_row_cg_direction(design,g,shift,tol=1e-9,maxiter=100,rank=rank,max_mib=256)
            np.testing.assert_allclose(u,truth,rtol=2e-7,atol=2e-8)
            assert info['sr_shift_effective']==shift and info['sr_regularization_retries']==0
            assert info['sr_fixed_shift_relative_residual']<=1.002e-9
        u,info=sr_direction(design,g,shift,tol=1e-9,maxiter=100,solver='cg',parameter_row_rank=8,mixed_max_mib=256)
        assert info['sr_preconditioner']=='row_low_rank'
        np.testing.assert_allclose(u,truth,rtol=2e-7,atol=2e-8)
        u,info=sr_direction(design,g,shift,tol=1e-9,maxiter=100,solver='cg',parameter_row_rank=8,mixed_max_mib=0.)
        assert info['sr_preconditioner']=='diagonal' and 'max-mib' in info['sr_parameter_row_fallback']
        np.testing.assert_allclose(u,truth,rtol=2e-7,atol=2e-8)
        u0,i0=sr_direction(design,g,shift,tol=1e-9,maxiter=100,solver='cg')
        np.testing.assert_array_equal(u,u0)
        print('PASS exact rows, fixed-shift dense direction, memory fallback',type(design).__name__)
    assert 'sr_parameter_row_rank' not in resolved({})
    assert resolved(dict(sr_parameter_row_rank=64))['sr_parameter_row_rank']==64
    assert parser().parse_args(['--sr-parameter-row-rank','64']).sr_parameter_row_rank==64
    print('PASS legacy default options and explicit rank')
if __name__=='__main__':test()
