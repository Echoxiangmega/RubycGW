"""Mixed direct factor only proposes corrections; check original metric."""
import argparse
from unittest.mock import patch
import numpy as np
from fullpf_sr import PfDesign,RealTRDesign
from unrestricted_sr import mixed_dual_direction
from unrestricted_ansatz import sr_direction
from run_fullpf_symmetry_stages import resolved,add_options,train_args

def test_mixed_dual_layouts_and_original_residual():
    rng=np.random.default_rng(433)
    for ns,nc in ((32,55),(55,32),(128,90)):
        z=rng.normal(size=(ns,nc))+1j*rng.normal(size=(ns,nc))
        for nj in (0,4):
            j=rng.normal(size=(ns,nj))
            for d in (PfDesign(z.copy(),j,25),RealTRDesign(z.copy(),j,25)):
                D=np.column_stack([d@u for u in np.eye(d.shape[1])])
                f=rng.normal(size=d.shape[0]);g=d.T@f
                for shift in (.05,.005):
                    x,i=mixed_dual_direction(d,g,f,shift,tol=1.e-8,max_mib=64)
                    assert i['sr_mixed_dual_used'] and i['sr_shift_effective']==shift
                    assert np.linalg.norm(D.T@(D@x)+shift*x-g)/np.linalg.norm(g)<=1.002e-8
                    assert i['sr_fixed_shift_relative_residual']<=1.002e-8

def test_dual_flag_accuracy_guard_and_default():
    rng=np.random.default_rng(42)
    z=rng.normal(size=(32,55))+1j*rng.normal(size=(32,55))
    d=PfDesign(z,rng.normal(size=(32,4)),25);f=rng.normal(size=d.shape[0]);g=d.T@f
    # Lower the direct double threshold for this inexpensive test.
    opts=dict(shift=.05,tol=1e-8,solver='auto',dual_max_rows=1,sample_force=f,
              maxiter=100,precondition_rank=16)
    x,info=sr_direction(d,g,**opts,mixed_dual=True,mixed_max_mib=64)
    assert info['sr_solver_used']=='mixed_dual_refined'
    x0,i0=sr_direction(d,g,**opts)
    x,i=sr_direction(d,g,**opts,mixed_dual=True,mixed_max_mib=0)
    assert not i['sr_mixed_dual_used'] and 'max-mib' in i['sr_mixed_dual_fallback']
    np.testing.assert_array_equal(x,x0)
    with patch('unrestricted_sr.mixed_dual_direction',side_effect=np.linalg.LinAlgError('bad factor')):
        x,i=sr_direction(d,g,**opts,mixed_dual=True,mixed_max_mib=64)
        assert not i['sr_mixed_dual_used'] and 'bad factor' in i['sr_mixed_dual_fallback']
        np.testing.assert_array_equal(x,x0)
    # New option never enters old stage identities if disabled.
    assert 'sr_mixed_dual' not in resolved({})
    assert 'sr_mixed_dual' not in resolved({'sr_mixed_dual':False},{'sr_mixed_dual':True})
    assert resolved({'sr_mixed_dual':True})['sr_mixed_dual']
    p=argparse.ArgumentParser();add_options(p)
    a=resolved(vars(p.parse_args(['--sr-mixed-dual'])))
    assert '--sr-mixed-dual' in train_args(a,dict(steps=1,momentum='gamma',point='A1',tr=False,phase=0),'raw','out',1)
