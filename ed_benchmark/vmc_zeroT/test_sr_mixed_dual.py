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


def test_mixed_dual_tiled_compact_gram():
    rng=np.random.default_rng(349)
    z=(rng.normal(size=(192,402))+1j*rng.normal(size=(192,402)))/8.
    j=rng.normal(size=(len(z),4))/8.
    for d,complex_layout in ((PfDesign(z.copy(),j,200),True),(RealTRDesign(z.copy(),j,200),False)):
        f=rng.normal(size=d.shape[0]);g=d.T@f
        p=len(g);m=len(z);nj=j.shape[1]
        base=(d.nbytes+(16 if complex_layout else 8)*m*m+32*m*nj+16*nj*nj+64*p)
        src=d.z if complex_layout else d.x
        full=base+.5*d.nbytes
        limited=(base+.5*d.j.nbytes+128*m*(8 if complex_layout else 4))/2**20
        x,t=mixed_dual_direction(d,g,f,.05,tol=1.e-8,max_mib=limited)
        y,u=mixed_dual_direction(d,g,f,.05,tol=1.e-8,max_mib=full/2**20+1.)
        assert 64<=t['sr_mixed_dual_tile_columns']<src.shape[1]
        assert u['sr_mixed_dual_tile_columns']==src.shape[1]
        assert t['sr_mixed_dual_memory_bound_bytes']<=limited*2**20+1
        assert t['sr_fixed_shift_relative_residual']<=1.002e-8
        assert u['sr_fixed_shift_relative_residual']<=1.002e-8
        np.testing.assert_allclose(x,y,rtol=3e-6,atol=2e-7)


def test_wide_holomorphic_checked_cg_pilot():
    rng=np.random.default_rng(515)
    z=(rng.normal(size=(24,144))+1j*rng.normal(size=(24,144)))/4.
    d=PfDesign(z,rng.normal(size=(24,4))/4.,140)
    f=rng.normal(size=d.shape[0]);g=d.T@f
    from unrestricted_ansatz import _wide_pf_sample_pilot
    assert _wide_pf_sample_pilot(d,82671,16384)
    assert not _wide_pf_sample_pilot(d,20463,4096)
    assert not _wide_pf_sample_pilot(d,82671,4096)
    # Force the large-layout dispatch rule on a tiny numerical unit fixture.
    with patch('unrestricted_ansatz._wide_pf_sample_pilot',return_value=True), patch('unrestricted_sr.mixed_dual_direction',side_effect=AssertionError('wide easy design should avoid full Gram')):
        u,i=sr_direction(d,g,shift=.05,tol=1.e-6,solver='auto',dual_max_rows=1,
            sample_force=f,mixed_dual=True,mixed_until=200,
            maxiter=100,precondition_rank=16,mixed_max_mib=64)
    assert i['sr_mixed_dual_fallback']=='wide_holomorphic_exact_pilot'
    assert i['sr_fixed_shift_relative_residual']<=1.002e-6 and i['sr_shift_effective']==.05
