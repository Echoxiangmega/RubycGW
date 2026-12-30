"""Fast LC/CO/CDW-only path must retain exactly the common full observables."""
from pathlib import Path
import tempfile
import numpy as np
from test_slater_symmetry import setup
from test_slater_periodic_chart import chart_setup
from fullpf_symmetry import projectors
from slater_projected import SlaterSampler
from slater_correlations import measure

def compare(t,u,sec,root,label,subgroup=None):
    t.pf_threads=1
    x,logs,_=SlaterSampler(t,sec,2026,4,12).draw(u,16,4,1)
    for engine in ('native','embedding'):
        dest=root/f'{label}_{engine}_full';fast=root/f'{label}_{engine}_fast';dest.mkdir();fast.mkdir()
        a=measure(t,u,x,logs,sec,dest,4,engine,subgroup=subgroup)
        b=measure(t,u,x,logs,sec,fast,4,engine,subgroup=subgroup,competition_only=True)
        for k,v in a.items():
            if k.startswith(('competition_','S_LC_','J_same_','J_opposite_','CO_ps_')):
                assert k in b,k
                if v is None:assert b[k] is None
                elif isinstance(v,(str,bool)):assert b[k]==v,k
                else:np.testing.assert_allclose(v,b[k],rtol=2e-8,atol=1e-9,err_msg=k)
        assert b['competition_only']
        assert not (fast/'bond_observables.csv').exists()
        with np.load(dest/'correlations.npz') as x0,np.load(fast/'correlations.npz') as x1:
            for k in ('density','nn','triangle_current_mean','triangle_current_second'):
                np.testing.assert_allclose(x0[k],x1[k],rtol=1e-8,atol=1e-10,err_msg=k)
        print(label,engine,'exact LC/CO/CDW + frame diagnostics matched',flush=True)

def test_fast():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        t,u,_=setup(6)
        for label,sec in (('raw24',projectors(t.g,'off','none')),
                          ('tr24',projectors(t.g,'gamma','none',True,.31)),
                          ('q24',projectors(t.g,'1/2,0','none'))):
            compare(t,u,sec,root,label)
        t,c,tp,r,_=chart_setup(2,1,44,'random_0005')
        physical=projectors(t.g,r['target_momentum'],'none')
        sec=c.quotient(physical)
        # Production PF anchor-supported Green path at 144 sites; fast
        # LC-only omits bond support but retains every needed anchor cross term.
        compare(t,c.lift(tp),sec,root,'q144')
if __name__=='__main__':test_fast()
