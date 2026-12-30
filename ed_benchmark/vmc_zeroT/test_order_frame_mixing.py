"""Same frame-resolved exact LC²/CO/CDW diagnostics in all VMC charts."""
import tempfile,csv
from pathlib import Path
import numpy as np
from test_slater_symmetry import setup
from fullpf_symmetry import projectors
from slater_projected import SlaterSampler
from slater_correlations import measure

def test_mixing():
    t,u,_=setup(6)
    for mode,real in (('off',False),('gamma',True),('1/2,0',False)):
        sec=projectors(t.g,mode,'none',real,.31 if real else 0.)
        x,logs,_=SlaterSampler(t,sec,2026,4,12).draw(u,32,4,1)
        with tempfile.TemporaryDirectory() as tmp:
            values={}
            for kind in ('native','direct','embedding'):
                dest=Path(tmp)/kind;dest.mkdir()
                obs=measure(t,u,x,logs,sec,dest,4,kind)
                rows=list(csv.DictReader((dest/'competition_structure.csv').open()))
                assert not any('mixing_mean_mismatch' in k for r in rows for k in r if r[k])
                for field in ('competition_LC_same_gamma_ess','competition_LC_opposite_intertriangle_gamma_rhat',
                              'competition_CO_full_intertriangle_qmax_ess','competition_CDW_full_qmax_rhat'):
                    assert field in obs and obs[field] is not None,field
                values[kind]=obs
            ref=values['direct']
            for kind in ('native','embedding'):
                obs=values[kind]
                for key,v in ref.items():
                    if key.startswith('competition_') and key.endswith(('_ess','_rhat','_gamma')):
                        assert key in obs
                        if v is not None:np.testing.assert_allclose(obs[key],v,rtol=1e-7,atol=1e-8)
            print(mode,'TR',real,'LC opposite intertriangle exact frame ESS',
                  ref['competition_LC_opposite_intertriangle_gamma_ess'],
                  'Rhat',ref['competition_LC_opposite_intertriangle_gamma_rhat'],flush=True)
if __name__=='__main__':test_mixing()
