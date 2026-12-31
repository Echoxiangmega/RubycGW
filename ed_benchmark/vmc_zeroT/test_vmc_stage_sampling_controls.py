"""Raw-only sampling overrides never leak into the projected stage."""
from types import SimpleNamespace
import run_slater_symmetry_vscan as s
import run_periodic72_hybrid_vscan as p

def test_controls():
    a=s.parser().parse_args(['--micro','124','--thin','2','--raw-micro','55','--raw-thin','1','--sr-mixed-iterations','300','--raw-sr-mixed-iterations','0'])
    assert (s.stage_options(a,'raw').micro,s.stage_options(a,'raw').thin)==(55,1)
    assert (s.stage_options(a,'sector_vap').micro,s.stage_options(a,'sector_vap').thin)==(124,2)
    assert (a.micro,a.thin)==(124,2)
    assert s.stage_options(a,'raw').sr_mixed_iterations==0
    assert s.stage_options(a,'sector_vap').sr_mixed_iterations==300
    b=SimpleNamespace(opts=dict(micro=124,thin=2,sr_mixed_iterations=300),raw_samples=128,raw_lr=None,raw_shift=None,
                      raw_control='energy',raw_burn_steps=6,raw_micro=55,raw_thin=1,raw_sr_mixed_iterations=0)
    assert (p.namespace(b,'raw',2,0).micro,p.namespace(b,'raw',2,0).thin)==(55,1)
    assert (p.namespace(b,'point',2,0).micro,p.namespace(b,'point',2,0).thin)==(124,2)
    assert not hasattr(p.namespace(b,'raw',2,0),'sr_mixed_iterations')
    assert p.namespace(b,'point',2,0).sr_mixed_iterations==300
    assert b.opts==dict(micro=124,thin=2,sr_mixed_iterations=300)
    del b.raw_micro,b.raw_thin,b.raw_sr_mixed_iterations
    assert (p.namespace(b,'raw',2,0).micro,p.namespace(b,'raw',2,0).thin)==(124,2)
    a=s.parser().parse_args(['--sr-parameter-row-rank','64','--raw-sr-parameter-row-rank','0'])
    assert s.stage_options(a,'raw').sr_parameter_row_rank==0
    assert s.stage_options(a,'sector_vap').sr_parameter_row_rank==64
    b.opts['sr_parameter_row_rank']=64;b.raw_sr_parameter_row_rank=0
    assert not hasattr(p.namespace(b,'raw',2,0),'sr_parameter_row_rank')
    assert p.namespace(b,'point',2,0).sr_parameter_row_rank==64
    del b.raw_sr_parameter_row_rank
    assert p.namespace(b,'raw',2,0).sr_parameter_row_rank==64
    print('Raw and VAP sampling controls independent; unset legacy behaviour unchanged',flush=True)
if __name__=='__main__':test_controls()
