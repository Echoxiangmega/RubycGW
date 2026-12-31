from pathlib import Path
from tempfile import TemporaryDirectory
import json
from report_vmc_convergence import summarize
def test():
 with TemporaryDirectory() as d:
  p=Path(d);c=dict(steps=12,ansatz='slater',seed='lc_opposite',projection=None,V=4)
  rows=[dict(samples=8192,stage='refine',control='energy',E_per_site=-.3-.0001*i,reweighted_E_per_site=-.3002-.0001*i,accepted=True,ess_fraction=.99) for i in range(12)]
  (p/'summary.json').write_text(json.dumps(dict(steps_completed=12,E_per_site=-.3013,chain_error_per_site=.0001,energy_split_rhat=1.001,energy_ess_estimate=5000,eval_samples=8192)))
  x=summarize(p,c,rows,12);assert x['recommendation']=='energy_still_improving_consider_more_steps'
  bad=[dict(r,accepted=False) for r in rows];assert summarize(p,c,bad,12)['recommendation']=='check_rejections_lr_shift_or_sampling'
  warm=[dict(r,control='overlap') for r in rows];assert summarize(p,c,warm,12)['recommendation']=='overlap_warmup_not_energy_convergence'
  assert summarize(p,c,rows[:3],12)['recommendation']=='too_few_same_phase_steps'
  (p/'summary.json').write_text(json.dumps(dict(steps_completed=12,energy_split_rhat=1.2)))
  assert summarize(p,c,rows,12)['recommendation']=='check_validation_mixing_or_samples'
 print('PASS descriptive steps/overlap/mixing/rejection allocation checks')
if __name__=='__main__':test()
