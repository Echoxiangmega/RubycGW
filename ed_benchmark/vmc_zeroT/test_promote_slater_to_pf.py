"""Exercise physical projected transfer, including nontrivial Bloch character."""
import tempfile
from pathlib import Path
import numpy as np
import run_slater_symmetry_vscan as d
from fullpf_symmetry import projectors
from slater_sector_seeds import plan
from momentum_stratified_seeds import initialize
from slater_periodic_chart import fold_seed
from promote_slater_to_pf import promote,from_plan
from remeasure_vmc_competitors import source
import json

def test_promote():
    with tempfile.TemporaryDirectory() as path:
        root=Path(path)
        for i,(seed,tr,phase) in enumerate((('random_0001',True,.31),('random_0005',False,0.))):
            a=d.parser().parse_args(['--L1','2','--L2','1','--nf','44','--output',str(root/f'case{i}'),
                '--chains','4','--threads','1','--sr-blas-threads','1','--raw-burn','0','--eval-burn','2','--micro','7',
                '--eval-thin','1','--eval-samples','16','--order-samples','8','--intermediate-order-samples','8'])
            t,cfg=d.make(a,seed,4.);target=plan(t.g,seed)
            u,info=initialize(t,target,.09,.5,2026)
            chart,tp=fold_seed(t,2,1,u);cfg['momentum_seed']=info
            cfg['bloch_counts']=chart.counts;cfg['bloch_supercell_q']=chart.total_q.tolist()
            sec=projectors(t.g,target['target_momentum'],target['target_point'],tr,phase)
            src=Path(a.output)/'source'
            d.stage(a,t,cfg,tp,sec,src,0,'sector_vap',chart=chart)
            row=source(dict(run_dir=str(src),V=4.,E_per_site=json.loads((src/'summary.json').read_text())['E_per_site']))
            planpath=root/f'plan{i}.json';planpath.write_text(json.dumps(dict(format='frozen_vmc_remeasurement_v1',candidates=[row])))
            assert from_plan(planpath,0)==src.resolve()
            invalid=root/f'bad_plan{i}.json';invalid.write_text(json.dumps(dict(format='frozen_vmc_remeasurement_v1',candidates=[dict(row,parameter_sha256='0'*64)])))
            try:from_plan(invalid,0)
            except ValueError:pass
            else:raise AssertionError('Stale source plan hash accepted')
            out,audit=promote(src,root/f'export{i}',threads=1,checks=8)
            assert audit['physical_projection']==sec.description()
            assert audit['source_restricted_chart'] and not audit['target_restricted_periodic72']
            assert audit['maximum_amplitude_ratio_error']<2e-8
            assert audit['maximum_local_energy_error']<2e-7
            # Idempotent, hash-verified export.
            _,again=promote(src,root/f'export{i}',threads=1,checks=8);assert again==audit
            alt,audit_alt=promote(src,root/f'export_alt{i}',threads=1,checks=8,occupied_rotation_seed=17)
            assert audit_alt['maximum_amplitude_ratio_error']<2e-8
            assert audit_alt['maximum_local_energy_error']<2e-7
            assert audit_alt['target_parameter_sha256']!=audit['target_parameter_sha256']
            _,again=promote(src,root/f'export_alt{i}',threads=1,checks=8,occupied_rotation_seed=17);assert again==audit_alt
            try:promote(src,root/f'export_alt{i}',threads=1,checks=8,occupied_rotation_seed=18)
            except ValueError:pass
            else:raise AssertionError('Changed embedding accepted in existing directory')
            print('alternate exact SO embedding',audit_alt['maximum_amplitude_ratio_error'],audit_alt['maximum_local_energy_error'],flush=True)
            q=chart.total_q
            if i==1:assert not np.allclose(q,0.)
            print(seed,'TR',tr,'supercell Q',q,'verified',audit['maximum_amplitude_ratio_error'],
                  audit['maximum_local_energy_error'],flush=True)
if __name__=='__main__':test_promote()
