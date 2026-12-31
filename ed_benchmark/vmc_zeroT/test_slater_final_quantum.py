"""Independent final-state symmetry diagnostics; read real checkpoints."""
import argparse, json, tempfile
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare,read
from run_slater_symmetry_vscan import parser,final_quantum

def replay(source_dir,output,threads=1):
    f=Path(source_dir);cfg=read(f/'config.json');rep=read(f/'summary.json')
    c=source(dict(run_dir=str(f),V=rep['V'],E_per_site=rep['E_per_site']))
    assert c['ansatz']=='slater'
    t,theta,sec,p=prepare(c,threads)
    a=parser().parse_args(['--threads',str(threads),'--chains','8','--quantum-samples','32',
        '--micro','55','--eval-burn','8','--raw-burn','8','--eval-thin','1'])
    target=dict(state=str(f),measurement=str(output))
    dest=Path(final_quantum(a,t,cfg,target));r=read(dest)
    assert r['sector']==p and r['measurement_config']['source_parameter_sha256']==c['parameter_sha256']
    assert r['measurement_config']['samples']==32
    for k,v in r['unitary_checks'].items():
        if v.get('sampled_residual_rms') is not None:
            assert v['sampled_residual_rms']<1e-7,(k,v)
    if p['time_reversal']:assert r['time_reversal']['real_gauge_residual_rms']<1e-9
    assert final_quantum(a,t,cfg,target)==str(dest)
    # A changed diagnostic budget creates its own non-overwriting record.
    a.quantum_samples=40
    out2=Path(final_quantum(a,t,cfg,target));assert out2!=dest and read(out2)['measurement_config']['samples']==40
    assert read(dest)==r
    a.quantum_samples=0;assert final_quantum(a,t,cfg,target) is None
    print(json.dumps(dict(source=str(f),physical_projection=p,computed_images=r['computed_images'],
        checks={k:v.get('sampled_residual_rms') for k,v in r['unitary_checks'].items()},
        tr_residual=r['time_reversal']['real_gauge_residual_rms'],independent_mc=r['independent_mc']),indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output',type=Path);p.add_argument('--threads',type=int,default=1);a=p.parse_args()
    if a.output:replay(a.source,a.output,a.threads)
    else:
        with tempfile.TemporaryDirectory() as tmp:replay(a.source,Path(tmp),a.threads)
