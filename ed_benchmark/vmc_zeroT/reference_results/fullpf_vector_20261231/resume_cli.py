"""Verify that a checkpoint saved by the baseline works in the new VAP CLI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def exclude_timing(obj):
    if isinstance(obj, dict):
        return {k: exclude_timing(v) for k, v in obj.items() if not k.endswith('_seconds')}
    if isinstance(obj, list):
        return [exclude_timing(v) for v in obj]
    return obj


def compare(first, second):
    with (np.load(first/'checkpoint.npz', allow_pickle=False) as a,
          np.load(second/'checkpoint.npz', allow_pickle=False) as b):
        if set(a.files)!=set(b.files) or a['step'].item()!=2:
            raise ValueError('Different or incomplete checkpoints')
        for key in a.files:
            if key=='history':
                x, y = (exclude_timing(json.loads(data[key].item())) for data in (a,b))
                if x!=y or len(x)!=2 or not all(row['full_sum'] and not row['probes'] for row in x):
                    raise ValueError('Training history or projection mismatch')
            else:
                np.testing.assert_array_equal(a[key], b[key])
        endpoint = hashlib.sha256(a['occ'].tobytes()).hexdigest()
    a, b = (exclude_timing(json.loads((path/'summary.json').read_text()))
            for path in (first,second))
    if a!=b or a['energy_method']!='complete' or a['steps_completed']!=2:
        raise ValueError('Independent validation mismatch')
    return dict(ns=a['Ns'],nf=a['Nf'],images=a['computed_projection_images'],
                steps=a['steps_completed'],accepted=a['updates'],endpoint=endpoint,
                final=a['final_parameter_sha256'],validation_samples=a['samples'],
                E_per_site=a['E_per_site'],chain_error_per_site=a['chain_error_per_site'],
                split_rhat=a['energy_split_rhat'],frames_per_chain=a['energy_chain_frames'])


def verify(base, new, out, jit_root, size=216):
    source,sector,chains = {
        216: ('fullpf_speed/hole_raw',['--momentum','gamma','--point','sg_E1','--tr'],32),
        288: ('fullpf_sector_speed/raw288',['--momentum','K','--point','lg_A1',
              '--release-periodic72','--release-jitter','.01','--release-seed','619'],16),
    }[size]

    def run(root, path, steps, resume=False):
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   OMP_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', BLIS_NUM_THREADS='1')
        if jit_root is not None:
            env['NUMBA_CACHE_DIR'] = str(jit_root.resolve()/(root.name+'jit'))
        argv = [sys.executable,'-u','run_fullpf_vap.py','reference_results/'+source,
                '--output',str(path),'--steps',str(steps),'--skip-before',
                *sector,'--control','energy',
                '--chains',str(chains),'--samples',str(chains*2),
                '--eval-samples',str(chains*4),'--eval-burn','2',
                '--burn','1','--thin','1','--eval-thin','1','--micro','124',
                '--balanced-probability','.4','--batch','64','--threads','3',
                '--sr-blas-threads','3','--seed','9031']
        if resume:
            argv.append('--resume')
        subprocess.run(argv, cwd=root.resolve()/'ed_benchmark/vmc_zeroT',
                       check=True, stdout=sys.stderr, env=env)

    run(base,out/'resumed',1)
    run(new,out/'resumed',2,True)
    run(new,out/'continuous',2)
    result = compare(out/'resumed',out/'continuous')
    if result['ns']!=size or result['images']!=size:
        raise ValueError('Unexpected test geometry or projected group size')
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--new',type=Path,required=True)
    parser.add_argument('--jit-root',type=Path)
    parser.add_argument('--size',type=int,choices=(216,288),default=216)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        result = verify(args.base,args.new,Path(work).resolve(),args.jit_root,args.size)
        print(json.dumps(result,sort_keys=True,allow_nan=False))
