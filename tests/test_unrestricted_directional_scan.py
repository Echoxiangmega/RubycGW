"""Directional continuation must carry parameters, stop on partial points,
and resume the same branch without silently changing its initial state.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ed_benchmark/vmc_zeroT'))
from run_unrestricted_vmc import build_v_values,resolve_arguments,check_resume_settings


@pytest.mark.parametrize('direction,expected',[('up',[.5,.7,.9,1.]),('down',[1.,.9,.7,.5])])
def test_inclusive_grid_and_direction(direction,expected):
    a = dict(V_min=.5,V_max=1.,V_step=.2,direction=direction)
    assert build_v_values(a)==expected
    assert build_v_values(dict(V_values=[.9,.5,.7,.5],direction=direction))==sorted([.5,.7,.9],reverse=direction=='down')
    default = build_v_values(dict(default_v_range=[.5,3.5,.2]))
    assert len(default)==16 and default[0]==.5 and default[-1]==3.5


@pytest.mark.parametrize('a',[
    dict(V_min=0,V_max=1,V_step=0),dict(V_min=1,V_max=0,V_step=.1),
    dict(V_min=0),dict(V_values=[1],V_step=.2),dict(V_values=[float('nan')]),
    dict(V_values=[1.,1.0000001]),
])
def test_bad_scan_inputs(a):
    with pytest.raises(ValueError):
        build_v_values(a)


def run_scan(out,*args):
    cmd = [sys.executable,str(ROOT/'ed_benchmark/vmc_zeroT/run_unrestricted_supercell.py'),
           '--output',str(out),*args]
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    return subprocess.run(cmd,cwd=ROOT,env=env,check=True,capture_output=True,text=True).stdout


def quick_options(direction):
    return ['--L1','1','--L2','1','--nf','2','--direction',direction,
            '--V-min','.5','--V-max','.9','--V-step','.2','--seeds','random_pair',
            '--steps','2','--samples','16','--eval-samples','16','--chains','4',
            '--burn','1','--eval-burn','1','--thin','1','--pair-samples','0',
            '--backflow','none','--chunk-size','16']


@pytest.mark.parametrize('direction',['up','down'])
def test_real_cli_continuation_and_resume(tmp_path,direction):
    out = tmp_path/direction
    run_scan(out,*quick_options(direction))
    rows = list(csv.DictReader((out/'branch_scan.csv').open()))
    values = [.5,.7,.9] if direction=='up' else [.9,.7,.5]
    assert [float(r['V']) for r in rows]==values
    params = []
    for k,row in enumerate(rows):
        path = Path(row['run_dir'])
        with np.load(path/'initial_params.npz') as z:
            initial = z['theta'].copy()
        with np.load(path/'final_params.npz') as z:
            final = z['theta'].copy()
        params.append(final)
        config = json.loads((path/'config.json').read_text())
        if k:
            np.testing.assert_array_equal(initial,params[k-1])
            assert float(row['warm_start_V'])==values[k-1]
            assert row['initial_parameter_sha256']==rows[k-1]['final_parameter_sha256']
            assert config['warm_start_parameter_sha256']==hashlib.sha256(initial.tobytes()).hexdigest()
        else:
            assert config.get('warm_start') is None
        with np.load(path/'checkpoint.npz') as z:
            assert int(z['bfgs_steps'])<=2
    # Simulate interrupted final evaluation: checkpoint exists, summary absent.
    last = Path(rows[-1]['run_dir'])
    (last/'summary.json').unlink()
    text = run_scan(out,'--resume')
    assert 'final evaluation after 2 steps' in text
    for row,original in zip(rows,params):
        with np.load(Path(row['run_dir'])/'final_params.npz') as z:
            np.testing.assert_array_equal(z['theta'],original)
    settings = json.loads((out/'settings.json').read_text())
    assert settings['V_values']==values and settings['scan_mode']=='continuation'
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_scan(out,'--resume','--direction','up' if direction=='down' else 'down')
    assert 'incompatible settings' in err.value.stderr
    # A changed per-point budget cannot silently invalidate descendants.
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_scan(out,'--resume','--steps','3')
    assert 'downstream V states' in err.value.stderr


def test_partial_point_stops_scan_and_independent_mode(tmp_path):
    out = tmp_path/'partial'
    text = run_scan(out,*quick_options('down'),'--time-budget','0.000001')
    assert '[paused]' in text
    rows = list(csv.DictReader((out/'branch_scan.csv').open()))
    assert len(rows)==1 and float(rows[0]['V'])==.9 and int(rows[0]['steps_completed'])==1
    run_scan(out,'--resume','--time-budget','30')
    rows = list(csv.DictReader((out/'branch_scan.csv').open()))
    assert len(rows)==3 and all(int(r['steps_completed'])==2 for r in rows)
    out = tmp_path/'independent'
    run_scan(out,*quick_options('up'),'--scan-mode','independent')
    rows = list(csv.DictReader((out/'branch_scan.csv').open()))
    assert len({r['initial_parameter_sha256'] for r in rows})==1
    assert all(not r['warm_start'] for r in rows)


def test_old_settings_stay_independent(tmp_path):
    saved = dict(V_values=[.5,.7],steps=2)
    (tmp_path/'settings.json').write_text(json.dumps(saved))
    args = resolve_arguments(['--resume','--output',str(tmp_path)])
    assert args['scan_mode']=='independent'
    check_resume_settings(saved,dict(saved,scan_mode='independent',direction='up'))
    with pytest.raises(ValueError,match='incompatible'):
        check_resume_settings(saved,dict(saved,scan_mode='continuation'))


@pytest.mark.parametrize('explicit',[False,True])
def test_slurm_direction_range_and_output_isolation(tmp_path,explicit):
    srun = tmp_path/'srun'
    srun.write_text('#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    srun.chmod(0o755)
    env = {k:v for k,v in os.environ.items() if k not in
           ('V','V_VALUES','V_MIN','V_MAX','V_STEP','SEED','OUT_ROOT','CONDA_BASE','SLURM_ARRAY_TASK_ID')}
    env.update(PATH=str(tmp_path)+os.pathsep+env['PATH'],REPO=str(ROOT),
               OUT_ROOT=str(tmp_path/'results'),DIRECTION='down',SWEEP_SIZE='16')
    if explicit:
        env['V_VALUES']='1 1.5 2.5 4'
    else:
        env.update(V_MIN='0.5',V_MAX='3.5',V_STEP='0.2')
    script = ROOT/'ed_benchmark/vmc_zeroT/slurm_unrestricted_supercell_cpu.sh'
    result = subprocess.run(['bash',str(script)],env=env,check=True,capture_output=True,text=True)
    cmd = json.loads(result.stdout)
    assert cmd[cmd.index('--direction')+1]=='down'
    assert cmd[cmd.index('--sweep-size')+1]=='16'
    assert cmd[cmd.index('--scan-mode')+1]=='continuation'
    assert cmd[cmd.index('--schedule')+1]=='three-stage'
    assert cmd[cmd.index('--anchor-iter')+1]=='230'
    assert cmd[cmd.index('--cont-iter')+1]=='160'
    assert cmd[cmd.index('--train-samples-early')+1]=='1024'
    assert cmd[cmd.index('--train-samples-late')+1]=='2048'
    assert cmd[cmd.index('--train-samples-refine')+1]=='4096'
    assert cmd[cmd.index('--output')+1]==str(tmp_path/'results/continuation/down/seed_normal')
    if explicit:
        i = cmd.index('--V-values')
        assert cmd[i+1:i+5]==['1','1.5','2.5','4']
    else:
        assert cmd[cmd.index('--V-min')+1]=='0.5'
        assert cmd[cmd.index('--V-max')+1]=='3.5'
        assert cmd[cmd.index('--V-step')+1]=='0.2'
