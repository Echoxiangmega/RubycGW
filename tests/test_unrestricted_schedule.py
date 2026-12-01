"""Three-stage samples/LR, anchor budgets, and exact checkpoint continuation."""
import csv
import json
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ed_benchmark/vmc_zeroT'))
from unrestricted_schedule import point_schedule,training_phase,validate_schedule,SCHEDULE_DEFAULTS
from run_unrestricted_vmc import parser,worker,resolve_arguments
from unrestricted_ansatz import Metropolis


def config(path):
    a = vars(parser().parse_args([]))
    a.update(schedule='three-stage',anchor_iter=6,anchor_switch1=2,anchor_switch2=4,
        cont_iter=3,cont_switch1=1,cont_switch2=2,
        train_samples_early=8,train_samples_late=16,train_samples_refine=32,
        anchor_lr=.03,anchor_lr_mid=.015,anchor_lr_refine=.005,
        nf=2,ansatz='pfaffian',optimizer='bfgs',V=1.5,seed='random_pair',
        run_dir=str(path),output=str(path),reference=None,bfgs_depth=5,chains=4,
        eval_samples=16,burn=1,eval_burn=1,thin=1,chunk_size=16,resume=False)
    a.update(point_schedule(a,True))
    return a


def test_default_budgets_switches_and_samples():
    a = dict(SCHEDULE_DEFAULTS,schedule='three-stage',steps=100,samples=512,learning_rate=.05,chains=16)
    validate_schedule(a)
    anchor,cont = point_schedule(a,True),point_schedule(a,False)
    assert (anchor['steps'],anchor['phase_switches'])==(230,[80,180])
    assert (cont['steps'],cont['phase_switches'])==(160,[50,120])
    assert [training_phase(anchor,k)['train_samples'] for k in (0,79,80,179,180,229)]==[1024,1024,2048,2048,4096,4096]
    assert [training_phase(cont,k)['learning_rate'] for k in (0,49,50,119,120,159)]==[.015,.015,.0075,.0075,.003,.003]
    assert training_phase(anchor,80)['stage_bfgs_reset']
    assert not training_phase(anchor,81)['stage_bfgs_reset']
    for change in (dict(anchor_switch1=181),dict(cont_iter=10),
                   dict(train_samples_late=1025),dict(anchor_lr_refine=0)):
        with pytest.raises(ValueError):validate_schedule(dict(a,**change))


def test_stage_shifts_inherit_global_and_select_anchor_or_continuation():
    a = dict(SCHEDULE_DEFAULTS,schedule='three-stage',sr_shift=.07,
        steps=100,samples=512,learning_rate=.05,chains=16,
        anchor_shift=.1,anchor_shift_refine=.02,cont_shift_mid=.03)
    validate_schedule(a)
    anchor,cont = point_schedule(a,True),point_schedule(a,False)
    assert anchor['phase_sr_shifts']==[.1,.07,.02]
    assert cont['phase_sr_shifts']==[.07,.03,.07]
    assert [training_phase(anchor,k)['sr_shift'] for k in (0,80,180)]==[.1,.07,.02]
    for change in (dict(anchor_shift=0),dict(cont_shift_refine=float('nan'))):
        with pytest.raises(ValueError,match='SR shifts'):validate_schedule(dict(a,**change))


def test_sr_stage_shifts_reach_solver_and_compact_log(tmp_path,capsys):
    a = dict(config(tmp_path),optimizer='sr',log_level='compact',
        anchor_shift=.1,anchor_shift_mid=.05,anchor_shift_refine=.02)
    a.update(point_schedule(a,True))
    worker(a)
    rows = list(csv.DictReader((tmp_path/'history.csv').open()))
    assert [float(r['sr_shift_requested']) for r in rows]==[.1,.1,.05,.05,.02,.02]
    log = capsys.readouterr().out
    energy_lines = [line for line in log.splitlines() if line.startswith('[pfaffian/sr/')]
    assert len(energy_lines)==6 and all('E=' in line and '+/-' in line for line in energy_lines)
    assert '[line-search]' not in log and '[SR solve' not in log and '[step]' not in log


@pytest.mark.parametrize('after',[2,3])
def test_resume_matches_at_boundary_and_inside_stage(tmp_path,monkeypatch,after):
    full,split = tmp_path/'full',tmp_path/'split'
    worker(config(full))
    original = Metropolis.draw
    count = [0]
    def interrupted(self,*args,**kwargs):
        count[0] += 1
        if count[0]==after+1:
            raise RuntimeError('forced sampler interruption')
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Metropolis,'draw',interrupted)
    with pytest.raises(RuntimeError,match='forced sampler'):
        worker(config(split))
    with np.load(split/'checkpoint.npz') as z:assert int(z['step'])==after
    monkeypatch.setattr(Metropolis,'draw',original)
    worker(dict(config(split),resume=True))
    with np.load(full/'final_params.npz') as a,np.load(split/'final_params.npz') as b:
        np.testing.assert_array_equal(a['theta'],b['theta'])
    rows = list(csv.DictReader((split/'history.csv').open()))
    assert [r['stage'] for r in rows]==['early','early','late','late','refine','refine']
    assert [int(r['train_samples']) for r in rows]==[8,8,16,16,32,32]
    assert [float(r['learning_rate']) for r in rows]==[.03,.03,.015,.015,.005,.005]
    assert [r['stage_bfgs_reset'] for r in rows]==['False','False','True','False','True','False']


@pytest.mark.parametrize('direction,mode',[('up','continuation'),('down','continuation'),('up','independent')])
def test_cli_anchor_and_continuation_budgets(tmp_path,direction,mode):
    out = tmp_path/direction
    cmd = [sys.executable,str(ROOT/'ed_benchmark/vmc_zeroT/run_unrestricted_supercell.py'),
        '--output',str(out),'--L1','1','--L2','1','--nf','2','--seeds','random_pair',
        '--V-values','.5','.7','--direction',direction,'--scan-mode',mode,'--schedule','three-stage',
        '--anchor-iter','4','--anchor-switch1','1','--anchor-switch2','3',
        '--cont-iter','3','--cont-switch1','1','--cont-switch2','2',
        '--train-samples-early','8','--train-samples-late','12','--train-samples-refine','16',
        '--eval-samples','16','--chains','4','--burn','1','--eval-burn','1',
        '--thin','1','--sweep-size','1','--pair-samples','0','--backflow','none','--chunk-size','16']
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    subprocess.run(cmd,cwd=ROOT,env=env,check=True,capture_output=True,text=True)
    rows = list(csv.DictReader((out/'branch_scan.csv').open()))
    budgets = [4,3] if mode=='continuation' else [4,4]
    assert [int(r['steps_completed']) for r in rows]==budgets
    assert all(int(r['sweep_size'])==1 for r in rows)
    assert [r['point_role'] for r in rows]==(['anchor','continuation'] if mode=='continuation' else ['anchor','anchor'])
    assert [float(r['V']) for r in rows]==([.5,.7] if direction=='up' else [.7,.5])
    sample_plans = ([8,12,12,16],[8,12,16] if mode=='continuation' else [8,12,12,16])
    for row,expected in zip(rows,sample_plans):
        trace = list(csv.DictReader((Path(row['run_dir'])/'history.csv').open()))
        assert [int(r['train_samples']) for r in trace]==expected
    assert rows[1]['initial_parameter_sha256']==rows[0]['final_parameter_sha256' if mode=='continuation' else 'initial_parameter_sha256']
    last = Path(rows[-1]['run_dir'])
    (last/'summary.json').unlink()
    resumed = subprocess.run([cmd[0],cmd[1],'--resume','--output',str(out)],
        cwd=ROOT,env=env,check=True,capture_output=True,text=True)
    assert f'final evaluation after {budgets[-1]} steps' in resumed.stdout
    rows = list(csv.DictReader((out/'branch_scan.csv').open()))
    assert [int(r['steps_completed']) for r in rows]==budgets


def test_legacy_and_flat_cli_remain_constant(tmp_path):
    saved = dict(steps=5,samples=16,V_values=[.5],scan_mode='continuation',direction='up')
    (tmp_path/'settings.json').write_text(json.dumps(saved))
    a = resolve_arguments(['--resume','--output',str(tmp_path)])
    assert a['schedule']=='constant'
    assert point_schedule(a,False)['steps']==5
    a = resolve_arguments(['--anchor-steps','12','--anchor-switch1','4','--anchor-switch2','8'])
    assert a['schedule']=='three-stage' and a['anchor_iter']==12


