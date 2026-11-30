import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
HERE = REPO/'ed_benchmark/vmc_zeroT'
sys.path.insert(0,str(HERE))
from compare_pfaffian_depths import aggregate,verify_initial_states,check_settings,finished


def run_script(*args):
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    return subprocess.run([sys.executable,str(HERE/'compare_pfaffian_depths.py'),*map(str,args)],
                          check=True,capture_output=True,text=True,env=env)


def test_aggregation_and_initial_state_check():
    rows = [dict(V=3.5,depth=2,rng_seed=1,E=-2.,variance=.1,variance_per_site=.01,
                 training_peak_rss_mib=60.,initial_parameter_sha256='a',final_evaluation='exact_fixed_N_sum'),
            dict(V=3.5,depth=2,rng_seed=2,E=-4.,variance=.2,variance_per_site=.02,
                 training_peak_rss_mib=80.,initial_parameter_sha256='b',final_evaluation='exact_fixed_N_sum')]
    summary = aggregate(rows)[0]
    assert summary['E_mean'] == -3 and summary['n_runs']==2
    assert summary['E_std_across_rng'] == pytest.approx(2**.5)
    assert summary['training_peak_rss_mib_max']==80
    verify_initial_states(rows)
    with pytest.raises(AssertionError,match='different initial states'):
        verify_initial_states(rows+[dict(rows[0],depth=5,initial_parameter_sha256='wrong')])
    assert finished(dict(steps_completed=3,training_seconds=11.),100,10.)
    assert not finished(dict(steps_completed=3,training_seconds=9.),100,10.)
    saved=dict(steps=20,time_budget=None,depths=[2],rng_seeds=[1],samples=64)
    check_settings(saved,dict(saved,steps=30,depths=[2,5]))
    with pytest.raises(ValueError,match='incompatible'):
        check_settings(saved,dict(saved,samples=128))
    with pytest.raises(ValueError,match='switch budget mode'):
        check_settings(saved,dict(saved,time_budget=1.))


def test_cli_shares_ed_and_initial_states_and_resumes(tmp_path):
    run_script('--output',tmp_path,'--nf',2,'--mode','exact','--depths',2,3,
               '--rng-seeds',11,12,'--steps',4,'--samples',64,'--eval-samples',64,'--chains',8)
    rows = list(csv.DictReader((tmp_path/'depth_runs.csv').open()))
    assert len(rows)==4 and {int(r['depth']) for r in rows}=={2,3}
    verify_initial_states(rows)
    for r in rows:
        assert float(r['E_minus_ED'])>=-1e-9 and r['final_evaluation']=='exact_fixed_N_sum'
    assert len(list((tmp_path/'references').glob('*/reference.npz')))==1
    assert (tmp_path/'depth_report.md').exists()
    assert (tmp_path/'depth_comparison_V_3p5.png').exists()
    trace = tmp_path/'V_3p5/depth_2/rng_11/history.csv'
    before = trace.read_bytes()
    run_script('--resume','--output',tmp_path)
    assert trace.read_bytes()==before
    # Appending a depth retains the previous groups and shares the reference.
    run_script('--resume','--output',tmp_path,'--depths',5)
    assert len(list(csv.DictReader((tmp_path/'depth_runs.csv').open())))==6


def test_resume_does_not_reset_time_budget(tmp_path):
    run_script('--output',tmp_path,'--nf',2,'--no-ed','--depths',2,'--steps',20,
               '--time-budget',.001,'--samples',64,'--eval-samples',64,'--chains',8,
               '--burn',2,'--eval-burn',4,'--thin',1)
    run = tmp_path/'V_3p5/depth_2/rng_2026'
    with np.load(run/'checkpoint.npz') as z:
        theta = z['theta'].copy(); step = int(z['step'])
    assert step==1
    # Simulate an interruption after spending the budget but before the final
    # measurement/summary was committed. Resume must only finish measurement.
    (run/'summary.json').unlink()
    run_script('--resume','--output',tmp_path)
    with np.load(run/'checkpoint.npz') as z:
        assert int(z['step'])==step
        np.testing.assert_array_equal(z['theta'],theta)
    row = json.loads((run/'summary.json').read_text())
    assert row['steps_completed']==1
    report = list(csv.DictReader((tmp_path/'depth_runs.csv').open()))[0]
    assert report['stop_reason']=='time_budget'
