"""Check continuation, including the legacy parameter-only checkpoint format."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from run_unrestricted_vmc import worker,parser,resolve_arguments,check_resume_settings


def configuration(out,optimizer,steps,resume=False):
    args = vars(parser().parse_args([]))
    args.update(nf=2,ansatz='pfaffian',optimizer=optimizer,V=3.5,seed='random',
        run_dir=str(out),output=str(out),reference=None,steps=steps,samples=64,
        eval_samples=64,chains=8,burn=2,eval_burn=4,thin=1,chunk_size=32,
        bfgs_depth=2,resume=resume)
    return args


@pytest.mark.parametrize('optimizer',['bfgs','sr'])
def test_checkpoint_matches_uninterrupted_training(tmp_path,optimizer):
    full,split = tmp_path/'full',tmp_path/'split'
    worker(configuration(full,optimizer,4))
    worker(configuration(split,optimizer,2))
    original_trace = (split/'history.csv').read_text().splitlines()
    # A partial CSV write must not invalidate a complete atomic checkpoint.
    with (split/'history.csv').open('a') as f:
        f.write('incomplete,CSV,row\n')
    worker(configuration(split,optimizer,4,resume=True))
    with np.load(full/'final_params.npz') as a,np.load(split/'final_params.npz') as b:
        np.testing.assert_allclose(a['theta'],b['theta'],rtol=1e-12,atol=1e-12)
    for run in (full,split):
        with (run/'history.csv').open() as f:
            rows = list(csv.DictReader(f))
        assert [int(row['step']) for row in rows] == [0,1,2,3]
    summary = json.loads((split/'summary.json').read_text())
    assert summary['resumed_from_step'] == 2 and summary['steps_completed'] == 4
    assert summary['training_seconds'] >= float(next(csv.DictReader(original_trace))['elapsed_seconds'])
    events = json.loads((split/'resume_events.json').read_text())
    assert events[-1]['sampler_rng_restored'] and events[-1]['optimizer_history_restored']


def test_legacy_checkpoint_preserves_parameters_and_trace(tmp_path):
    worker(configuration(tmp_path,'sr',2))
    with np.load(tmp_path/'checkpoint.npz') as z:
        theta = z['theta'].copy()
    np.savez(tmp_path/'checkpoint.npz',theta=theta,step=2)
    prefix = list(csv.DictReader((tmp_path/'history.csv').open()))
    worker(configuration(tmp_path,'sr',3,resume=True))
    summary = json.loads((tmp_path/'summary.json').read_text())
    assert summary['resumed_from_step'] == 2 and summary['resumed_from_legacy_checkpoint']
    assert summary['training_cpu_seconds'] is None
    trace = list(csv.DictReader((tmp_path/'history.csv').open()))
    assert [int(row['step']) for row in trace] == [0,1,2]
    assert [float(r['E']) for r in trace[:2]] == [float(r['E']) for r in prefix]
    events = json.loads((tmp_path/'resume_events.json').read_text())
    assert events[-1]['legacy_parameters_only'] and not events[-1]['sampler_rng_restored']
    with np.load(tmp_path/'checkpoint.npz') as z:
        assert int(z['schema_version']) == 2 and int(z['step']) == 3


def test_resume_inherits_saved_settings_and_checks_changes(tmp_path):
    saved = configuration(tmp_path,'sr',300)
    saved.update(V_values=[3.5],samples=1024)
    saved.pop('resume');saved.pop('worker_config')
    (tmp_path/'settings.json').write_text(json.dumps(saved))
    args = resolve_arguments(['--resume','--output',str(tmp_path),'--cg-maxiter','400'])
    assert args['steps'] == 300 and args['V_values'] == [3.5]
    assert args['samples'] == 1024 and args['cg_maxiter'] == 400
    current = dict(saved,cg_maxiter=400,sr_shift=.1)
    check_resume_settings(saved,current)
    legacy = {k:v for k,v in saved.items() if not k.startswith(('anchor_shift','cont_shift'))}
    check_resume_settings(legacy,dict(current,anchor_shift=.1,anchor_shift_mid=.05,
        anchor_shift_refine=.02,cont_shift=.08,cont_shift_mid=.04,cont_shift_refine=.02,
        log_level='compact',sr_preconditioner='auto',sr_precondition_rank=64))
    with pytest.raises(ValueError,match='incompatible settings'):
        check_resume_settings(saved,dict(current,t1=-1.))
    check_resume_settings(saved,dict(current,sweep_size=None))
    with pytest.raises(ValueError,match='sweep_size'):
        check_resume_settings(saved,dict(current,sweep_size=16))


def test_solver_exception_preserves_last_step_and_rng(tmp_path,monkeypatch):
    import run_unrestricted_vmc as runner
    full,failed = tmp_path/'full',tmp_path/'failed'
    real_solve = runner.sr_direction
    calls = [0]
    def fail_on_third_call(*args,**kwargs):
        calls[0] += 1
        if calls[0] == 3:
            raise RuntimeError('forced CG failure after sampling')
        return real_solve(*args,**kwargs)
    monkeypatch.setattr(runner,'sr_direction',fail_on_third_call)
    with pytest.raises(RuntimeError,match='forced CG failure'):
        worker(configuration(failed,'sr',4))
    with np.load(failed/'checkpoint.npz') as z:
        assert int(z['step']) == 2
    assert not (failed/'summary.json').exists()
    monkeypatch.setattr(runner,'sr_direction',real_solve)
    worker(configuration(failed,'sr',4,resume=True))
    worker(configuration(full,'sr',4))
    with np.load(full/'final_params.npz') as a,np.load(failed/'final_params.npz') as b:
        np.testing.assert_allclose(a['theta'],b['theta'],rtol=1e-12,atol=1e-12)



def test_extended_checkpoint_prevents_stale_measurement(tmp_path):
    from measure_fullpf_order import read_parameters
    from analyze_fullpf_order import load_point
    from project_fullpf_mode import project
    import hashlib

    theta = np.array([1.,2.])
    digest = hashlib.sha256(theta.tobytes()).hexdigest()
    for tag in ('initial','final'):
        np.savez(tmp_path/(tag+'_params.npz'),theta=theta)
    summary = dict(initial_parameter_sha256=digest,final_parameter_sha256=digest,steps_completed=96)
    (tmp_path/'summary.json').write_text(json.dumps(summary))
    (tmp_path/'config.json').write_text('{}')
    assert read_parameters(tmp_path,False)[-1]==digest
    np.savez(tmp_path/'checkpoint.npz',step=96,theta=theta)
    assert read_parameters(tmp_path,False)[-1]==digest
    np.savez(tmp_path/'checkpoint.npz',step=115,theta=theta)
    assert read_parameters(tmp_path,True)[-1]==digest
    for call in (lambda: read_parameters(tmp_path,False),lambda: load_point(tmp_path),
                 lambda: project(tmp_path,[])):
        with pytest.raises(ValueError,match='checkpoint at step 115, final summary at step 96'):
            call()
    np.savez(tmp_path/'checkpoint.npz',step=96,theta=theta+1)
    with pytest.raises(ValueError,match='disagree'):
        read_parameters(tmp_path,False)


def test_worker_diagnoses_signal_and_exit_status():
    from run_unrestricted_vmc import worker_exit_description
    assert worker_exit_description(9)=='exit status 9'
    assert worker_exit_description(-15)=='SIGTERM'
    assert worker_exit_description(-12345)=='signal 12345'
