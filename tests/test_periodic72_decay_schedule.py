"""Stepped LR boundaries, legacy isolation, real worker and resume checks."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'ed_benchmark/vmc_zeroT'))
import run_unrestricted_vmc as runner
import run_periodic72_decay_vscan as entry
from run_periodic72_vscan import production_parser as legacy_parser
from periodic72_decay_schedule import DECAY_DEFAULTS
from unrestricted_schedule import point_schedule, training_phase, validate_schedule
from unrestricted_ansatz import Metropolis


def args():
    return vars(entry.production_parser().parse_args([]))


def test_five_segments_and_major_phase_boundaries():
    a = args()
    validate_schedule(a)
    for anchor in (True, False):
        p = dict(a, **point_schedule(a, anchor))
        bounds = [0, *p['phase_switches'], p['steps']]
        for index in range(4):
            trace = [training_phase(p, k) for k in range(bounds[index], bounds[index+1])]
            levels = sorted({r['lr_decay_index'] for r in trace})
            assert levels == ([0, 1, 2, 3, 4] if index in (1, 2) else [0])
            assert {r['stage_index'] for r in trace} == {index+1}
            for offset, row in enumerate(trace):
                assert row['learning_rate'] == pytest.approx(
                    p['phase_learning_rates'][index]*.8409**row['lr_decay_index'])
                assert row['stage_bfgs_reset'] == (index > 0 and offset == 0)
        assert training_phase(p, bounds[3]-1)['lr_decay_multiplier'] == pytest.approx(.500008526066096)
        assert training_phase(p, bounds[2])['lr_decay_index'] == 0


def test_nondivisible_and_invalid_settings():
    a = dict(args(), anchor_iter=16, anchor_switch1=1, anchor_switch2=8, anchor_switch3=15)
    validate_schedule(a)
    assert [training_phase(a, k)['lr_decay_index'] for k in range(1, 8)] == [0, 0, 1, 2, 2, 3, 4]
    for change in (dict(lr_decay_parts=0), dict(lr_decay_parts=2.5),
                   dict(lr_decay_factor=0), dict(lr_decay_factor=1.1),
                   dict(lr_decay_factor=float('nan')), dict(lr_decay_factor=1e-200),
                   dict(cont_switch2=52), dict(anchor_switch1=0)):
        with pytest.raises(ValueError):
            validate_schedule(dict(a, **change))


def test_dedicated_resolver_and_resume_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'parser', entry.production_parser)
    a = entry.resolve_decay_arguments(['--anchor-switch2', '250'])
    assert a['schedule'] == 'four-stage-decay'
    assert 'periodic72_decay_' in str(a['output'])
    assert legacy_parser().parse_args([]).schedule == 'three-stage'
    assert runner.parser is entry.production_parser
    saved = dict(a, output=str(tmp_path), lr_decay_factor=.9)
    saved.pop('resume'); saved.pop('worker_config')
    (tmp_path/'settings.json').write_text(json.dumps(saved))
    inherited = entry.resolve_decay_arguments(['--resume', '--output', str(tmp_path)])
    assert inherited['lr_decay_factor'] == .9
    runner.check_resume_settings(saved, inherited)
    with pytest.raises(ValueError, match='incompatible settings'):
        runner.check_resume_settings(saved, dict(inherited, lr_decay_factor=.8))
    with pytest.raises(ValueError, match='incompatible settings'):
        runner.check_resume_settings(dict(saved, schedule='four-stage'), inherited)


def worker_config(path, factor=.8409):
    a = vars(runner.parser().parse_args([]))
    a.update(DECAY_DEFAULTS)
    a.update(geometry='primitive', nf=2, ansatz='pfaffian', optimizer='sr', V=1.5,
             seed='random_pair', run_dir=str(path), output=str(path), reference=None,
             anchor_iter=10, anchor_switch1=2, anchor_switch2=6, anchor_switch3=8,
             cont_iter=10, cont_switch1=2, cont_switch2=6, cont_switch3=8,
             lr_decay_parts=2, lr_decay_factor=factor, chains=2,
             train_samples_early=8, train_samples_late=8,
             train_samples_transition=8, train_samples_refine=8,
             eval_samples=8, burn=1, eval_burn=1, thin=1, chunk_size=8,
             resume=False, measure_orders=False, kernel_backend='numpy', sweep_size=1, bfgs_depth=5)
    a.update(point_schedule(a, True))
    return a


def assert_checkpoint_equal(a, b):
    with np.load(a/'checkpoint.npz') as x, np.load(b/'checkpoint.npz') as y:
        np.testing.assert_array_equal(x['theta'], y['theta'])
        np.testing.assert_array_equal(x['sampler_occ'], y['sampler_occ'])
        assert str(x['sampler_rng_json']) == str(y['sampler_rng_json'])


def test_factor_one_is_identical_to_original_optimizer(tmp_path):
    new, old = tmp_path/'new', tmp_path/'old'
    runner.worker(worker_config(new, 1.))
    runner.worker(dict(worker_config(old, 1.), schedule='four-stage'))
    assert_checkpoint_equal(new, old)


@pytest.mark.parametrize('after', [3, 4, 6])
def test_resume_inside_segment_at_decay_and_at_major_boundary(tmp_path, monkeypatch, after):
    full, split = tmp_path/'full', tmp_path/'split'
    runner.worker(worker_config(full))
    draw = Metropolis.draw
    count = [0]
    def interrupt(self, *a, **kw):
        count[0] += 1
        if count[0] == after+1:
            raise RuntimeError('decay interruption')
        return draw(self, *a, **kw)
    monkeypatch.setattr(Metropolis, 'draw', interrupt)
    with pytest.raises(RuntimeError, match='decay interruption'):
        runner.worker(worker_config(split))
    monkeypatch.setattr(Metropolis, 'draw', draw)
    runner.worker(dict(worker_config(split), resume=True))
    assert_checkpoint_equal(full, split)
    rows = list(csv.DictReader((split/'history.csv').open()))
    assert [float(r['learning_rate']) for r in rows] == [training_phase(worker_config(split), k)['learning_rate'] for k in range(10)]
    summary = json.loads((split/'summary.json').read_text())
    assert summary['lr_decay_parts'] == 2 and summary['lr_decay_stage_indices'] == [2, 3]


def test_shell_forwards_controls_and_separate_output(tmp_path):
    bindir = tmp_path/'bin'; bindir.mkdir()
    capture = tmp_path/'args.json'
    stub = bindir/'python'
    stub.write_text('#!'+sys.executable+'\nimport json,os,sys\n'
                    'if "--list-seeds" in sys.argv: print("0\\tnormal")\n'
                    'else:\n with open(os.environ["CAPTURE"],"w") as f: json.dump(sys.argv[1:],f)\n')
    stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith((
        'SLURM_', 'ANCHOR_', 'CONT_', 'TRAIN_SAMPLES_', 'SR_SHIFT', 'CONDA_BASE',
        'SCHEDULE', 'OUT_ROOT', 'RESUME', 'LR_DECAY_', 'V_', 'V_VALUES'))}
    env.pop('V', None)
    env.update(PATH=str(bindir)+os.pathsep+env['PATH'], CAPTURE=str(capture), REPO=str(ROOT),
               PRESET_SEEDS='normal', RANDOM_SEEDS='0', LR_DECAY_FACTOR='.85', LR_DECAY_PARTS='4',
               ANCHOR_LR_MID='.025', CONT_SHIFT_TRANSITION='.04')
    subprocess.run(['bash', str(ROOT/'ed_benchmark/vmc_zeroT/slurm_periodic72_decay_cpu.sh')],
                   cwd=ROOT, env=env, check=True, capture_output=True, text=True)
    actual = json.loads(capture.read_text())
    value = lambda flag: actual[actual.index(flag)+1]
    assert actual[1].endswith('run_periodic72_decay_vscan.py')
    assert value('--schedule') == 'four-stage-decay'
    assert value('--lr-decay-factor') == '.85' and value('--lr-decay-parts') == '4'
    assert value('--anchor-lr-mid') == '.025' and value('--cont-shift-transition') == '.04'
    assert 'periodic72_decay_' in value('--output')
    assert value('--direction') == 'down' and value('--eval-samples') == '16384'


def test_real_periodic_cli_sweep_and_resume(tmp_path):
    out = tmp_path/'scan'
    cmd = [sys.executable, str(ROOT/'ed_benchmark/vmc_zeroT/run_periodic72_decay_vscan.py'),
           '--output', str(out), '--L1', '1', '--L2', '1', '--nf', '2',
           '--seeds', 'random_pair', '--random-seeds', '0', '--V-values', '1.5', '1.7',
           '--chains', '2', '--eval-samples', '8', '--burn', '1', '--eval-burn', '1',
           '--thin', '1', '--sweep-size', '1', '--pair-samples', '0', '--kernel-backend', 'numpy']
    for prefix in ('anchor', 'cont'):
        cmd += [f'--{prefix}-iter', '12', f'--{prefix}-switch1', '1',
                f'--{prefix}-switch2', '6', f'--{prefix}-switch3', '11']
    for name in ('early', 'late', 'transition', 'refine'):
        cmd += [f'--train-samples-{name}', '8']
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout+result.stderr
    assert (out/'decay_branch_scan.csv').exists()
    summaries = sorted(out.glob('V_*/pfaffian/random_pair/sr/summary.json'))
    assert len(summaries) == 2
    data = [json.loads(p.read_text()) for p in summaries]
    anchor = next(s for s in data if s['point_role'] == 'anchor')
    cont = next(s for s in data if s['point_role'] == 'continuation')
    assert cont['initial_parameter_sha256'] == anchor['final_parameter_sha256']
    for path in summaries:
        rows = list(csv.DictReader(path.with_name('history.csv').open()))
        assert [int(r['lr_decay_index']) for r in rows] == [0, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0]
        assert len({r['stage'] for r in rows}) == 4
    target = next(p for p in summaries if json.loads(p.read_text())['point_role'] == 'continuation')
    theta = np.load(target.with_name('final_params.npz'))['theta'].copy()
    target.unlink()  # Force final evaluation from the completed checkpoint.
    result = subprocess.run(cmd+['--resume'], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout+result.stderr
    np.testing.assert_array_equal(theta, np.load(target.with_name('final_params.npz'))['theta'])
