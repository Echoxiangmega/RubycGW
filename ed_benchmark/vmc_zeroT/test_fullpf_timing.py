"""Read-only timing reports for raw, released and restricted training."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_fullpf_timing as report


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, history=json.dumps(rows), theta=np.array([None], dtype=object))


def step(n, times, probes=0, span=1):
    return dict(samples=n, probes=probes, correction_span=span, total_seconds=sum(times),
                **{k + '_seconds': v for k, v in zip(report.PARTS, times)})


def test_phases_and_read_only(tmp_path, capsys):
    f = tmp_path / 's001' / 'restricted_checkpoint' / 'checkpoint.npz'
    save(f, [step(64, [1, 2, 3, 4]), step(128, [3, 2, 1, 1]),
             step(128, [1, 10, 1, 1]), step(128, [2, 1, 1, 1], span=2)])
    save(tmp_path / 'pav' / 'checkpoint.npz', [])
    save(tmp_path / 'release' / 'checkpoint.npz', [step(64, [1, 2, 3, 4], probes=4)])
    before = f.read_bytes()
    assert report.main([str(tmp_path), '--last', '3']) == 0
    assert f.read_bytes() == before
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert len(rows) == 3
    assert rows[0]['probes'] == '4' and rows[0]['largest'] == 'control'
    a = rows[1]
    assert a['checkpoint'] == str(f.relative_to(tmp_path))
    assert a['largest'] == 'energy_gradient' and a['steps'] == '2'
    assert float(a['samples_per_s']) == pytest.approx(12.8)
    assert float(a['median_step_s']) == 10
    assert float(a['sampling_pct']) == 20
    assert float(a['energy_gradient_pct']) == 60
    assert rows[2]['correction_span'] == '2'


def test_incomplete_checkpoint_reports_failure(tmp_path, capsys):
    save(tmp_path / 'ok' / 'checkpoint.npz', [step(16, [1, 2, 1, 1])])
    save(tmp_path / 'bad' / 'checkpoint.npz', [step(32, [1, -1, 1, 3])])
    assert report.main([str(tmp_path)]) == 1
    out = capsys.readouterr()
    assert 'bad' in out.err and 'ok' in out.out


def test_single_and_empty(tmp_path, capsys):
    f = tmp_path / 'checkpoint.npz'
    save(f, [step(32, [1, 1, 2, 1])])
    assert report.main([str(f)]) == 0
    assert 'checkpoint.npz,32' in capsys.readouterr().out
    save(f, [])
    with pytest.raises(SystemExit):
        report.main([str(f)])
    with pytest.raises(SystemExit):
        report.main([str(f), '--last', '-1'])
