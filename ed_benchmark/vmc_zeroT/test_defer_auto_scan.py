"""Deferring reports must not alter any persisted training option."""
from pathlib import Path
from unittest.mock import patch
from run_fullpf_symmetry_stages import scan,resolved

def test_report_deferral_runtime_only(monkeypatch,tmp_path):
    opts=resolved({})
    assert opts['auto_scan']
    opts_before=dict(opts)
    with patch('run_fullpf_symmetry_stages.run_cmd') as run:
        monkeypatch.delenv('FULLPF_DEFER_AUTO_SCAN',raising=False)
        scan(tmp_path,opts)
        assert [x.args[0] for x in run.call_args_list]==[
            'collect_fullpf_symmetry_stages.py','collect_fullpf_vap_scan.py']
        run.reset_mock()
        monkeypatch.setenv('FULLPF_DEFER_AUTO_SCAN','1')
        scan(tmp_path,opts)
        run.assert_not_called()
        assert opts==opts_before and resolved({})==opts_before
        monkeypatch.setenv('FULLPF_DEFER_AUTO_SCAN','0')
        scan(tmp_path,opts)
        assert run.call_count==2
        run.reset_mock()
        scan(tmp_path,dict(opts,auto_scan=False))
        run.assert_not_called()
