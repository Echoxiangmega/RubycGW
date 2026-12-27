"""Check assignment and output isolation with the actual array entry point."""
from pathlib import Path
import os
import subprocess
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
DRIVER=ROOT/'ed_benchmark/vmc_zeroT'
sys.path.insert(0,str(DRIVER))
from run_fullpf_only_vscan import shell_grid


def _plan(capsys,*extra,geometry='primitive'):
    sizes=['--L1','6','--L2','6'] if geometry=='primitive' else ['--L1','2','--L2','2']
    shell_grid(['--list-shell-grid','--geometry',geometry,*sizes,'--filling','11/36',
                '--seeds','normal','pair_e_k','lc_opposite','--random-seeds','0',*extra])
    return [line.split('\t') for line in capsys.readouterr().out.splitlines()]


def test_distinct_shell_indices_and_stable_array_lookup(capsys):
    flags=['--grid-draws','2','--grid-sectors','gamma','k','kprime']
    rows=_plan(capsys,*flags)
    assert len(rows)==18
    assert len({tuple(r[3:5]) for r in rows})==6
    for i,r in enumerate(rows):
        assert int(r[0])==i and int(r[1])==i%3 and r[-1]=='18'
        assert r[3:5]==rows[i//3*3][3:5]
    for i in (0,8,17):
        assert _plan(capsys,*flags,'--grid-index',str(i))==[rows[i]]
    alternate=_plan(capsys,'--grid-draws','2','--grid-sectors','kprime','gamma')
    assert [r[4] for r in rows if r[3]=='gamma']==[r[4] for r in alternate if r[3]=='gamma']
    for args in (['--grid-sectors','any','k'],['--grid-sectors','gamma','gamma'],
                 [*flags,'--grid-index','18'],['--grid-sectors','k','--grid-draws','-1']):
        with pytest.raises(SystemExit):
            _plan(capsys,*args)


def test_288_no_silent_sector_replacement(capsys):
    rows=_plan(capsys,'--grid-draws','0','--grid-sectors','gamma','k','kprime',geometry='fullpf72')
    assert len(rows)==18
    assert {r[3] for r in rows}=={'gamma'}
    assert {int(r[4]) for r in rows}==set(range(6))
    assert len(_plan(capsys,'--grid-draws','0','--grid-sectors','any',geometry='fullpf72'))==270
    with pytest.raises(SystemExit):
        _plan(capsys,'--grid-sectors','k','kprime',geometry='fullpf72')


def test_script_maps_grid_id_to_seed_index_and_unique_root(tmp_path):
    # Replace the scheduler launch with argument inspection. The lookup is real.
    stub=tmp_path/'srun'
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    stub.chmod(0o755)
    env=dict(PATH=f"{tmp_path}:{os.environ['PATH']}",SLURM_JOB_ID='dry-run',FILLING='13/36',
             OUT_ROOT=str(tmp_path/'result'),SHELL_GRID='gamma',SHELL_DRAWS='0',
             PRESET_SEEDS='normal lc_opposite',RANDOM_SEEDS='0',
             SLURM_ARRAY_TASK_ID='9',BLAS_THREADS='1',OPENBLAS_NUM_THREADS='1')
    cmd=['bash',str(DRIVER/'slurm_fullpf_only_cpu.sh')]
    p=subprocess.run(cmd,cwd=ROOT,env=env,check=True,capture_output=True,text=True)
    lines=p.stdout.splitlines()
    def arg(key):
        return lines[lines.index(key)+1]
    assert arg('--seed-index')=='1' and arg('--shell-sector')=='gamma' and arg('--shell-index')=='4'
    assert arg('--output')==str(tmp_path/'result/shellgamma_4/continuation/down/seed_lc_opposite')
    assert not (tmp_path/'result').exists()
    p=subprocess.run(cmd,cwd=ROOT,env=dict(env,PLAN_ONLY='1'),check=True,capture_output=True,text=True)
    assert p.stdout.splitlines()[9].split()==['9','1','lc_opposite','gamma','4','12']
    p=subprocess.run(cmd,cwd=ROOT,env=dict(env,SHELL_SECTOR='k'),capture_output=True,text=True)
    assert p.returncode==2
