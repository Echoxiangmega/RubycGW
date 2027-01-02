"""Actual small completed sector benchmark: full vs explicitly interim analysis."""
import os,sys,time,subprocess,json,hashlib
from pathlib import Path
repo=Path(sys.argv[1]).resolve();root=Path(sys.argv[2]).resolve();out=Path(sys.argv[3]).resolve()
script=repo/'ed_benchmark'/'vmc_zeroT'/'slurm_analyze_fullpf_symmetry_cpu.sh'
env=dict(os.environ,REPO=str(repo),OUT_ROOT=str(root),CONDA_BASE='',PLOT_WORKERS='1',SLURM_CPUS_PER_TASK='1',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(root/'mplconfig'))
# bash launcher resolves python from PATH, use this test's interpreter
env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env.get('PATH','')
ref=None;prior_paths=None;rows=[]
for i,mode in enumerate(('full','quick','quick','full')):
    st=time.perf_counter();log=out.with_name(out.stem+f'_{i}.log')
    with log.open('w') as f:subprocess.run(['bash',str(script)],env=dict(env,ANALYSIS_MODE=mode),stdout=f,stderr=subprocess.STDOUT,check=True)
    wall=time.perf_counter()-st
    scan=root/'scan'
    names=('correlation_scan.csv','lowest_energy_scan.csv','energy_vs_order_all_V.png')
    files={str(p.relative_to(scan)):hashlib.sha256(p.read_bytes()).hexdigest() for p in scan.rglob('*') if p.is_file() and p.name in names}
    assert any(k.endswith('correlation_scan.csv') for k in files),'No completed correlation data in benchmark'
    assert any(k.endswith('energy_vs_order_all_V.png') for k in files),'No energy/order scatter'
    paths={str(p.relative_to(scan)):p.stat().st_mtime_ns for p in (scan/'symmetry_paths').rglob('*.png')}
    assert paths,'No symmetry trajectory plots in full analysis fixture'
    if ref is None:ref=files
    assert files==ref,'Quick and full selected energy/order files differ'
    if mode=='quick':
        assert paths==prior_paths,'Quick erroneously regenerated stage trajectories'
    prior_paths=paths
    row=dict(mode=mode,wall=wall,core_files=len(files),trajectory_plots=len(paths),equal=True);print(row,flush=True);rows.append(row)
out.write_text(json.dumps(rows,indent=2))
