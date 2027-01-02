"""Synthetic verified manifests: compare all serial/parallel CSV and PNG."""
import sys,os,time,subprocess,json,hashlib
from pathlib import Path
import numpy as np
repo=Path(sys.argv[1]).resolve();root=Path(sys.argv[2]).resolve();code=repo/'ed_benchmark'/'vmc_zeroT'
sys.path.insert(0,str(code))
from test_fullpf_symmetry_stages import state,write
from run_fullpf_symmetry_stages import resolved,plan
from geometry import make_ring3_supercell
root.mkdir(parents=True,exist_ok=False)
g=make_ring3_supercell(1,1,1.,-.5,.5)
stages=plan(g,resolved(dict(translation_steps=0,point_steps=0,tr_steps=1)))
for iV,V in enumerate(np.linspace(1.6,4.,13)):
    model=dict(geometry='ring3',L1=1,L2=1,Ns=18,Nf=2,t=1.,t1=-.5,t2=.5,V=float(V),backflow='bond',jastrow_shells=4)
    for iseed in range(8):
        seed=f'seed_{iseed}';branch=root/f'V{iV}_{seed}';raw=branch/'raw'
        theta=np.array([V,.03*iseed]);sha=state(raw,model,seed,theta,-.2-.001*iseed)
        records=[dict(level='raw',index=0,run_dir=str(raw),measurement_dir=str(raw),parameter_sha256=sha,parent_parameter_sha256=None,projection=None,is_final=False)]
        raw_sha=sha
        for i,s in enumerate(stages,1):
            dest=branch/s['level'];theta=np.array([V+i,.1*i+.03*iseed])
            parent=sha;sha=state(dest,model,seed,theta,-.2-.002*i-.001*iseed,s['projection'],parent,s['steps'])
            order=branch/(s['level']+'_order')
            write(order/'summary.json',dict(source_theta_sha256=sha,S_LC_opposite=float(theta[0]),CO_ps_xy_qmax=float(theta[1])))
            records.append(dict(level=s['level'],index=i,run_dir=str(dest),measurement_dir=str(order),parameter_sha256=sha,parent_parameter_sha256=parent,projection=s['projection'],is_final=s['is_final']))
        write(branch/'symmetry_stages.json',dict(raw_dir=str(raw),raw_parameter_sha256=raw_sha,plan=stages,records=records,complete=True))
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(root/'mplconfig'))
answers=[];ref=None
for i,workers in enumerate((1,3,3,1)):
    dest=root.parent/f'{root.name}_plot_{i}'
    st=time.perf_counter()
    subprocess.run([sys.executable,str(code/'collect_fullpf_symmetry_stages.py'),str(root),'--output',str(dest),'--plot-workers',str(workers)],env=env,check=True)
    wall=time.perf_counter()-st
    actual={str(p.relative_to(dest)):hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.rglob('*') if p.is_file() and p.suffix in ('.png','.csv','.txt')}
    if ref is None:ref=actual
    assert actual==ref,(set(actual)^set(ref),[k for k in actual if k in ref and actual[k]!=ref[k]])
    report=dict(workers=workers,wall=wall,files=len(actual),plots=sum(k.endswith('.png') for k in actual),identical=True)
    print(report,flush=True);answers.append(report)
Path(sys.argv[3]).write_text(json.dumps(answers,indent=2))
