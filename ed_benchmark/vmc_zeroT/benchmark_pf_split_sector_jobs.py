"""Verify frozen sector plan and independent parallel candidates locally."""
import os,sys,time,json,subprocess,shutil,hashlib
from pathlib import Path
import numpy as np
repo=Path(sys.argv[1]).resolve();source=Path(sys.argv[2]).resolve();work=Path(sys.argv[3]).resolve()
work.mkdir(parents=True,exist_ok=False)
raw=work/'fixture'/ 'V_4'/'lc_opposite'/'raw'
shutil.copytree(source,raw)
code=repo/'ed_benchmark'/'vmc_zeroT'/'run_fullpf_sector_search.py'
plan=work/'all_plan.json';short=work/'top2_plan.json'
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(work/'mplconfig'))
def run(args,log):
    with open(log,'w') as f:subprocess.run([sys.executable,str(code),*map(str,args)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
base=['--sector-steps','1','--tr-steps','1','--release-steps','1','--intermediate-order-samples','128','--screen-samples','128',
      '--samples','128','--eval-samples','128','--order-samples','128','--chains','32','--micro','55','--thin','1','--eval-thin','1',
      '--burn','6','--raw-burn','0','--eval-burn','6','--threads','3','--sr-blas-threads','3','--batch','64','--max-mib','8192',
      '--lr','.01','--shift','.05','--basis','off','--no-auto-scan','--order-competition-only','--sector-screen-method','commuted-guarded']
run(['--raw-root',raw.parents[2],'--write-plan',plan,'--gauge-sectors'],work/'build_plan.log')
run(['--plan',plan,'--job-index',0,'--screen-only',*base],work/'screen.log')
run(['--plan',plan,'--write-shortlist-plan',short,'--sector-budget',2],work/'shortlist.log')
entries=json.load(short.open())['entries'];assert len(entries)==1 and len(entries[0]['sectors'])==2
jobs=[]
for mode in (('parallel','serial') if len(sys.argv)>4 and sys.argv[4]=='parallel-first' else ('serial','parallel')):
    dest=work/mode;start=time.perf_counter();workers=[]
    for i in range(2):
        args=[sys.executable,str(code),'--plan',str(short),'--job-index',str(i),'--output',str(dest),*base]
        if mode=='serial':
            with open(work/f'{mode}_{i}.log','w') as f:subprocess.run(args,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        else:
            f=open(work/f'{mode}_{i}.log','w');workers.append((subprocess.Popen(args,env=env,stdout=f,stderr=subprocess.STDOUT),f))
    for proc,f in workers:
        rc=proc.wait();f.close();assert rc==0
    elapsed=time.perf_counter()-start
    records=[]
    for sec in entries[0]['sectors']:
        result=json.load((dest/sec['id']/'sector_result.json').open())
        assert result['complete']
        records.append(dict(id=sec['id'],best=result['best']['E_per_site'],kinds=[q['kind'] for q in result['results']],
            energies=[q['E_per_site'] for q in result['results']],hashes=[
                hashlib.sha256(np.load(Path(q['state'])/'final_params.npz')['theta'].tobytes()).hexdigest() for q in result['results']]))
    row=dict(mode=mode,wall=elapsed,records=records);jobs.append(row);print(row,flush=True)
assert jobs[0]['records']==jobs[1]['records'],'Sector tasks produced different output'
(work/'split_result.json').write_text(json.dumps(jobs,indent=2))
