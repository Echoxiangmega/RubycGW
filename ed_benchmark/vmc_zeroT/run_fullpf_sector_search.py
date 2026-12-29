#!/usr/bin/env python3
"""All-ordinary-symmetry-sector VAP from completed raw full-Pfaffian states.

The default is exhaustive over permitted q and little-group irreps, not a
fixed Gamma/trivial irrep. Every sector is independently optimized; no raw
PAV weight or energy is a proof that an unoptimized sector cannot win.
"""
import argparse,hashlib,json,fcntl
from pathlib import Path
import numpy as np
import run_fullpf_symmetry_stages as staged
import run_fullpf_vap as vap
from run_unrestricted_vmc import geometry,write_json
from fullpf_sector_search import enumerate_sectors,overlap_screen,ESTIMATOR_VERSION
from fullpf_symmetry import projectors

def seed_for(*values):
    return int.from_bytes(hashlib.sha256(repr(values).encode()).digest()[:4],'little')%(2**31-128)

def screen_raw(raw,root,a,rows,samples):
    """Share a single screen across array tasks; keep the raw wavefunction intact."""
    root.mkdir(parents=True,exist_ok=True)
    path=root/'raw_sector_screen.json'
    cfg,summary,sha=staged.complete_raw(raw)
    identity=dict(estimator=ESTIMATOR_VERSION,raw_sha=sha,samples=samples,chains=a['chains'],micro=a['micro'],
                  eval_burn=a['eval_burn'],eval_thin=a['eval_thin'],rows=rows)
    with (root/'.screen.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.is_file():
            old=staged.read(path)
            if old.get('identity')==identity:return old
            if not old.get('identity',{}).get('estimator'):
                # v1 energy may miss raw-node contributions. Preserve it
                # for provenance and recompute with the node-safe numerator.
                archived=root/'raw_sector_screen_legacy_v1.json'
                if archived.exists():raise ValueError(f'Legacy screen already archived: {archived}')
                path.replace(archived)
            else:raise ValueError(f'Screen settings changed: use a new output root ({path})')
        t,theta,cfg,_=vap.read_start(raw,a['threads'])
        result=overlap_screen(t,theta,cfg,rows,a,samples,seed_for(sha,'sector-screen'))
        result.update(identity=identity,raw=str(raw.resolve()),V=cfg['V'],seed=cfg['seed'])
        write_json(path,result)
        print('[sector screen]',raw,'weights sum',sum(r['weight'] for r in result['sectors']),flush=True)
        return result

def train(a,raw,out,s,seed,release=False,jitter=0.):
    """Exact VAP/PAV, with verified resumable output and recorded source."""
    out.parent.mkdir(parents=True,exist_ok=True)
    state=staged.available_dir(out,checkpoint=s['steps']>0)
    parent_sha=staged.param_sha(raw)
    args=staged.train_args(a,s,raw,state,seed)
    # Explicit independent PAV on the actual (possibly released) starting state.
    args.remove('--skip-before')
    args+=['--control','energy']
    if release:args+=['--release-periodic72','--release-jitter',a['release_jitter'],'--release-seed',seed+13]
    if jitter:args+=['--sector-jitter',jitter]
    if state.exists():
        cfg=staged.read(state/'config.json')
        if cfg.get('source_theta_sha256')!=parent_sha or cfg.get('projection')!=s['projection']:
            raise ValueError(f'Source or sector differs: {state}')
        if (state/'summary.json').exists():
            report=staged.read(state/'summary.json')
            if report.get('steps_completed')!=s['steps']:
                raise ValueError(f'Step budget changed, use a new output: {state}')
            staged.param_sha(state)
            return state,report
        args+=['--resume','--reuse-complete']
    staged.run_cmd('run_fullpf_vap.py',args,state.parent/'training.log')
    return state,staged.read(state/'summary.json')

def finish(a,s,state,root,seed):
    """Mark every independently converged candidate as eligible, measure it."""
    write_json(state/'symmetry_stage_meta.json',dict(level='sector_search_final',is_final=True,
                workflow_kind='all_sector_vap',workflow=str(root)))
    return staged.measure_stage(a,s,state,root,seed,a['basis'])

def write_trajectory(raw,dest,outcomes):
    # Direct combined-sector VAP, plus actual real-component continuation
    # where available. Do not invent separate translation/point trajectories.
    sha=staged.param_sha(raw)
    raw_record=dict(level='raw',index=0,run_dir=str(raw),measurement_dir=str(raw),
                    parameter_sha256=sha,parent_parameter_sha256=None,projection=None,is_final=False)
    def rec(out,level,i,parent,final):
        state=Path(out['state']);cfg=staged.read(state/'config.json')
        proj=cfg['projection'];q=proj['q']
        plan=dict(level=level,index=i,steps=cfg['steps'],projection=proj,
                  momentum=','.join(map(str,q)),point=proj['point'],tr=proj['time_reversal'],
                  phase=proj['phase'],is_final=final)
        row=dict(level=level,index=i,run_dir=str(state),measurement_dir=out['measurement'],
                 parameter_sha256=staged.param_sha(state),parent_parameter_sha256=parent,
                 projection=proj,is_final=final)
        return plan,row
    if not outcomes:return
    first=outcomes[0]
    plan1,r1=rec(first,'sector_vap',1,sha,True)
    write_json(dest/'symmetry_stages.json',
               dict(raw_dir=str(raw),raw_parameter_sha256=sha,plan=[plan1],records=[raw_record,r1],
                    workflow_kind='all_sector_vap',complete=True))
    for j,o in enumerate(outcomes[1:]):
        folder=dest/f'tr_trajectory_{j}';folder.mkdir(exist_ok=True)
        p1=dict(plan1,is_final=False);r=dict(r1,is_final=False)
        plan2,r2=rec(o,'time_reversal',2,r1['parameter_sha256'],True)
        write_json(folder/'symmetry_stages.json',dict(raw_dir=str(raw),raw_parameter_sha256=sha,
                   plan=[p1,plan2],records=[raw_record,r,r2],workflow_kind='all_sector_vap',complete=True))

def run_candidate(raw,root,a,row,steps):
    raw=Path(raw).resolve();root=Path(root);root.mkdir(parents=True,exist_ok=True)
    cfg,summary,sha=staged.complete_raw(raw)
    g,_=geometry(cfg)
    base_seed=seed_for(sha,row['id'],a['seed'])
    s=dict(level='sector_vap',momentum=row['momentum'],point=row['point'],tr=False,
           phase=0.,steps=steps,projection=row['projection'],is_final=True)
    dest=root/row['id'];dest.mkdir(exist_ok=True)
    result_path=dest/'sector_result.json'
    spec=dict(raw=str(raw),raw_sha=sha,sector=row,steps=steps,tr_steps=a['tr_steps'],opts=a)
    if result_path.exists():
        old=staged.read(result_path)
        if old.get('spec')!=spec:raise ValueError(f'Sector run settings changed: {dest}')
        if old.get('complete'):return old
    outcomes=[]; failed=[]
    with (dest/'.candidate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if result_path.exists():
            old=staged.read(result_path)
            if old.get('spec')!=spec:raise ValueError(f'Sector run settings changed: {dest}')
            if old.get('complete'):return old
        # Untie before VAP in every sector: a periodic raw state has exact
        # zeros in some physical momenta. Such sectors must get a fair start.
        release=bool(cfg.get('restricted_periodic72'))
        complex_state=None
        for i,jitter in enumerate((0.,.02,.08)):
            attempt=dest/f'complex_{i}';attempt.mkdir(exist_ok=True)
            try:
                state,report=train(a,raw,attempt/'state',s,base_seed+i,release,jitter)
                complex_state=state
                order=finish(a,s,state,attempt,base_seed+101+i)
                outcomes.append(dict(kind='complex',state=str(state),measurement=str(order),
                    E_per_site=report['E_per_site'],E_per_site_error=report.get('chain_error_per_site'),
                    initial_pav=report.get('before'),jitter=jitter))
                break
            except staged.SectorUnavailable as e:
                failed.append(dict(kind='complex',attempt=i,jitter=jitter,reason=str(e)))
        # For TR-self-conjugate representations, real and imaginary parts
        # are alternative starts in the SAME real sector, not TR quantum
        # numbers. Optimize both if nonzero; keep the complex reference.
        # At K/K' or complex characters, TR maps to an independently listed
        # conjugate sector. Never take Re there.
        if complex_state is not None and a['tr'] and row['real_sector']:
            for i,phase in enumerate((0.,float(np.pi/2))):
                rs=dict(s,tr=True,phase=phase,steps=a['tr_steps'],level='real_vap',
                        projection=projectors(g,row['momentum'],row['point'],True,phase).description())
                attempt=dest/f'real_{i}';attempt.mkdir(exist_ok=True)
                try:
                    state,report=train(a,complex_state,attempt/'state',rs,base_seed+200+i)
                    order=finish(a,rs,state,attempt,base_seed+300+i)
                    outcomes.append(dict(kind=f'real_phase_{i}',state=str(state),measurement=str(order),
                      E_per_site=report['E_per_site'],E_per_site_error=report.get('chain_error_per_site'),
                      initial_pav=report.get('before')))
                except staged.SectorUnavailable as e:
                    failed.append(dict(kind=f'real_phase_{i}',reason=str(e)))
        # Failed complex starts are UNRESOLVED, never evidence of higher E.
        best=min(outcomes,key=lambda x:x['E_per_site']) if outcomes else None
        result=dict(spec=spec,complete=complex_state is not None,
                    tr_restored=bool(any(x['kind'].startswith('real_') for x in outcomes)),results=outcomes,
                    failed_starts=failed,best=best)
        write_trajectory(raw,dest,outcomes)
        write_json(result_path,result)
        print('[sector result]',row['id'],row['momentum'],row['point'],best,flush=True)
        return result

def options(a):
    # These must be full, exact samples even when the legacy path used probes.
    return dict(a,probes=0,eval_probes=0,full_from=0,order_probes=0,correlation_probes=0)

def run_all(raw,root,a,steps,screen_samples,budget=0):
    raw=Path(raw).resolve();root=Path(root).resolve();a=options(a)
    cfg,_,_=staged.complete_raw(raw);g,_=geometry(cfg)
    rows=enumerate_sectors(g)
    screen=screen_raw(raw,root,a,rows,screen_samples)
    ranked=sorted(screen['sectors'],key=lambda r:(r['pav_E_per_site'] is None,
        r['pav_E_per_site'] if r['pav_E_per_site'] is not None else np.inf,r['id']))
    selected=ranked if budget==0 else ranked[:budget]
    write_json(root/'sector_coverage.json',dict(expected=len(rows),scheduled=[r['id'] for r in selected],
        screening_only=bool(budget and budget<len(rows)),not_scheduled=[r['id'] for r in ranked if r not in selected]))
    byid={r['id']:r for r in rows}
    for r in selected:run_candidate(raw,root,a,byid[r['id']],steps)

def build_plan(raw_root,output,V,seeds):
    entries=[];cache={}
    for summary in sorted(Path(raw_root).resolve().rglob('raw/summary.json')):
        raw=summary.parent
        if not (raw/'config.json').is_file():continue
        cfg,rep,sha=staged.complete_raw(raw)
        if V is not None and abs(float(cfg['V'])-V)>1e-9:continue
        if seeds and cfg['seed'] not in seeds:continue
        key=tuple(cfg[k] for k in ('geometry','L1','L2','t','t1','t2'))
        if key not in cache:
            g,_=geometry(cfg);cache[key]=enumerate_sectors(g)
        entries.append(dict(raw=str(raw),raw_sha=sha,V=cfg['V'],seed=cfg['seed'],sectors=cache[key]))
    if not entries:raise ValueError('No completed raw states match the requested V/seeds')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise ValueError('Plan already exists. Use a new path (array mapping must stay frozen)')
    write_json(output,dict(version=1,entries=entries))
    jobs=sum(len(x['sectors']) for x in entries)
    print(f'{len(entries)} raw states; screen-only array 0-{len(entries)-1}; {jobs} independent sector jobs, VAP array 0-{jobs-1}',flush=True)
    return jobs

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-root',type=Path);p.add_argument('--write-plan',type=Path)
    p.add_argument('--V',type=float);p.add_argument('--seeds',nargs='+')
    p.add_argument('--plan',type=Path);p.add_argument('--job-index',type=int)
    p.add_argument('--list-plan',action='store_true',help='Print stable array indices and available raw PAV diagnostics')
    p.add_argument('--screen-only',action='store_true',help='One shared PAV screen per raw, no VAP')
    p.add_argument('--raw',type=Path,help='Direct single completed raw input, all sectors')
    p.add_argument('--output',type=Path,help='New per-raw analysis directory (default raw parent/sector_search)')
    p.add_argument('--sector-steps',type=int,default=60)
    p.add_argument('--screen-samples',type=int,default=1024)
    p.add_argument('--sector-budget',type=int,default=0,help='0 exhaustive; positive exploratory PAV shortlist only')
    p.add_argument('--release-jitter',type=float,default=.005)
    staged.add_options(p)
    z=p.parse_args(argv)
    if z.write_plan is not None:
        if z.raw_root is None:p.error('--write-plan needs --raw-root')
        return build_plan(z.raw_root,z.write_plan,z.V,z.seeds)
    a=options(staged.resolved(vars(z),dict(point='none',threads=3,sr_blas_threads=3,batch=64,max_mib=8192,micro=55,basis='ab')))
    a['release_jitter']=z.release_jitter
    if z.sector_steps<1 or z.screen_samples<4*a['chains'] or z.screen_samples%a['chains'] or z.sector_budget<0 or not np.isfinite(z.release_jitter) or z.release_jitter<=0:
        p.error('Invalid steps, screen samples, budget or release jitter')
    if z.plan is not None:
        entries=staged.read(z.plan)['entries']
        if z.output is not None and len(entries)>1:p.error('--output applies to a single raw only; use default separate directories for multi-raw plan')
        if z.list_plan:
            print('index\tV\tseed\tq\tirrep\tweight\tweight_error\tPAV_E/N\tPAV_error\tstatus')
            j=0
            for e in entries:
                raw=Path(e['raw']);root=z.output or raw.parent/'sector_search'
                sr=staged.read(root/'raw_sector_screen.json') if (root/'raw_sector_screen.json').is_file() else {}
                checked={x['id']:x for x in sr.get('sectors',[])}
                for r in e['sectors']:
                    x=checked.get(r['id'],{})
                    print(j,e['V'],e['seed'],r['momentum'],r['point'],x.get('weight'),x.get('weight_error'),x.get('pav_E_per_site'),x.get('pav_E_per_site_error'),x.get('status','pending'),sep='\t')
                    j+=1
            return
        if z.job_index is None:p.error('--plan requires --job-index')
        if z.screen_only:
            if not 0<=z.job_index<len(entries):p.error('Screen-only index must refer to RAW entry, not sector job')
            e=entries[z.job_index];s=None
        else:
            jobs=[(e,s) for e in entries for s in e['sectors']]
            if not 0<=z.job_index<len(jobs):p.error('Job index outside frozen plan')
            e,s=jobs[z.job_index]
        raw=Path(e['raw'])
        if staged.param_sha(raw)!=e['raw_sha']:raise ValueError('Raw checkpoint changed after plan creation')
        root=z.output or raw.parent/'sector_search'
        screen_raw(raw,root,a,e['sectors'],z.screen_samples)
        if not z.screen_only:run_candidate(raw,root,a,s,z.sector_steps)
    elif z.raw is not None:
        raw=z.raw.resolve();root=z.output or raw.parent/'sector_search'
        if z.screen_only:
            cfg,_,_=staged.complete_raw(raw);g,_=geometry(cfg)
            screen_raw(raw,root,a,enumerate_sectors(g),z.screen_samples)
        else:run_all(raw,root,a,z.sector_steps,z.screen_samples,z.sector_budget)
    else:p.error('Supply --raw or --plan, or --raw-root with --write-plan')
    if a['auto_scan'] and not z.screen_only:
        staged.scan(raw.parent,a)

if __name__=='__main__':main()
