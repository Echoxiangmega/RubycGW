#!/usr/bin/env python3
"""Resume a completed unrestricted VMC point through nested physical projectors.

The base Pfaffian parameters are carried from one optimized stage to the next.
Raw continuation in V is deliberately not overwritten by projected parameters.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
from fullpf_symmetry import POINTS, projectors
from run_unrestricted_vmc import write_json, geometry
from measure_fullpf_order import read_parameters

HERE=Path(__file__).resolve().parent
DEFAULTS=dict(momentum='gamma',point='A1',tr=True,phase=0.,
    translation_steps=24,point_steps=24,tr_steps=24,samples=512,eval_samples=4096,
    order_samples=2048,chains=32,threads=1,burn=6,eval_burn=96,raw_burn=64,
    thin=2,eval_thin=4,lr=.01,shift=.05,global_probability=.01,balanced_probability=.4,
    correction_span=1,probes=0,eval_probes=0,correlation_probes=0,order_probes=0,
    full_from=0,origins=2,basis='off',intermediate_basis='off',seed=30800,micro=None,
    max_mib=3072,batch=16,sr_blas_threads=0,sr_precondition_rank=64,sr_scratch_dir=None,global_filter=False,local_filter=False,
    x_order='S_LC_opposite',y_order='CO_ps_xy_qmax',auto_scan=True,scan_root=None,tag='default')


def add_options(p,prefix=''):
    """Shared options with unset defaults, permitting inherited resume settings."""
    for key,default in DEFAULTS.items():
        label=prefix+key.replace('_','-')
        flag='--'+label
        kw={'dest':key,'default':None}
        if isinstance(default,bool):
            kw['action']=argparse.BooleanOptionalAction
        elif isinstance(default,int) or key=='micro':
            kw['type']=int
        elif isinstance(default,float):
            kw['type']=float
        else:
            kw['type']=str
        if key=='point':
            kw['choices']=POINTS
        if key in ('basis','intermediate_basis'):
            kw['choices']=('off','ab','extended')
        p.add_argument(flag,**kw)
    p.add_argument('--'+prefix+'sr-parameter-row-rank',type=int,default=None,dest='sr_parameter_row_rank')
    p.add_argument('--'+prefix+'sr-mixed-dual',action=argparse.BooleanOptionalAction,default=None,dest='sr_mixed_dual')
    p.add_argument('--'+prefix+'tr-phase-budget',type=int,choices=(1,2),default=None,dest='tr_phase_budget')
    p.add_argument('--'+prefix+'control-subset-samples',type=int,default=None,dest='control_subset_samples')
    p.add_argument('--'+prefix+'control-subset-sigma',type=float,default=None,dest='control_subset_sigma')
    p.add_argument('--'+prefix+'control-subset-progressive',action=argparse.BooleanOptionalAction,default=None,dest='control_subset_progressive')
    p.add_argument('--'+prefix+'sector-screen-method',choices=('direct','commuted','commuted-guarded'),default=None,dest='sector_screen_method')
    return p


def resolved(options,inherited=None):
    a=dict(DEFAULTS,**(inherited or {}))
    a.update({k:v for k,v in options.items() if k in DEFAULTS and v is not None})
    from collect_fullpf_symmetry_stages import order_key
    a['x_order']=order_key(a['x_order']);a['y_order']=order_key(a['y_order'])
    if a['x_order']==a['y_order']:
        raise ValueError('Choose two distinct observables for the trajectory')
    errors=[]
    def check(ok,key,rule):
        if not ok:
            errors.append(f"--{key.replace('_','-')}={a[key]!r}: {rule}")
    check(a['chains']>=4,'chains','must be at least 4')
    check(a['threads']>=1,'threads','must be positive')
    if a['chains']>0:
        for k,min_frames in (('samples',1),('eval_samples',4),('order_samples',1)):
            check(a[k]>=min_frames*a['chains'],k,f"must be at least {min_frames} * chains={min_frames*a['chains']}")
            check(a[k]%a['chains']==0,k,f"must be divisible by chains={a['chains']}")
    for k in ('translation_steps','point_steps','tr_steps','burn','eval_burn','raw_burn','sr_blas_threads'):
        check(a[k]>=0,k,'must be nonnegative')
    for k in ('thin','eval_thin','origins','correction_span','max_mib','batch','sr_precondition_rank'):
        check(a[k]>=1,k,'must be at least 1')
    for k in ('probes','eval_probes','correlation_probes','order_probes'):
        check(a[k]==0 or a[k]>=2,k,'must be 0 (exact) or at least 2')
    check(bool(a['tag']) and a['tag'].replace('-','').replace('_','').isalnum(),
          'tag','must contain letters/numbers and optionally hyphens/underscores')
    if errors:
        raise ValueError('Invalid staged settings:\n  '+ '\n  '.join(errors))
    row_rank=options.get('sr_parameter_row_rank')
    if row_rank is None:row_rank=a.get('sr_parameter_row_rank',0)
    if not 0<=row_rank<=512:raise ValueError('Parameter row preconditioner rank must be in 0..512')
    if row_rank:a['sr_parameter_row_rank']=row_rank
    else:a.pop('sr_parameter_row_rank',None)
    mixed_dual=options.get('sr_mixed_dual')
    if mixed_dual is None:mixed_dual=a.get('sr_mixed_dual',False)
    if mixed_dual:a['sr_mixed_dual']=True
    else:a.pop('sr_mixed_dual',None)
    phase_budget=options.get('tr_phase_budget')
    if phase_budget is None:phase_budget=a.get('tr_phase_budget',1)
    if phase_budget not in (1,2):raise ValueError('TR phase budget must be 1 or 2')
    if phase_budget==2:a['tr_phase_budget']=2
    else:a.pop('tr_phase_budget',None)
    subset=options.get('control_subset_samples')
    if subset is None:subset=a.get('control_subset_samples',0)
    sigma=options.get('control_subset_sigma')
    if sigma is None:sigma=a.get('control_subset_sigma',4.)
    if subset<0 or (subset and (a['chains']<4 or subset<4*a['chains'] or subset%a['chains'] or not np.isfinite(sigma) or sigma<3)):
        raise ValueError('Subset control needs >=4 complete chain frames, sigma >=3')
    if subset:a.update(control_subset_samples=subset,control_subset_sigma=sigma)
    else:a.pop('control_subset_samples',None);a.pop('control_subset_sigma',None)
    progressive=options.get('control_subset_progressive')
    if progressive is None:progressive=a.get('control_subset_progressive',False)
    if progressive and not subset:raise ValueError('Progressive subset requires --control-subset-samples')
    if progressive:a['control_subset_progressive']=True
    else:a.pop('control_subset_progressive',None)
    method=options.get('sector_screen_method') or a.get('sector_screen_method','direct')
    if method not in ('direct','commuted','commuted-guarded'):raise ValueError('Invalid sector screen method')
    if method!='direct':a['sector_screen_method']=method
    else:a.pop('sector_screen_method',None)
    if a['full_from'] and not a['probes']:
        raise ValueError('full-from requires stochastic training probes')
    if not a['tr'] and a['phase']:
        raise ValueError('phase is only relevant when TR is restored')
    return a


def plan(g,a):
    """Validate every nested projection BEFORE the unprojected production run."""
    stages=[]
    def add(name,point,real,steps):
        sec=projectors(g,a['momentum'],point,real,a['phase'] if real else 0.)
        stages.append(dict(level=name,point=point,momentum=a['momentum'],tr=real,
            phase=a['phase'] if real else 0.,steps=steps,projection=sec.description()))
    if a['momentum'].lower()!='off':
        add('translation','none',False,a['translation_steps'])
    if a['point']!='none':
        add('point',a['point'],False,a['point_steps'])
    if a['tr']:
        add('time_reversal',a['point'],True,a['tr_steps'])
    if not stages:
        raise ValueError('No symmetry selected; use the unrestricted-only workflow instead')
    for i,s in enumerate(stages):
        s['index']=i+1
        s['is_final']=i==len(stages)-1
    return stages


def read(path):
    return json.loads(Path(path).read_text())


def param_sha(root):
    return read_parameters(Path(root),False)[2]


def complete_raw(raw):
    cfg=read(raw/'config.json')
    summary=read(raw/'summary.json')
    if cfg.get('trial_kind') in ('fullpf_vap','fullpf_vap_measurement','slater72','periodic72') or cfg.get('ansatz')!='pfaffian':
        raise ValueError(f'Expected a completed unrestricted full Pfaffian: {raw}')
    expected=summary.get('target_steps',cfg.get('steps'))
    if expected is not None and summary.get('steps_completed',0)<expected:
        raise ValueError(f'Raw training has not completed: {raw}')
    return cfg,summary,param_sha(raw)


class SectorUnavailable(RuntimeError):
    pass


def run_cmd(script,args,log_path=None):
    cmd=[sys.executable,'-u',str(HERE/script),*map(str,args)]
    print('[symmetry stage]', ' '.join(cmd),flush=True)
    if log_path is None:
        subprocess.run(cmd,check=True)
        return
    unavailable=False
    with Path(log_path).open('a') as log:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in proc.stdout:
            log.write(line);log.flush();print(line,end='',flush=True)
            unavailable |= 'No nonzero projected starts. Check sector, TR phase or seed symmetry' in line
        code=proc.wait()
    if code:
        if unavailable:
            raise SectorUnavailable(f'No nonzero starts in requested projector; see {log_path}')
        raise subprocess.CalledProcessError(code,cmd)


def train_args(a,s,source,out,seed):
    args=[source,'--output',out,'--steps',s['steps'],'--seed',seed,'--momentum',s['momentum'],
          '--point',s['point'],'--skip-before']
    for key in ('samples','eval_samples','chains','threads','burn','eval_burn','raw_burn',
                'thin','eval_thin','lr','shift','global_probability','balanced_probability',
                'correction_span','probes','eval_probes','full_from','micro','max_mib','sr_scratch_dir','batch','sr_blas_threads','sr_precondition_rank'):
        if a[key] is not None:
            args+=['--'+key.replace('_','-'),a[key]]
    if a.get('sr_parameter_row_rank',0):args+=['--sr-parameter-row-rank',a['sr_parameter_row_rank']]
    if a.get('sr_mixed_iterations',0):args+=['--sr-mixed-iterations',a['sr_mixed_iterations']]
    if a.get('sr_mixed_dual',False):args+=['--sr-mixed-dual']
    if 0<a.get('control_subset_samples',0)<a['samples']:args+=['--control','energy','--control-subset-samples',a['control_subset_samples'],'--control-subset-sigma',a.get('control_subset_sigma',4.)]
    if a.get('control_subset_progressive',False) and 0<a.get('control_subset_samples',0)<a['samples']:args+=['--control-subset-progressive']
    if a.get('optimal_tr_phase',False) and not s['tr']:args+=['--optimal-tr-phase']
    if a.get('projected_overlap_fraction',0.) and s['steps']>0:args+=['--overlap-fraction',a['projected_overlap_fraction']]
    for key in ('global_filter','local_filter'):
        if a[key]:
            args+=['--'+key.replace('_','-')]
    if s['tr']:
        args+=['--tr','--phase',s['phase']]
    return args


def available_dir(base,checkpoint=False):
    """Reuse newest valid attempt; retain interrupted non-checkpoint outputs."""
    base=Path(base); k=0
    while True:
        p=base if not k else base.with_name(base.name+f'_{k}')
        if not p.exists():
            return p
        if (p/'summary.json').exists() or (checkpoint and (p/'checkpoint.npz').exists()):
            return p
        k+=1


def train_stage(a,s,source,stage_root,seed):
    parent_sha=param_sha(source)
    out=available_dir(stage_root/'state',checkpoint=s['steps']>0)
    args=train_args(a,s,source,out,seed)
    if out.exists():
        cfg=read(out/'config.json') if (out/'config.json').exists() else {}
        if cfg and (cfg.get('source_theta_sha256')!=parent_sha or cfg.get('projection')!=s['projection']):
            raise ValueError(f'Stage parent/sector changed: {out}; use a new tag/output')
        if (out/'summary.json').exists():
            if not cfg:
                raise ValueError(f'Missing stage config: {out}')
            report=read(out/'summary.json')
            if report.get('steps_completed')==s['steps']:
                # read_parameters also checks the final checkpoint, preventing
                # stale or manually replaced final wavefunctions.
                param_sha(out)
                return out
        if s['steps']>0 and (out/'checkpoint.npz').exists():
            args+=['--resume','--reuse-complete']
        else:
            raise ValueError(f'Incomplete or incompatible completed-stage metadata: {out}')
    run_cmd('run_fullpf_vap.py',args,stage_root/'training.log')
    report=read(out/'summary.json')
    if report.get('steps_completed')!=s['steps']:
        raise ValueError(f'Stage did not complete: {out}')
    param_sha(out)
    return out


def measure_stage(a,s,state,stage_root,seed,basis):
    sha=param_sha(state)
    out=available_dir(stage_root/'order')
    lc_only=bool(a.get('order_competition_only',False) and basis=='off')
    order_micro=a.get('order_micro');order_thin=a.get('order_thin') or a['eval_thin']
    if out.exists():
        cfg=read(out/'config.json')
        summary=read(out/'summary.json')
        if (cfg.get('source_theta_sha256')!=sha or summary.get('source_theta_sha256')!=sha
                or cfg.get('pair_basis')!=basis or cfg.get('eval_samples')!=a['order_samples']
                or 'S_LC_opposite' not in summary
                or bool(cfg.get('competition_only',False))!=lc_only
                or (order_micro is not None and cfg.get('sampling_micro')!=order_micro)
                or (a.get('order_thin') is not None and cfg.get('thin')!=order_thin)):
            raise ValueError(f'Measurement not compatible with saved state: {out}')
        return out
    args=[state,'--output',out,'--samples',a['order_samples'],'--chains',a['chains'],
          '--threads',a['threads'],'--seed',seed,'--origins',a['origins'],'--basis',basis,
          '--eval-burn',a['eval_burn'],'--thin',order_thin,
          '--correction-span',a['correction_span'],'--probes',a['order_probes'],
          '--correlation-probes',a['correlation_probes']]
    if order_micro is not None:args+=['--micro',order_micro]
    if lc_only:args+=['--competition-only']
    run_cmd('measure_fullpf_vap.py',args)
    return out


def run_workflow(raw,out,a):
    raw=Path(raw).resolve(); out=Path(out).resolve()
    cfg,summary,raw_sha=complete_raw(raw)
    g,_=geometry(cfg)
    stages=plan(g,a)
    # Inherit a stable seed from the raw wavefunction and requested workflow.
    # This is reproducible even when launched via a different array index.
    seed=(a['seed']+int(raw_sha[:8],16))%(2**31-128)
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/'symmetry_stages.json'
    spec=dict(version=1,raw_dir=str(raw),raw_parameter_sha256=raw_sha,
              options={k:v for k,v in a.items() if k not in ('scan_root','auto_scan','x_order','y_order')},
              plan=stages)
    if manifest.exists():
        previous=read(manifest)
        # New controls with legacy defaults do not invalidate saved stage plans.
        for k in ('batch','sr_blas_threads','sr_precondition_rank'):
            previous.setdefault('options',{}).setdefault(k,DEFAULTS[k])
        if any(previous.get(k)!=v for k,v in spec.items()):
            raise ValueError(f'Workflow settings or raw state changed: {out}; use a new --tag/output')
    # Legacy raw outputs use identical definitions. If absent, measure the
    # actual raw vector through the identity projector, not a different seed.
    raw_obs={**summary,**(read(raw/'observables.json') if (raw/'observables.json').exists() else {})}
    raw_record=dict(level='raw',index=0,run_dir=str(raw),measurement_dir=str(raw),
                    parameter_sha256=raw_sha,parent_parameter_sha256=None,is_final=False,
                    projection=None)
    if not all(k in raw_obs for k in ('S_LC_opposite','CO_ps_xy_qmax',a['x_order'],a['y_order'])):
        identity=dict(level='raw',index=0,momentum='off',point='none',tr=False,phase=0.,steps=0,
                      projection=projectors(g,'off','none',False).description(),is_final=False)
        root=out/'00_raw_measurement'; root.mkdir(exist_ok=True)
        state=train_stage(a,identity,raw,root,seed)
        write_json(state/'symmetry_stage_meta.json',dict(level='raw',is_final=False,workflow=str(out)))
        measured=measure_stage(a,identity,state,root,seed+1,'off')
        raw_record['measurement_dir']=str(measured)
        raw_record['measurement_state_dir']=str(state)
    records=[raw_record]
    def save(complete=False,blocked=None):
        write_json(manifest,dict(**spec,records=records,complete=complete,blocked_stage=blocked,
                                 x_order=a['x_order'],y_order=a['y_order']))
    save()
    source=raw
    for i,s in enumerate(stages):
        root=out/f'{s["index"]:02d}_{s["level"]}'
        root.mkdir(exist_ok=True)
        try:
            state=train_stage(a,s,source,root,seed+8*(i+1))
        except SectorUnavailable as e:
            print(f'[symmetry] {s["level"]} unavailable for this seed: {e}',flush=True)
            save(blocked=dict(level=s['level'],reason=str(e)))
            return manifest
        write_json(state/'symmetry_stage_meta.json',dict(level=s['level'],is_final=s['is_final'],workflow=str(out)))
        order=measure_stage(a,s,state,root,seed+8*(i+1)+1,
                            a['basis'] if s['is_final'] else a['intermediate_basis'])
        records.append(dict(level=s['level'],index=s['index'],run_dir=str(state),
            measurement_dir=str(order),parameter_sha256=param_sha(state),
            parent_parameter_sha256=param_sha(source),is_final=s['is_final'],projection=s['projection']))
        source=state
        save(complete=s['is_final'])
    return manifest


def scan(root,a):
    if not a['auto_scan']:
        return
    # Reporting does not change a trained state. Keep the historical
    # auto_scan option in the stage identity when resuming older roots;
    # this runtime-only switch deliberately never enters that identity.
    if os.environ.get('FULLPF_DEFER_AUTO_SCAN') == '1':
        print('[PF report] deferred; run the independent analysis once all writers finish',flush=True)
        return
    root=Path(a.get('scan_root') or root).resolve()
    run_cmd('collect_fullpf_symmetry_stages.py',[root,'--x-order',a['x_order'],'--y-order',a['y_order']])
    run_cmd('collect_fullpf_vap_scan.py',[root])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path,help='Completed raw point, not the entire V scan')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--sector-mode',choices=['all','fixed'],default='all',
                   help='All physical momentum/little-group sectors by default; fixed requires explicit choice')
    p.add_argument('--sector-steps',type=int)
    p.add_argument('--sector-screen-samples',type=int,default=1024)
    p.add_argument('--sector-budget',type=int,default=2,help='Default 2 TR-distinct exploratory sectors; 0 exhaustive')
    p.add_argument('--release-jitter',type=float,default=.005)
    p.add_argument('--release-steps',type=int,default=12)
    p.add_argument('--intermediate-order-samples',type=int,default=2048)
    p.add_argument('--sr-mixed-iterations',type=int,default=0)
    p.add_argument('--order-micro',type=int);p.add_argument('--order-thin',type=int)
    p.add_argument('--order-competition-only',action='store_true')
    add_options(p)
    opts=vars(p.parse_args(argv))
    a=resolved(opts)
    if not 0<=opts['sr_mixed_iterations']<=300:p.error('Mixed SR iterations must be in 0..300')
    if opts['sr_mixed_iterations']:a['sr_mixed_iterations']=opts['sr_mixed_iterations']
    for k in ('order_micro','order_thin'):
        if opts[k] is not None:
            if opts[k]<1:p.error('Order sampling overrides must be positive')
            a[k]=opts[k]
    if opts['order_competition_only']:a['order_competition_only']=True
    if opts['sector_mode']=='fixed':
        print('[WARNING] Fixed-sector VAP: not a cross-sector ground-state search',flush=True)
        run_workflow(opts['raw'],opts['output'],a)
    else:
        from run_fullpf_sector_search import run_all
        n=opts['sector_steps'] if opts['sector_steps'] is not None else a['translation_steps']+a['point_steps']
        m=opts['sector_screen_samples']
        if opts['release_steps']<1 or opts['intermediate_order_samples']<a['chains'] or opts['intermediate_order_samples']%a['chains'] or n<1 or m<4*a['chains'] or m%a['chains'] or opts['sector_budget']<0 or not np.isfinite(opts['release_jitter']) or opts['release_jitter']<=0:
            p.error('Invalid all-sector screen or optimization budget')
        run_all(opts['raw'],opts['output'],dict(a,release_jitter=opts['release_jitter'],release_steps=opts['release_steps'],intermediate_order_samples=opts['intermediate_order_samples']),n,m,opts['sector_budget'])
    scan(opts['output'].parent,a)


if __name__=='__main__':
    main()
