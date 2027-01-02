#!/usr/bin/env python3
"""Full physical torus: train a 72-periodic Pfaffian, exact quotient VAP, untie and refine.

The restricted stages never approximate the physical projection by image
sampling unless explicitly requested. Both reduced checkpoints and expanded
full-space states are saved. The final unrestricted stage uses the existing
full-Pfaffian VAP driver, with a reproducible nonperiodic perturbation.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import run_unrestricted_vmc as runner
import run_fullpf_vap as vap
import run_fullpf_symmetry_stages as staged
from periodic72_ansatz import seed_candidates, branch_rng_seed
from fullpf_periodic_projection import periodic_trial, quotient, lift, restrict, supercell_maps
from fullpf_symmetry import projectors
import periodic72_hybrid_schedule as raw_schedule

PRESETS=['normal','sd','isd','ps_co_even','ps_co_odd','lc_same','lc_opposite',
         'sdw','pf_s','pf_dplus','pf_dxy','pf_dx2y2']


def read(path):
    return json.loads(Path(path).read_text())


def stable_seed(*args):
    return int.from_bytes(hashlib.sha256(repr(args).encode()).digest()[:4],'little')%(2**31-64)


def config(a,seed,V):
    return dict(geometry='fullpf72',L1=a.L1,L2=a.L2,filling=a.filling,nf=a.nf,
                t=a.t,t1=a.t1,t2=a.t2,V=V,ansatz='pfaffian',seed=seed,
                backflow=a.backflow,jastrow_shells=a.jastrow_shells,trial_kind='fullpf_only',
                pf_engine='fused',kernel_backend='numba',amplitude_kernel='cached',
                pf_threads=a.opts['threads'],random_kind='mixed',periodic_random_kind=a.random_kind,
                random_amplitude=a.random_amplitude,derivative_kernel='auto',
                optimizer='sr',direction=a.direction,scan_mode=a.scan_mode,**({'gauge_sectors':True} if getattr(a,'gauge_sectors',False) else {}))


def namespace(a,level,steps,seed):
    d=dict(a.opts)
    for key in ('order_micro','order_thin','order_competition_only','tr_phase_budget','sector_screen_method'):d.pop(key,None)
    d.update(steps=steps,seed=seed,cg_tol=1.e-6,cg_maxiter=100,dual_rows=2048,
             max_norm=.25,radius=.1,max_backtracks=5,min_ess=.6,
             eval_probes=0,control=getattr(a,'projected_control','overlap'))
    if level=='raw':
        d.pop('optimal_tr_phase',None)
        d.pop('projected_overlap_fraction',None)
        d.update(samples=a.raw_samples,lr=.02 if a.raw_lr is None else a.raw_lr,
                 shift=.05 if a.raw_shift is None else a.raw_shift,
                 global_probability=.05,balanced_probability=0.,control=a.raw_control,
                 probes=0,full_from=0,burn=a.raw_burn_steps)
        for k in ('micro','thin','sr_mixed_iterations','sr_parameter_row_rank','sr_mixed_dual'):
            value=getattr(a,'raw_'+k,None)
            if value is not None:d[k]=value
    if not d.get('sr_mixed_iterations',0):d.pop('sr_mixed_iterations',None)
    if not d.get('sr_parameter_row_rank',0):d.pop('sr_parameter_row_rank',None)
    if not d.get('sr_mixed_dual',False):d.pop('sr_mixed_dual',None)
    return SimpleNamespace(**d)


def restricted_stage(a,full,p,tp,cfg,stage,source,physical,steps,level,seed,raw_plan=None):
    stage=Path(stage)
    stage.mkdir(parents=True,exist_ok=True)
    cpd=stage/'restricted_checkpoint';cpd.mkdir(exist_ok=True)
    tied=p is not None
    sec=quotient(p,physical) if tied else physical
    expand=lambda theta:lift(full,p,theta) if tied else theta
    expanded=expand(tp)
    parent_sha=vap.digest(expanded)
    source_cfg=read(source/'config.json') if source is not None else {}
    if source is not None and vap.digest(np.load(source/'final_params.npz')['theta'])!=parent_sha:
        raise ValueError('Restricted source does not match expanded starting parameters')
    v=namespace(a,level,steps,seed)
    if level=='raw' and raw_plan is not None and not v.sr_scratch_dir:
        estimate=raw_schedule.raw_design_upper_bound(raw_plan,p.norb if tied else full.norb,
                                                     full.nb,full.nj,full.pf_threads)
        if estimate>v.max_mib*2**20:
            print(f'[memory] raw compact derivative upper bound {estimate/2**30:.2f} GiB '
                  f'exceeds MAX_MIB={v.max_mib} MiB on this {"tied" if tied else "unrestricted"} seed. '
                  'Unique draws may be fewer; budget a larger allocation/MAX_MIB or local SR_SCRATCH_DIR '
                  'before reaching the largest raw training stage.',flush=True)
    identity=dict(model=cfg,full_projection=physical.description(),
        quotient_images=len(sec.coeff),parent_sha=parent_sha,training=vars(v))
    raw_order_count=getattr(a,'raw_order_samples',None) or a.opts['order_samples']
    raw_fast=bool(getattr(a,'raw_competition_only',False))
    if level=='raw':
        if raw_order_count!=a.opts['order_samples']:identity['raw_order_samples']=raw_order_count
        if raw_fast:identity['raw_competition_only']=True
    overlap_label='raw_overlap_steps' if level=='raw' else 'projected_overlap_steps'
    fraction=getattr(a,'raw_overlap_fraction',0.) if level=='raw' else getattr(v,'projected_overlap_fraction',0.)
    overlap_steps=int(steps*fraction)
    if overlap_steps:identity[overlap_label]=overlap_steps
    if raw_plan is not None and raw_plan['schedule']!='constant':
        identity['raw_schedule']=raw_plan
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    header=dict(**cfg,Ns=full.g.Ns,Nf=full.nf,restricted_periodic72=tied,
                reduced_nparam=p.nparam if tied else full.nparam,expanded_nparam=full.nparam,
                quotient_images=len(sec.coeff),steps=steps,vap=dict(vars(v),momentum='off' if physical.q is None else
                    ','.join(map(str,physical.q)),point=physical.point,tr=physical.real,phase=physical.angle),
                source_run=str(source) if source is not None else None,
                source_theta_sha256=parent_sha,source_projection=source_cfg.get('projection'),
                run_dir=str(stage),stage_key=key)
    if level!='raw':
        header.update(trial_kind='fullpf_vap',projection=physical.description())
    elif raw_plan is not None:
        header.update(raw_schedule=raw_plan,warm_start_V=source_cfg.get('V'),raw_order_samples=raw_order_count,
                      raw_competition_only=raw_fast)
    if overlap_steps:header[overlap_label]=overlap_steps
    conf=stage/'config.json'
    if conf.exists() and read(conf).get('stage_key')!=key:
        raise ValueError(f'Saved restricted stage does not match input/options: {stage}')
    runner.write_json(conf,header)
    check=cpd/'checkpoint.npz'
    chain=vap.sampler(full,sec,v,0)
    full.global_probability=v.global_probability;full.balanced_probability=v.balanced_probability
    full.global_filter=v.global_filter;full.local_filter=v.local_filter
    history=[]
    if check.exists():
        tp,history=vap.restore(cpd,tp,chain,key)
        if len(history)>steps:
            raise ValueError('Restricted checkpoint exceeds requested budget')
    else:
        vap.save(cpd,tp,chain,history,key)
    summaryfile=stage/'summary.json'
    if summaryfile.exists():
        report=read(summaryfile)
        if (len(history)==steps and report.get('steps_completed')==steps
                and report.get('reduced_parameter_sha256')==vap.digest(tp)
                and report.get('final_parameter_sha256')==vap.digest(expand(tp))
                and (stage/'final_params.npz').exists()):
            assert np.array_equal(np.load(stage/'final_params.npz')['theta'],expand(tp))
            print('[periodic72] reuse',stage,flush=True)
            return tp,header,report
        raise ValueError(f'Stale or incompatible saved restricted result: {stage}')
    print('[periodic72]',level,'V=',cfg['V'],'images',len(physical.coeff),'->',len(sec.coeff),
          'params',full.nparam,'->',p.nparam if tied else full.nparam,'steps',steps,flush=True)
    for i in range(len(history),steps):
        use=v; phase={}
        if raw_plan is not None:
            phase=raw_schedule.phase(raw_plan,i)
            use=SimpleNamespace(**dict(vars(v),samples=phase['train_samples'],
                                       lr=phase['learning_rate'],shift=phase['sr_shift']))
            if (not history or history[-1].get('stage')!=phase['stage']
                 or history[-1].get('learning_rate')!=phase['learning_rate']):
                print('[raw schedule]',phase['stage'],'samples',use.samples,'lr',use.lr,'shift',use.shift,flush=True)
        if i<overlap_steps:use=SimpleNamespace(**dict(vars(use),control='overlap'))
        tp,row=vap.step(full,tp,chain,cfg['V'],use,v.burn if i else v.eval_burn,i+1,restriction=p)
        history.append(dict(step=i+1,control=use.control,**phase,**row))
        vap.save(cpd,tp,chain,history,key)
        print(f'[periodic72] {level} {i+1}/{steps} E/N={row["E_per_site"]:.9f} '
              f'ESS={row["ess_fraction"]:.4f} dt={row["total_seconds"]:.1f}s',flush=True)
    expanded=expand(tp)
    # Exact validation on a fresh stream, even if noisy training probes were used.
    report=vap.energy_report(full,expanded,sec,cfg['V'],v,2)
    sources=runner.source_hashes(dict(cfg,measure_orders=(level=='raw')))
    here=Path(__file__).resolve().parent
    for name in ('run_periodic72_hybrid_vscan.py','fullpf_periodic_projection.py','periodic72_ansatz.py',
                 'fullpf_projected.py','fullpf_projected_sampler.py','fullpf_symmetry.py','run_fullpf_vap.py',
                 'measure_fullpf_vap.py','../native_ed/geometry.py'):
        sources[name]=hashlib.sha256((here/name).read_bytes()).hexdigest()
    if hasattr(sec,'gauge_mask'):sources['fullpf_gauge_symmetry.py']=hashlib.sha256((here/'fullpf_gauge_symmetry.py').read_bytes()).hexdigest()
    if getattr(v,'control_subset_samples',0):sources['vmc_control_subset.py']=hashlib.sha256((here/'vmc_control_subset.py').read_bytes()).hexdigest()
    if getattr(v,'control_subset_progressive',False):sources['vmc_control_progressive.py']=hashlib.sha256((here/'vmc_control_progressive.py').read_bytes()).hexdigest()
    if getattr(v,'optimal_tr_phase',False):sources['fullpf_tr_phase.py']=hashlib.sha256((here/'fullpf_tr_phase.py').read_bytes()).hexdigest()
    report.update(source_hashes=sources,Ns=full.g.Ns,Nf=full.nf,geometry=cfg['geometry'],L1=cfg['L1'],L2=cfg['L2'],
                  t=cfg['t'],t1=cfg['t1'],t2=cfg['t2'],V=cfg['V'],backflow=cfg['backflow'],
                  jastrow_shells=cfg['jastrow_shells'],seed=cfg['seed'],ansatz='pfaffian',
                  steps_completed=len(history),initial_parameter_sha256=parent_sha,
                  final_parameter_sha256=vap.digest(expanded),reduced_parameter_sha256=vap.digest(tp),
                  restricted_periodic72=tied,computed_projection_images=len(sec.coeff))
    if level!='raw':
        report['projection']=physical.description()
    elif raw_plan is not None:
        report.update(raw_schedule=raw_plan,warm_start_V=source_cfg.get('V'),
                      warm_start_parameter_sha256=parent_sha if source is not None else None)
    vap.save_npz(stage/'final_params.npz',theta=expanded)
    vap.save_npz(stage/'reduced_params.npz',theta=tp)
    if level=='raw':
        if cfg.get('momentum_seed') is not None:
            sources['momentum_stratified_seeds.py']=hashlib.sha256((here/'momentum_stratified_seeds.py').read_bytes()).hexdigest()
        sources['periodic72_hybrid_schedule.py']=hashlib.sha256((here/'periodic72_hybrid_schedule.py').read_bytes()).hexdigest()
        # Baseline shares old observable definitions and an independent pool.
        from fullpf_projected_correlations import measure_correlations
        sampler=vap.sampler(full,sec,v,3)
        x,logs,_=sampler.draw(expanded,raw_order_count,v.eval_burn,v.eval_thin)
        obs=measure_correlations(full,expanded,x,logs,sec,stage,v.chains,0,seed+3,subgroup=supercell_maps(p) if tied else None,competition_only=raw_fast)
        report.update(obs)
        if a.raw_basis!='off':
            from fullpf_order import measure
            from fullpf_projected_order import ProjectedObservables
            report.update(measure(full,expanded,x,stage,v.chains,a.opts['origins'],seed+4,
                                  a.raw_basis,projection=ProjectedObservables(sec,logs,v.chains,seed+5,0)))
    runner.write_json(summaryfile,report)
    return tp,header,report


def record(level,i,state,measurement,report,parent,physical,is_final):
    return dict(level=level,index=i,run_dir=str(state),measurement_dir=str(measurement),
                parameter_sha256=report['final_parameter_sha256'],
                parent_parameter_sha256=parent,is_final=is_final,
                projection=None if physical is None else physical.description())


def release_stage(a,source,folder,physical,s,seed):
    opts=dict(a.opts,probes=0,full_from=0,eval_probes=0)
    out=staged.available_dir(folder/'state',checkpoint=s['steps']>0)
    if (out/'summary.json').exists():
        report=read(out/'summary.json');cfg=read(out/'config.json')
        if (not cfg.get('released_periodic72') or cfg.get('restricted_periodic72') or
                cfg.get('source_theta_sha256')!=staged.param_sha(source) or
                cfg.get('projection')!=physical.description() or report.get('steps_completed')!=s['steps']):
            raise ValueError('Existing release stage is incompatible')
        staged.param_sha(out);return out,report
    cmd=staged.train_args(opts,s,source,out,seed)
    cmd+=['--release-periodic72','--release-jitter',a.release_jitter,'--release-seed',seed+13]
    if out.exists() and (out/'checkpoint.npz').exists():
        cmd+=['--resume','--reuse-complete']
    staged.run_cmd('run_fullpf_vap.py',cmd,folder/'training.log')
    return out,read(out/'summary.json')


def continue_final(a,source,folder,physical,s,seed,V):
    """Full-VAP continuation in V; never tie parameters or project a second time."""
    folder.mkdir(exist_ok=True)
    opts=dict(a.opts,probes=0,full_from=0,eval_probes=0,correlation_probes=0,order_probes=0)
    s=dict(s,steps=a.final_continuation_steps)
    source_cfg=read(source/'config.json');source_sha=staged.param_sha(source)
    out=staged.available_dir(folder/'state',checkpoint=s['steps']>0)
    cmd=staged.train_args(opts,s,source,out,seed)+['--target-v',V]
    if (out/'summary.json').exists():
        cfg=read(out/'config.json');report=read(out/'summary.json')
        if (cfg.get('restricted_periodic72') or cfg.get('projection')!=physical.description()
                or cfg.get('source_theta_sha256')!=source_sha or cfg.get('source_V')!=source_cfg['V']
                or cfg.get('V')!=V or report.get('steps_completed')!=s['steps']
                or report.get('source_V')!=source_cfg['V'] or report.get('V')!=V):
            raise ValueError('Saved final V continuation does not match source, sector or budget')
        staged.param_sha(out)
        if s['steps']:
            # VAP validates the complete checkpoint signature and reuses the
            # independent evaluation if its file hashes still match.
            cmd+=['--resume','--reuse-complete']
            staged.run_cmd('run_fullpf_vap.py',cmd,folder/'training.log')
    else:
        if (out/'checkpoint.npz').exists():
            cmd+=['--resume','--reuse-complete']
        staged.run_cmd('run_fullpf_vap.py',cmd,folder/'training.log')
    report=read(out/'summary.json')
    # The two same-V symmetry trajectory plots must follow a real raw parent.
    # This branch has a previous-V parent, so it belongs in its own comparison.
    runner.write_json(out/'symmetry_stage_meta.json',dict(level='final_continuation',
                      is_final=False,workflow=str(folder.parent),cross_V=True))
    order=staged.measure_stage(opts,s,out,folder,seed+1,opts['basis'])
    return out,report,order


def comparison_row(V,seed,raw_state,raw_report,raw_order,continued=None):
    row=dict(V=V,seed=seed,raw_route_dir=str(raw_state),raw_route_E_per_site=raw_report['E_per_site'],
             raw_route_error=raw_report.get('chain_error_per_site'))
    keys=('S_LC_opposite','S_LC_same','CO_ps_xy_qmax','CO_ps_even_xy_qmax',
          'CO_ps_odd_xy_qmax','S_CO_N_over_Ntriangle','S_CO_over_Ntriangle')
    def orders(prefix,root):
        d=read(root/'summary.json')
        for k in keys:
            row[prefix+'_'+k]=d.get(k)
            row[prefix+'_'+k+'_error']=d.get(k+'_error')
    orders('raw_route',raw_order)
    if continued is None:
        row.update(final_continuation_dir=None,winner='raw_route',comparison_status='anchor')
    else:
        root,report,order=continued
        gap=report['E_per_site']-raw_report['E_per_site']
        err=report.get('chain_error_per_site')
        raw_err=row['raw_route_error']
        row.update(final_continuation_dir=str(root),final_continuation_E_per_site=report['E_per_site'],
                   final_continuation_error=err,final_continuation_source_V=report['source_V'],
                   delta_E_per_site=gap,delta_E_error=float(np.hypot(err,raw_err)) if err is not None and raw_err is not None else None,
                   winner='final_continuation' if gap<0 else 'raw_route',comparison_status='compared')
        orders('final_continuation',order)
    return row


def import_periodic(a,p,full):
    source=Path(a.start_periodic_run)
    cfg=read(source/'config.json')
    summary=read(source/'summary.json')
    keys={'L1':a.L1,'L2':a.L2,'t':a.t,'t1':a.t1,'t2':a.t2,'backflow':a.backflow,
          'jastrow_shells':a.jastrow_shells}
    if cfg.get('ansatz')!='pfaffian' or summary.get('Nf')!=full.nf or any(cfg.get(k)!=v for k,v in keys.items()):
        raise ValueError('Existing periodic run model/particle count differs')
    if summary.get('steps_completed',0)<summary.get('target_steps',cfg.get('steps',0)):
        raise ValueError('Existing periodic source has not completed training')
    with np.load(source/'final_params.npz',allow_pickle=False) as z:
        theta=z['theta'].copy()
    if summary.get('final_parameter_sha256') and vap.digest(theta)!=summary['final_parameter_sha256']:
        raise ValueError('Existing periodic state hash does not match')
    # For a physical 72-site torus full and reduced parameter counts
    # coincide; use source metadata before relying on the two shapes.
    if cfg.get('geometry')=='periodic72' and theta.shape==(p.nparam,):
        return theta
    if theta.shape==(full.nparam,):
        return restrict(full,p,theta)
    if theta.shape==(p.nparam,):
        raise ValueError('Reduced input lacks periodic72 geometry metadata')
    raise ValueError('Invalid existing periodic parameter layout')


def scan_seed(a,seed):
    opts=a.opts
    out=Path(a.output).resolve()
    out.mkdir(parents=True,exist_ok=True)
    previous=None; previous_raw=None; previous_final=None; comparisons=[]
    from momentum_stratified_seeds import target_plan,initialize as momentum_initialize
    for V in a.V_values:
        cfg=config(a,seed,V)
        g,nf=runner.geometry(cfg)
        full=runner.make_trial(g,nf,cfg);p=periodic_trial(full,cfg)
        if a.random_kind=='sector_irrep':
            from slater_sector_seeds import pf_plan
            seed_plan=pf_plan(g,seed,getattr(a,'gauge_sectors',False),nf)
        else:seed_plan=target_plan(g,seed) if a.random_kind=='sector' else None
        if seed_plan is not None and (a.sector_mode=='fixed' or a.start_periodic_run):
            raise ValueError('Targeted random seeds require sector-mode all/raw-only, no imported start')
        if seed_plan is not None and not seed_plan['compatible_periodic72']:
            p=None
        if a.sector_mode=='fixed':
            stages=staged.plan(g,opts)
            for s in stages:
                quotient(p,projectors(g,s['momentum'],s['point'],s['tr'],s['phase']))
            for s in stages:s['is_final']=False
            target=stages[-1]
            stages.append(dict(target,index=len(stages)+1,level='release',steps=a.release_steps,is_final=True))
        folder=out/f'V_{V:g}'.replace('.','p')/seed
        folder.mkdir(parents=True,exist_ok=True)
        manifest=folder/'symmetry_stages.json'
        if previous is not None and a.scan_mode=='continuation':
            tp=previous.copy()
            if seed_plan is not None:
                previous_cfg=read(previous_raw/'config.json')
                cfg['momentum_seed']=previous_cfg['momentum_seed']
                if not previous_cfg.get('restricted_periodic72'):p=None
        elif a.start_periodic_run is not None:
            tp=import_periodic(a,p,full)
        elif seed_plan is not None:
            try:
                tp,diagnostics=momentum_initialize(full,seed_plan,a.seed_amplitude,a.random_amplitude,
                    branch_rng_seed(a.rng_seed,seed),p,irrep_trials=getattr(a,"irrep_start_trials",0))
            except ValueError as ex:
                if p is None or 'unreachable in invariant pair chart' not in str(ex):raise
                p=None
                tp,diagnostics=momentum_initialize(full,seed_plan,a.seed_amplitude,a.random_amplitude,
                    branch_rng_seed(a.rng_seed,seed),irrep_trials=getattr(a,"irrep_start_trials",0))
            cfg['momentum_seed']=diagnostics
            print('[targeted random]',diagnostics,flush=True)
        else:
            tp=p.initialize(seed,a.seed_amplitude,a.jitter,branch_rng_seed(a.rng_seed,seed))
        raw=folder/'raw'
        warm=previous_raw if previous is not None and a.scan_mode=='continuation' else None
        schedule=raw_schedule.plan(a,anchor=warm is None,chains=opts['chains'])
        tp,_,report=restricted_stage(a,full,p,tp,cfg,raw,warm,projectors(g,'off','none'),schedule['steps'],
                                     'raw',stable_seed(opts['seed'],seed,V,'raw'),raw_plan=schedule)
        previous=tp.copy();previous_raw=raw
        if a.sector_mode!='fixed':
            if a.sector_mode=='all':
                from run_fullpf_sector_search import run_all
                nsteps=a.sector_steps if a.sector_steps is not None else a.opts['translation_steps']+a.opts['point_steps']+a.release_steps
                run_all(raw,folder/'sector_search',dict(opts,release_jitter=a.release_jitter,release_steps=a.release_steps,
                                  intermediate_order_samples=a.intermediate_order_samples),
                        nsteps,a.sector_screen_samples,a.sector_budget)
            continue
        parent=raw
        parent_sha=report['final_parameter_sha256']
        records=[record('raw',0,raw,raw,report,None,None,False)]
        spec=dict(version=1,raw_dir=str(raw),raw_parameter_sha256=parent_sha,
                  options=opts,plan=stages,workflow_kind='periodic72_hybrid',
                  x_order=opts['x_order'],y_order=opts['y_order'])
        def save(complete=False,blocked=None):
            runner.write_json(manifest,dict(**spec,records=records,complete=complete,blocked_stage=blocked))
        save()
        raw_final=None
        for s in stages:
            physical=projectors(g,s['momentum'],s['point'],s['tr'],s['phase'])
            root=folder/f'{s["index"]:02d}_{s["level"]}';root.mkdir(exist_ok=True)
            try:
                if s['level']=='release':
                    state,report=release_stage(a,parent,root,physical,s,stable_seed(opts['seed'],seed,V,s['level']))
                else:
                    state=root/'state'
                    tp,_,report=restricted_stage(a,full,p,tp,cfg,state,parent,physical,s['steps'],
                                              s['level'],stable_seed(opts['seed'],seed,V,s['level']))
                runner.write_json(state/'symmetry_stage_meta.json',dict(level=s['level'],
                    is_final=s['is_final'],workflow=str(folder)))
                basis=opts['basis'] if s['is_final'] else opts['intermediate_basis']
                measurement_opts=dict(opts,correlation_probes=0,order_probes=0) if s['is_final'] else opts
                order=staged.measure_stage(measurement_opts,s,state,root,stable_seed(opts['seed'],seed,V,s['level'],'measure'),basis)
                records.append(record(s['level'],s['index'],state,order,report,parent_sha,physical,s['is_final']))
                save(complete=s['is_final'])
                parent=state;parent_sha=report['final_parameter_sha256']
                if s['is_final']:
                    raw_final=(state,report,order)
            except staged.SectorUnavailable as err:
                save(blocked=dict(level=s['level'],reason=str(err)))
                break
        if a.final_continuation:
            if raw_final is None:
                previous_final=None
                continue
            continued=None; unavailable=None
            if previous_final is not None:
                final=stages[-1]
                physical=projectors(g,final['momentum'],final['point'],final['tr'],final['phase'])
                try:
                    continued=continue_final(a,previous_final,folder/'final_continuation',physical,final,
                                             stable_seed(opts['seed'],seed,V,'final_continuation'),V)
                except staged.SectorUnavailable as err:
                    unavailable=str(err)
            # Retain the continuation branch even when its noisy energy loses.
            # It tracks a separate variational basin, not the current winner.
            previous_final=(continued or raw_final)[0]
            row=comparison_row(V,seed,*raw_final,continued)
            if unavailable is not None:
                row.update(comparison_status='continuation_unavailable',reason=unavailable)
            runner.write_json(folder/'final_branch_comparison.json',row)
            comparisons.append(row)
            runner.write_csv(out/f'final_branch_comparison_{seed}.csv',comparisons)
    if opts['auto_scan']:
        staged.scan(out,opts)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--L1',type=int,default=2);parser.add_argument('--L2',type=int,default=2)
    parser.add_argument('--filling',default='11/36');parser.add_argument('--nf',type=int)
    parser.add_argument('--t',type=float,default=1.);parser.add_argument('--t1',type=float,default=-.5)
    parser.add_argument('--t2',type=float,default=.5)
    parser.add_argument('--backflow',choices=['none','bond'],default='bond')
    parser.add_argument('--jastrow-shells',type=int,default=4)
    parser.add_argument('--V-values',type=float,nargs='+')
    parser.add_argument('--V-min',type=float);parser.add_argument('--V-max',type=float);parser.add_argument('--V-step',type=float)
    parser.add_argument('--direction',choices=['up','down'],default='down')
    parser.add_argument('--scan-mode',choices=['independent','continuation'],default='continuation')
    parser.add_argument('--seeds',nargs='+',default=PRESETS)
    parser.add_argument('--random-seeds',type=int,default=20)
    parser.add_argument('--seed-index',type=int);parser.add_argument('--list-seeds',action='store_true')
    parser.add_argument('--gauge-sectors',action='store_true',help='Even-N gauge-compensated point group, competition-only in all-sector mode')
    parser.add_argument('--random-kind',choices=['mixed','normal','pair','sector','sector_irrep'],default='mixed')
    parser.add_argument('--random-amplitude',type=float,default=.5)
    parser.add_argument('--irrep-start-trials',type=int,default=0,help='Try exact point-irrep-weighted determinant shells per targeted random seed (0 retains old starts)')
    parser.add_argument('--rng-seed',type=int,default=2026)
    parser.add_argument('--seed-amplitude',type=float,default=.09);parser.add_argument('--jitter',type=float,default=.01)
    parser.add_argument('--raw-steps',type=int,default=120);parser.add_argument('--continuation-steps',type=int,default=80)
    parser.add_argument('--raw-samples',type=int,default=2048);parser.add_argument('--raw-lr',type=float)
    parser.add_argument('--raw-shift',type=float);parser.add_argument('--raw-burn-steps',type=int,default=16)
    parser.add_argument('--raw-micro',type=int,help='Raw-only sweep size; otherwise inherit --micro')
    parser.add_argument('--raw-thin',type=int,help='Raw-only training thinning; otherwise inherit --thin')
    parser.add_argument('--sr-mixed-iterations',type=int,default=0,help='Optional single-precision CG warm start, final exact residual')
    parser.add_argument('--order-micro',type=int);parser.add_argument('--order-thin',type=int)
    parser.add_argument('--order-competition-only',action='store_true',help='Fast exact LC/CO/CDW for projected order stages whose basis is off')
    parser.add_argument('--raw-sr-parameter-row-rank',type=int,help='Raw-only parameter row CG preconditioner rank override')
    parser.add_argument('--raw-sr-mixed-iterations',type=int,help='Raw-only mixed SR iteration override')
    parser.add_argument('--raw-sr-mixed-dual',action=argparse.BooleanOptionalAction,default=None,help='Raw-only mixed compact sample factor override')
    raw_schedule.add_arguments(parser)
    parser.add_argument('--sector-mode',choices=['all','raw-only','fixed'],default='all',
        help='Default: all physical momenta and little-group irreps; fixed is explicit legacy sector only')
    parser.add_argument('--sector-steps',type=int,help='Direct combined-sector VAP updates; defaults to translation+point+release')
    parser.add_argument('--sector-screen-samples',type=int,default=1024)
    parser.add_argument('--intermediate-order-samples',type=int,default=2048)
    parser.add_argument('--sector-budget',type=int,default=2,help='Default 2 TR-distinct exploratory sectors; 0 exhaustive')
    parser.add_argument('--final-continuation',action='store_true',
                        help='Also continue the previous unrestricted fully projected state, independently of raw')
    parser.add_argument('--final-continuation-steps',type=int,help='Defaults to release steps')
    parser.add_argument('--projected-overlap-fraction',type=float,default=0.,help='Optional initial overlap-only fraction per all-sector VAP stage')
    parser.add_argument('--optimal-tr-phase',action='store_true',help='Optional one real-component VAP using optimal phase from the complex energy pool')
    parser.add_argument('--raw-control',choices=['energy','overlap'],default='energy')
    parser.add_argument('--raw-overlap-fraction',type=float,default=0.,help='Optional fraction of each V raw stage using overlap-only trust region before energy control (experimental)')
    parser.add_argument('--raw-basis',choices=['off','ab','extended'],default='off')
    parser.add_argument('--raw-order-samples',type=int,help='Independent raw correlation budget; inherits order-samples if unset')
    parser.add_argument('--raw-competition-only',action='store_true',help='Raw LC/CO/CDW only, no pair/orbital/bond maps; requires raw-basis off')
    parser.add_argument('--release-steps',type=int,default=12)
    parser.add_argument('--release-jitter',type=float,default=.005)
    parser.add_argument('--start-periodic-run',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',action='store_true',help='Completed compatible stages are always reused')
    staged.add_options(parser)
    a=parser.parse_args(argv)
    g=None;planner=None
    if a.gauge_sectors and a.sector_mode=='fixed':parser.error('Gauge sectors require all/raw-only mode, or use run_gauge_vmc_sector.py')
    if a.gauge_sectors and a.random_kind!='sector_irrep' and a.random_seeds!=0:
        parser.error('Use RANDOM_KIND=sector_irrep for gauge-aware random seeds')
    if a.random_kind in ('sector','sector_irrep'):
        g,ng=runner.geometry(dict(geometry='fullpf72',L1=a.L1,L2=a.L2,t=a.t,t1=a.t1,t2=a.t2,filling=a.filling,nf=a.nf))
        if a.gauge_sectors and ng%2:parser.error('Gauge sectors require even Nf')
        if a.random_kind=='sector_irrep':
            from slater_sector_seeds import pf_plan,roster
            planner=lambda g,seed:pf_plan(g,seed,a.gauge_sectors,ng)
            if a.random_seeds==-1:a.random_seeds=len(roster(g,a.gauge_sectors,ng))
        else:
            from momentum_stratified_seeds import target_plan
            planner=target_plan
    if a.random_seeds<0:parser.error('RANDOM_SEEDS=-1 requires RANDOM_KIND=sector_irrep')
    seeds=seed_candidates(a.seeds,a.random_seeds)
    if a.list_seeds:
        for i,seed in enumerate(seeds):
            plan=planner(g,seed) if planner else None
            detail='' if plan is None else f"\t{plan['target_momentum']}\t{plan.get('target_point','')}\t{plan['background']}\t{'periodic72' if plan['compatible_periodic72'] else 'full'}"
            # Legacy sector plan retains its original four columns.
            if a.random_kind=='sector' and plan is not None:
                detail=f"\t{plan['target_momentum']}\t{plan['background']}\t{'periodic72' if plan['compatible_periodic72'] else 'full'}"
            print(f'{i}\t{seed}'+detail)
        return
    if a.output is None:
        parser.error('Supply --output')
    if a.seed_index is not None:
        if not 0<=a.seed_index<len(seeds):parser.error('Invalid seed index')
        seeds=[seeds[a.seed_index]]
    if a.start_periodic_run and len(seeds)!=1:parser.error('Existing periodic state requires a single seed')
    a.opts=staged.resolved(vars(a),dict(point='c3',threads=3,sr_blas_threads=3,batch=64,max_mib=8192,micro=55))
    if a.raw_sr_parameter_row_rank is not None and not 0<=a.raw_sr_parameter_row_rank<=512:parser.error('Raw row rank must be in 0..512')
    if any(v is not None and not 0<=v<=300 for v in (a.sr_mixed_iterations,a.raw_sr_mixed_iterations)):parser.error('Mixed SR iterations must be in 0..300')
    if a.sr_mixed_iterations:a.opts['sr_mixed_iterations']=a.sr_mixed_iterations
    if a.optimal_tr_phase:a.opts['optimal_tr_phase']=True
    if a.gauge_sectors:a.opts['gauge_sectors']=True
    if not 0<=a.projected_overlap_fraction<1 or (a.projected_overlap_fraction and a.sector_mode!='all'):parser.error('Projected overlap fraction needs 0<=fraction<1 in all-sector mode')
    if a.projected_overlap_fraction:a.opts['projected_overlap_fraction']=a.projected_overlap_fraction
    for k in ('order_micro','order_thin'):
        val=getattr(a,k)
        if val is not None:
            if val<1:parser.error('Order sampling overrides must be positive')
            a.opts[k]=val
    if a.order_competition_only:a.opts['order_competition_only']=True
    if not 0<=a.irrep_start_trials<=128:parser.error('Invalid irrep start trials (0..128)')
    if not 0<=a.raw_overlap_fraction<1 or (a.raw_overlap_fraction and a.raw_control!='energy'):parser.error('RAW_OVERLAP_FRACTION needs 0<=fraction<1 and raw energy control')
    if any(v is not None and v<1 for v in (a.raw_micro,a.raw_thin)):parser.error('Invalid raw sampling override')
    if a.raw_order_samples is not None and (a.raw_order_samples<a.opts['chains'] or a.raw_order_samples%a.opts['chains']):parser.error('Raw order samples must be a positive multiple of chains')
    if a.raw_competition_only and a.raw_basis!='off':parser.error('Raw competition-only requires raw-basis off')
    if a.raw_samples%a.opts['chains'] or a.raw_samples<a.opts['chains'] or min(a.raw_steps,a.continuation_steps,a.release_steps)<0:
        parser.error('Invalid raw/release iteration or sample counts')
    if a.sector_mode!='fixed' and a.final_continuation:
        parser.error('Final-to-final continuation is currently for an explicitly fixed sector only; all-sector search uses independent raw->raw starts')
    if a.sector_mode=='all':
        if (a.intermediate_order_samples<a.opts['chains'] or a.intermediate_order_samples%a.opts['chains']
                or a.sector_screen_samples<4*a.opts['chains'] or a.sector_screen_samples%a.opts['chains']
                or a.sector_budget<0 or (a.sector_steps is not None and a.sector_steps<1)
                or (a.sector_steps is None and a.opts['translation_steps']+a.opts['point_steps']+a.release_steps<1)):
            parser.error('Invalid all-sector screen/optimization budget')
        print('[sector search] all allowed physical q and little-group irreps; fixed --momentum/--point do not restrict this search',flush=True)
    if a.sector_mode=='fixed':
        print('[WARNING] Fixed-sector VAP: not a cross-sector ground-state search',flush=True)
    if a.final_continuation_steps is None:
        a.final_continuation_steps=a.release_steps
    if a.final_continuation_steps<0 or (a.final_continuation and a.scan_mode!='continuation'):
        parser.error('Final continuation needs continuation scan and a nonnegative budget')
    try:
        for anchor in (True,False):
            raw_schedule.plan(a,anchor,a.opts['chains'])
    except ValueError as err:
        parser.error(str(err))
    if (not np.isfinite(a.release_jitter) or a.release_jitter<=0):
        parser.error('Use a positive relative nonperiodic jitter for release')
    args=vars(a).copy();args['default_v_range']=[1.5,3.5,.2]
    a.V_values=runner.build_v_values(args)
    from vmc_run_lock import writer_lock
    for seed in seeds:
        with writer_lock(a.output,seed):scan_seed(a,seed)


if __name__=='__main__':
    main()
