#!/usr/bin/env python3
"""Full-space number-conserving Slater/Jastrow/backflow, ordinary all-sector VAP.

One seed per array task; raw -> raw continuation in V. All allowed physical
momenta and actual little-group irreps are screened before an exploratory
shortlist. No fixed Gamma default, no pairing amplitudes/observables.
"""
import argparse,hashlib,json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
import run_unrestricted_vmc as runner
import run_fullpf_vap as io
from unrestricted_ansatz import sr_direction,block_error
from fullpf_projected import ProjectedPool,sr_system
from fullpf_stats import energy_diagnostics
from fullpf_symmetry import projectors
from fullpf_sector_search import enumerate_sectors
from periodic72_ansatz import seed_candidates,branch_rng_seed
from momentum_stratified_seeds import initialize
from slater_sector_seeds import plan as seed_plan,roster,shortlist
from slater_projected import SlaterSampler,image_logs,image_energy_logs,evaluate,screen
import periodic72_hybrid_schedule as raw_schedule
from slater_correlations import measure
PRESETS=['normal','sd','isd','ps_co_even','ps_co_odd','lc_same','lc_opposite','sdw']

def stable(*args):
    return int.from_bytes(hashlib.sha256(repr(args).encode()).digest()[:4],'little')

def read(p):return json.loads(Path(p).read_text())

def make(a,seed,V):
    cfg=dict(geometry='fullpf72',L1=a.L1,L2=a.L2,t=a.t,t1=a.t1,t2=a.t2,
             filling=a.filling,nf=a.nf,V=V,seed=seed,ansatz='slater',backflow=a.backflow,
             jastrow_shells=a.jastrow_shells,random_kind='normal',kernel_backend='numba',
             trial_kind='slater_fullspace',rng_seed=a.rng_seed)
    g,nf=runner.geometry(cfg);t=runner.make_trial(g,nf,cfg);t.pf_threads=a.threads
    t.slater_shells=a.jastrow_shells
    cfg.update(Ns=g.Ns,Nf=nf,nparam=t.nparam)
    if getattr(a,'gauge_sectors',False):cfg['gauge_sectors']=True
    return t,cfg

def chain(t,sec,a,seed,raw_burn=None):
    return SlaterSampler(t,sec,seed,a.chains,a.micro,a.global_probability,a.correction_span,
                         a.raw_burn if raw_burn is None else raw_burn,a.balanced_probability,a.local_filter,a.global_filter)

def sampled_energy(t,theta,sec,V,a,seed):
    start=perf_counter()
    c=chain(t,sec,a,seed)
    x,logs,stats=c.draw(theta,a.eval_samples,a.eval_burn,a.eval_thin)
    sampled=perf_counter();pool=ProjectedPool(sec,x,logs)
    el=evaluate(t,theta,sec,pool.occ,pool.logs,V)[0][pool.index]
    mean=el.mean();result=energy_diagnostics(el,a.chains)
    result.update(E=float(mean.real),E_imag=float(mean.imag),E_per_site=float(mean.real/t.g.Ns),
        variance_per_site=float(np.mean(abs(el-mean.real)**2)/t.g.Ns),
        block_error_per_site=block_error(el,a.chains)/t.g.Ns,samples=len(el),sampler=stats,
        sampling_seconds=sampled-start,evaluation_seconds=perf_counter()-sampled)
    result['chain_error_per_site']=result.get('energy_chain_error',block_error(el,a.chains))/t.g.Ns
    if getattr(a,'optimal_tr_phase',False) and sec.q is not None and not sec.real and np.max(abs(sec.coeff.imag))<1e-12:
        from fullpf_tr_phase import optimal_real_phase
        try:result['tr_phase_screen']=optimal_real_phase(pool.logpsi[pool.index],el,a.chains,t.g.Ns)
        except (ValueError,np.linalg.LinAlgError) as exc:result['tr_phase_screen']=dict(resolved=False,reason=str(exc))
    return result

def step(t,theta,c,V,a,samples,lr,shift,burn,chart=None):
    def lift(u):return u if chart is None else chart.lift(u)
    full=lift(theta)
    start=perf_counter();x,logs,stats=c.draw(full,samples,burn,a.thin)
    draw=perf_counter();pool=ProjectedPool(c.sector,x,logs)
    el,z,j=evaluate(t,full,c.sector,pool.occ,pool.logs,V,True,a.max_mib,chart)
    evaluated=perf_counter()
    with threadpool_limits(limits=a.sr_blas_threads or a.threads,user_api='blas'):
        d,g,f=sr_system(t if chart is None else chart,c.sector,pool.weights,el,z,j,a.max_mib)
        del z,j
        direction,info=sr_direction(d,g,shift,tol=a.cg_tol,maxiter=a.cg_maxiter,
                             solver='auto',dual_max_rows=a.dual_rows,sample_force=f,
                             precondition_rank=a.sr_precondition_rank,mixed_until=getattr(a,'sr_mixed_iterations',0),mixed_max_mib=a.max_mib,
                             parameter_row_rank=getattr(a,'sr_parameter_row_rank',0))
        if not np.isfinite(direction).all() or g@direction<0:raise FloatingPointError('Invalid SR direction')
        delta=-lr*direction
        delta*=min(1.,a.max_norm/max(np.linalg.norm(delta),1e-300),
                    a.radius/max(np.linalg.norm(d@delta),1e-300))
        del d
    solved=perf_counter();energy=float((pool.weights@el).real)
    accepted=False;candidate=None;ess=0.;logs_new=None
    subset=getattr(a,'control_subset_samples',0)
    subset_active=(a.control=='energy' and 4*a.chains<=subset<len(pool.index) and subset%a.chains==0)
    subset_report=None
    for attempt in range(a.max_backtracks+1):
        new=theta+delta
        try:
            new_full=lift(new);prep=t.prepare(new_full);roots=None
            if (a.control=='energy' and not subset_active and t.nf>=40 and t.g.Ns>=144 and prep.has_backflow
                    and a.min_ess<=.9 and 4*pool.logs.nbytes<=a.max_mib*2**20):
                logs_new,roots=image_energy_logs(prep,c.sector,pool.occ,V)
            else:logs_new=image_logs(prep,c.sector,pool.occ)
            lp=__import__('fullpf_projected_sampler').coherent_logs(logs_new,c.sector)
            logw=2*(lp.real-pool.logpsi.real)
            if np.isfinite(logw).any():
                w=pool.weights*np.exp(logw-np.max(logw));w/=w.sum()
                ess=1/np.sum(w*w/pool.weights)
                if ess>=a.min_ess:
                    if a.control=='energy':
                        mask=w>0
                        if subset_active:
                            from vmc_control_subset import evaluate_gate
                            if getattr(a,'control_subset_progressive',False):
                                from vmc_control_progressive import progressive_gate as evaluate_gate
                            def eval_ids(ids):return evaluate(t,new_full,c.sector,pool.occ[ids],logs_new[ids],V)[0]
                            subset_report,_,vals=evaluate_gate(pool,w,el,a.chains,subset,1e-4*(g@delta),
                                eval_ids,getattr(a,'control_subset_sigma',4.),a.min_ess)
                            if subset_report['accept']:candidate=energy+subset_report['delta'];accepted=True
                            else:
                                candidate=float((w[mask]@vals[mask]).real)
                                accepted=candidate<=energy+1e-4*(g@delta)
                        else:
                            new_el=evaluate(t,new_full,c.sector,pool.occ[mask],logs_new[mask],V,image_energy=None if roots is None else roots[mask])[0]
                            candidate=float((w[mask]@new_el).real)
                            accepted=candidate<=energy+1e-4*(g@delta)
                    else:accepted=True
            if accepted:theta=new;break
        except (ValueError,FloatingPointError,np.linalg.LinAlgError):
            pass
        delta*=.5
    if subset_active:
        info.update(control_subset=subset_report,reweighted_E_is_subset_estimate=bool(subset_report and subset_report['accept']))
    c.retain_endpoints(lift(theta),pool,logs_new if accepted else pool.logs)
    end=perf_counter()
    return theta,dict(E_per_site=energy/t.g.Ns,reweighted_E_per_site=None if candidate is None else candidate/t.g.Ns,
        **stats,samples=samples,unique=len(pool.occ),accepted=accepted,ess_fraction=float(ess),
        backtracks=attempt,learning_rate=lr,sr_shift=shift,gradient_norm=float(np.linalg.norm(g)),
        step_norm=float(np.linalg.norm(delta)) if accepted else 0.,
        sampling_seconds=draw-start,energy_gradient_seconds=evaluated-draw,
        sr_seconds=solved-evaluated,control_seconds=end-solved,total_seconds=end-start,**info)

def stage_options(a,level):
    # Override only the physical raw-stage sampling kernel. New settings
    # do not leak into an old stage key when the effective values match.
    opts=SimpleNamespace(**vars(a))
    if level=='raw':
        for k in ('micro','thin','sr_mixed_iterations','sr_parameter_row_rank'):
            value=getattr(a,'raw_'+k,None)
            if value is not None:setattr(opts,k,value)
    return opts

def stage(a,t,cfg,theta,sec,folder,steps,level,source=None,schedule=None,chart=None):
    a=stage_options(a,level)
    physical=sec
    def lift(u):return u if chart is None else chart.lift(u)
    if chart is not None:sec=chart.quotient(physical)
    folder=folder.resolve();folder.mkdir(parents=True,exist_ok=True)
    parent=io.digest(lift(theta))
    opts={k:v for k,v in vars(a).items() if k not in
          ('output','list_seeds','seed_index','V_values','V_min','V_max','V_step','seeds','random_seeds','auto_scan','sector_mode','start_raw_root','sector_budget','sector_labels','sector_screen_samples','sector_screen_method','sector_steps','scan_root','resume','release_steps','release_jitter','raw_chart','start_legacy_root','intermediate_order_samples','raw_order_samples','raw_micro','raw_thin','raw_sr_mixed_iterations','raw_sr_parameter_row_rank','raw_overlap_fraction','projected_overlap_fraction','irrep_start_trials','order_micro','order_thin','quantum_samples')}
    # The phase-specific schedule is frozen; mode can change from raw-only to all.
    for k in ('balanced_probability','local_filter','global_filter'):
        if not opts.get(k):opts.pop(k,None)
    if not opts.get('sr_parameter_row_rank',0):opts.pop('sr_parameter_row_rank',None)
    if not opts.get('sr_mixed_iterations',0):opts.pop('sr_mixed_iterations',None)
    if not opts.get('control_subset_samples',0):
        opts.pop('control_subset_samples',None);opts.pop('control_subset_sigma',None)
    if not opts.get('control_subset_progressive',False):opts.pop('control_subset_progressive',None)
    if not opts.get('competition_only',False):opts.pop('competition_only',None)
    if not opts.get('gauge_sectors',False):opts.pop('gauge_sectors',None)
    if not opts.get('optimal_tr_phase',False) or level=='raw':opts.pop('optimal_tr_phase',None)
    opts.pop('tr_phase_budget',None) # only controls which stages are scheduled
    if level=='raw':
        for k in ('tr','tr_steps','samples'):
            opts.pop(k,None)
    overlap_label='raw_overlap_steps' if level=='raw' else 'projected_overlap_steps'
    fraction=getattr(a,'raw_overlap_fraction',0.) if level=='raw' else getattr(a,'projected_overlap_fraction',0.)
    overlap_steps=int(steps*fraction)
    if overlap_steps:opts[overlap_label]=overlap_steps
    order_budget=(a.raw_order_samples or a.order_samples) if level=='raw' else (min(a.intermediate_order_samples,a.order_samples) if a.intermediate_order_samples else a.order_samples)
    spec=dict(model=cfg,projector=physical.description(),parent=parent,steps=steps,level=level,schedule=schedule,options=opts)
    if order_budget!=a.order_samples:spec['order_stage_samples']=order_budget
    if chart is not None:spec['chart']=chart.counts
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    conf=folder/'config.json';summary=folder/'summary.json'
    if conf.exists():
        if read(conf).get('stage_key')!=key:raise ValueError(f'Incompatible resume at {folder}')
    else:
        runner.write_json(conf,dict(cfg,stage_key=key,steps=steps,projection=None if level=='raw' else physical.description(),
                          restricted_chart=chart is not None,reduced_nparam=t.nparam if chart is None else chart.nparam,
                          computed_images=len(sec.coeff),sampling_micro=a.micro,sampling_thin=a.thin,
                          sampling_sr_mixed_iterations=getattr(a,'sr_mixed_iterations',0),
                          sampling_sr_parameter_row_rank=getattr(a,'sr_parameter_row_rank',0),
                          source_run=None if source is None else str(source),
                          source_theta_sha256=(None if source is None else io.digest(np.load(Path(source)/'final_params.npz')['theta'])),
                          initial_theta_sha256=parent,
                          raw_schedule=schedule,level=level,**({overlap_label:overlap_steps} if overlap_steps else {})))
    if summary.exists():
        report=read(summary);u=np.load(folder/'final_params.npz')['theta']
        if io.digest(u)!=report['final_parameter_sha256'] or report['steps_completed']!=steps:
            raise ValueError(f'Invalid completed stage {folder}')
        if chart is not None:
            reduced=np.load(folder/'reduced_params.npz')['theta']
            if io.digest(chart.lift(reduced))!=io.digest(u):raise ValueError('Reduced/full checkpoint mismatch')
            u=reduced
        return u,report
    seed=stable(a.rng_seed,cfg['seed'],cfg['V'],level,str(folder.relative_to(Path(a.output).resolve())))
    c=chain(t,sec,a,seed,0 if level=='raw' else None);h=[]
    if (folder/'checkpoint.npz').exists():theta,h=io.restore(folder,theta,c,key)
    else:io.save(folder,theta,c,h,key)
    for i in range(len(h),steps):
        phase=raw_schedule.phase(schedule,i) if schedule is not None else dict(samples=a.samples,learning_rate=a.lr,sr_shift=a.shift,stage=level)
        use=SimpleNamespace(**dict(vars(a),control='overlap')) if i<overlap_steps else a
        theta,row=step(t,theta,c,cfg['V'],use,phase.get('train_samples',phase.get('samples')),phase['learning_rate'],phase['sr_shift'],
                       a.eval_burn if i==0 else a.burn,chart)
        h.append(dict(step=i+1,stage=phase['stage'],control=use.control,**row))
        io.save(folder,theta,c,h,key)
        print(f'[slater] {cfg["seed"]} V={cfg["V"]} {level} {i+1}/{steps} E/N={row["E_per_site"]:.9f} dt={row["total_seconds"]:.3f}s',flush=True)
    full=lift(theta)
    report=sampled_energy(t,full,sec,cfg['V'],a,seed+1)
    if 'tr_phase_screen' in report:report['tr_phase_code_sha256']=hashlib.sha256((Path(__file__).parent/'fullpf_tr_phase.py').read_bytes()).hexdigest()
    order=chain(t,sec,a,seed+2)
    x,logs,_=order.draw(full,order_budget,a.eval_burn,a.eval_thin)
    obs=measure(t,full,x,logs,sec,folder,a.chains,a.correlation_engine,
                subgroup=chart.maps if chart is not None and physical.q is None else None,
                competition_only=getattr(a,'competition_only',False))
    report.update(cfg,**obs,steps_completed=steps,final_parameter_sha256=io.digest(full),
                  initial_parameter_sha256=parent,projection=None if level=='raw' else physical.description(),
                  restricted_chart=chart is not None,reduced_nparam=t.nparam if chart is None else chart.nparam,computed_images=len(sec.coeff),
                  order_stage_samples=order_budget,level=level,sampling_micro=a.micro,sampling_thin=a.thin,
                  sampling_sr_mixed_iterations=getattr(a,'sr_mixed_iterations',0),
                  sampling_sr_parameter_row_rank=getattr(a,'sr_parameter_row_rank',0))
    io.save_npz(folder/'final_params.npz',theta=full)
    if chart is not None:io.save_npz(folder/'reduced_params.npz',theta=theta)
    runner.write_json(folder/'observables.json',obs);runner.write_json(summary,report)
    return theta,report

def final_order(a,t,cfg,selected):
    """Only the best observed checkpoint of a completed candidate receives
    the larger final order budget. Preserve original stage measurements."""
    state=Path(selected['state']);conf=read(state/'config.json');report=read(state/'summary.json')
    order_micro=getattr(a,'order_micro',None) or a.micro
    order_thin=getattr(a,'order_thin',None) or a.eval_thin
    override=order_micro!=a.micro or order_thin!=a.eval_thin
    if not override and report.get('observable_samples',0)>=a.order_samples:return state,read(state/'observables.json')
    theta=np.load(state/'final_params.npz')['theta'];sha=io.digest(theta)
    if sha!=report['final_parameter_sha256']:raise ValueError('Final order source hash changed')
    p=conf['projection']
    from fullpf_sector_search import momentum_label
    sec=projectors(t.g,momentum_label(t.g,p['q']) if p['q'] is not None else 'off',p['point'],p['time_reversal'],p['phase'])
    if conf.get('restricted_chart'):
        from slater_periodic_chart import Chart
        chart=Chart(t,cfg['L1'],cfg['L2'],conf['bloch_counts']);chart.restrict(theta);sec=chart.quotient(sec)
    dest=state/(f'final_order_m{order_micro}_t{order_thin}' if override else 'final_order');dest.mkdir(exist_ok=True)
    ident=dict(source_theta_sha256=sha,physical_projection=p,samples=a.order_samples,
        chains=a.chains,micro=order_micro,eval_burn=a.eval_burn,eval_thin=order_thin,
        raw_burn=a.raw_burn,correction_span=a.correction_span,balanced_probability=a.balanced_probability,
        global_probability=a.global_probability,local_filter=a.local_filter,global_filter=a.global_filter,
        correlation_engine=a.correlation_engine,rng_seed=a.rng_seed)
    if getattr(a,'competition_only',False):ident['competition_only']=True
    meta=dest/'config.json'
    if meta.exists() and read(meta)!=ident:raise ValueError('Final order measurement settings changed; use a new output')
    runner.write_json(meta,ident)
    if (dest/'observables.json').exists():return dest,read(dest/'observables.json')
    order_args=SimpleNamespace(**dict(vars(a),micro=order_micro,eval_thin=order_thin))
    sampler=chain(t,sec,order_args,stable(a.rng_seed,cfg['seed'],cfg['V'],str(state),'final_order'))
    x,logs,_=sampler.draw(theta,a.order_samples,a.eval_burn,order_thin)
    obs=measure(t,theta,x,logs,sec,dest,a.chains,a.correlation_engine,competition_only=getattr(a,'competition_only',False))
    runner.write_json(dest/'observables.json',obs)
    runner.write_json(dest/'summary.json',dict(ident,**obs,E_per_site=report['E_per_site'],ansatz='slater'))
    return dest,obs


def final_quantum(a,t,cfg,selected):
    """Independent symmetry overlaps of the actual selected Slater checkpoint.

    Labels are imposed by the physical projector; numerical overlap checks
    are not used to rank candidates or to invent unitary TR eigenvalues.
    A small independent pool is sufficient for exact projector residuals.
    """
    budget=getattr(a,'quantum_samples',0)
    if not budget:return None
    state=Path(selected['state']);dest=Path(selected.get('measurement') or state)
    report=read(state/'summary.json');conf=read(state/'config.json')
    theta=np.load(state/'final_params.npz',allow_pickle=False)['theta'];sha=io.digest(theta)
    if sha!=report['final_parameter_sha256']:raise ValueError('Quantum-number source hash changed')
    p=conf['projection']
    from fullpf_sector_search import momentum_label
    sec=projectors(t.g,momentum_label(t.g,p['q']) if p['q'] is not None else 'off',p['point'],p['time_reversal'],p['phase'])
    if conf.get('restricted_chart'):
        from slater_periodic_chart import Chart
        chart=Chart(t,cfg['L1'],cfg['L2'],conf['bloch_counts']);chart.restrict(theta);sec=chart.quotient(sec)
    samples=max(4*a.chains,((budget+a.chains-1)//a.chains)*a.chains)
    micro=getattr(a,'order_micro',None) or a.micro
    thin=getattr(a,'order_thin',None) or a.eval_thin
    ident=dict(source_parameter_sha256=sha,physical_projection=p,samples=samples,
               requested_samples=budget,chains=a.chains,micro=micro,thin=thin,
               eval_burn=a.eval_burn,raw_burn=a.raw_burn,correction_span=a.correction_span,
               balanced_probability=a.balanced_probability,global_probability=a.global_probability,
               local_filter=a.local_filter,global_filter=a.global_filter,rng_seed=a.rng_seed)
    dest.mkdir(parents=True,exist_ok=True);out=dest/'quantum_numbers.json'
    if out.exists() and read(out).get('measurement_config')!=ident:
        suffix=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()[:12]
        out=dest/f'quantum_numbers_{suffix}.json'
    if out.exists():
        if read(out).get('measurement_config')!=ident:raise ValueError('Quantum-number output configuration collision')
        return str(out)
    qargs=SimpleNamespace(**dict(vars(a),micro=micro,eval_thin=thin))
    sampler=chain(t,sec,qargs,stable(a.rng_seed,cfg['seed'],cfg['V'],str(state),'final_quantum'))
    x,logs,stats=sampler.draw(theta,samples,a.eval_burn,thin)
    from fullpf_quantum_numbers import diagnose
    result=diagnose(t,theta,sec,x,logs,a.chains)
    result.update(sector=p,computed_images=len(sec.coeff),measurement_config=ident,
                  sampler=stats,independent_mc=True,source_state=str(state))
    runner.write_json(out,result)
    return str(out)

def row(report,folder,stageid,rank=None):
    p=report.get('projection') or {};q=p.get('q') or [None,None]
    target=report.get('momentum_seed') or {}
    return {**report,'run_dir':str(folder),'sector_id':stageid,'sector_rank':rank,
            'Q1':q[0],'Q2':q[1],'little_group_irrep':p.get('point'),'TR_real_component':p.get('time_reversal'),
            'TR_phase':p.get('phase'),'target_Q':target.get('target_momentum'),'target_irrep':target.get('target_point')}

def scan(a,seed):
    rows=[];prev=None;prev_dir=None;diag=None;counts=None
    from slater_periodic_chart import Chart,fold_seed,preset_seed,release
    for ind,V in enumerate(a.V_values):
        t,cfg=make(a,seed,V)
        target=seed_plan(t.g,seed,getattr(a,'gauge_sectors',False),t.nf)
        chart=None
        folder=Path(a.output).resolve()/f'V_{V:g}'.replace('.','p')/seed
        folder.mkdir(parents=True,exist_ok=True)
        raw=folder/'raw'
        if a.start_raw_root:
            # Import the actual trained raw chart and initialization metadata,
            # not a new determinant that happens to carry the same seed label.
            source=Path(a.start_raw_root).resolve()/f'V_{V:g}'.replace('.','p')/seed/'raw'
            src=read(source/'config.json');old=read(source/'summary.json')
            diag=src.get('momentum_seed')
            # An ordinary raw roster has different random-index meanings.
            # Do not pretend its saved state was the new gauge-targeted seed.
            if bool(src.get('gauge_sectors'))!=bool(getattr(a,'gauge_sectors',False)):target=None
            if src.get('restricted_chart'):
                chart=Chart(t,a.L1,a.L2,src['bloch_counts'])
            counts=chart.counts if chart is not None else None
            prev_dir=None
        elif a.start_legacy_root:
            from slater_legacy_import import load_legacy
            chart,prev,legacy_source,diag=load_legacy(t,cfg,a.start_legacy_root,a.raw_chart)
            counts=chart.counts if chart is not None else None
            target=None;prev_dir=None
        elif prev is None or a.scan_mode=='independent':
            if target is not None:
                prev,diag=initialize(t,target,a.seed_amplitude,a.random_amplitude,branch_rng_seed(a.rng_seed,seed),irrep_trials=getattr(a,"irrep_start_trials",0))
                if a.raw_chart=='bloch72':chart,prev=fold_seed(t,a.L1,a.L2,prev)
            elif a.raw_chart=='bloch72':
                chart,prev,diag=preset_seed(t,a.L1,a.L2,seed,a.seed_amplitude,a.jitter,a.random_amplitude,
                                           branch_rng_seed(a.rng_seed,seed))
            else:prev=t.initialize(seed,a.seed_amplitude,a.jitter,branch_rng_seed(a.rng_seed,seed));diag=None
            counts=chart.counts if chart is not None else None
            prev_dir=None
        elif counts is not None:chart=Chart(t,a.L1,a.L2,counts)
        if not a.start_raw_root and not a.start_legacy_root and (raw/'config.json').exists():
            from slater_sector_seeds import preserve_legacy_chart_diagnostic
            diag=preserve_legacy_chart_diagnostic(read(raw/'config.json').get('momentum_seed'),diag)
        cfg['momentum_seed']=diag
        if chart is not None:cfg.update(bloch_counts=chart.counts,bloch_supercell_q=chart.total_q.tolist())
        raw_plan=raw_schedule.plan(a,prev_dir is None,a.chains)
        # Optional external raw-only run is copied through explicit input
        # verification, never inferred from an incompatible PF checkpoint.
        if a.start_legacy_root:
            theta,report=stage(a,t,cfg,prev,projectors(t.g,'off','none'),raw,0,'raw',legacy_source,None,chart)
        elif a.start_raw_root:
            if any(src.get(k)!=cfg.get(k) for k in ('geometry','L1','L2','Ns','Nf','t','t1','t2','V','seed','ansatz','backflow','jastrow_shells','rng_seed')):
                raise ValueError('Imported raw model mismatch')
            if old.get('steps_completed')!=src.get('steps'):
                raise ValueError('Imported raw summary is incomplete or stale')
            if (src.get('projection') or {}).get('q') is not None:
                raise ValueError('Imported raw source is a projected state')
            if (source/'checkpoint.npz').exists():
                with np.load(source/'checkpoint.npz',allow_pickle=False) as cp:
                    if 'step' in cp and int(cp['step'])!=old['steps_completed']:
                        raise ValueError('Imported raw checkpoint is ahead of summary')
            theta=np.load(source/'final_params.npz',allow_pickle=False)['theta']
            if io.digest(theta)!=old['final_parameter_sha256']:raise ValueError('Imported raw hash mismatch')
            if chart is not None:
                if src.get('bloch_counts')!=chart.counts:raise ValueError('Imported Bloch counts mismatch')
                theta=np.load(source/'reduced_params.npz')['theta']
                if io.digest(chart.lift(theta))!=old['final_parameter_sha256']:raise ValueError('Imported Bloch checkpoint mismatch')
            elif src.get('restricted_chart'):raise ValueError('Imported raw chart mismatch')
            raw=source;report=old
        else:theta,report=stage(a,t,cfg,prev,projectors(t.g,'off','none'),raw,raw_plan['steps'],'raw',prev_dir,raw_plan,chart)
        prev,prev_dir=theta.copy(),raw
        theta_full=theta if chart is None else chart.lift(theta)
        rows.append(row(report,raw,None));write_scan(a,seed,rows)
        if a.sector_mode=='raw-only':continue
        dest=folder/'sector_search';dest.mkdir(exist_ok=True)
        screenfile=dest/'raw_sector_screen.json'
        ident=dict(raw_sha=io.digest(theta_full),samples=a.sector_screen_samples,chains=a.chains,
                   sweep=a.micro,burn=a.eval_burn,thin=a.eval_thin,global_probability=a.global_probability,
                   correction_span=a.correction_span,raw_burn=a.raw_burn,rng_seed=a.rng_seed)
        for key in ('balanced_probability','local_filter','global_filter'):
            if getattr(a,key):ident[key]=getattr(a,key)
        if getattr(a,'gauge_sectors',False):ident['gauge_sectors']=True
        method=getattr(a,'sector_screen_method','direct')
        if method!='direct':ident['screen_method']=method
        allrows=enumerate_sectors(t.g,getattr(a,'gauge_sectors',False),t.nf)
        def same_roster(saved):
            actual=saved.get('sectors',[])
            if len(actual)!=len(allrows):return False
            return all(all(z.get(k)==r.get(k) for k in ('id','momentum','q','point','real_sector','projection'))
                       for z,r in zip(actual,allrows))
        prior=raw.parent/'sector_search'/'raw_sector_screen.json'
        if (not screenfile.exists() and prior.resolve()!=screenfile.resolve() and prior.is_file()):
            cached=read(prior)
            if cached.get('identity')==ident and cached.get('seed')==seed and cached.get('V')==V and same_roster(cached):
                runner.write_json(screenfile,cached)
                print('[reused exact sector screen]',prior,flush=True)
        if screenfile.exists():
            data=read(screenfile)
            if data.get('identity')!=ident or not same_roster(data):raise ValueError(f'Incompatible sector screen/roster {screenfile}')
        else:
            def screen_chain():return chain(t,projectors(t.g,'off','none'),a,stable(a.rng_seed,seed,V,'screen'))
            reason=None
            if method!='direct':
                from vmc_screen_commuted import screen_commuted,guard_reason
                try:
                    data=screen_commuted(t,theta_full,allrows,V,a.sector_screen_samples,screen_chain(),a.eval_burn,a.eval_thin,chart)
                    if method=='commuted-guarded':reason=guard_reason(data,t)
                except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
                    reason='commuted screen numerical guard: '+str(exc)
            if method=='direct' or reason is not None:
                data=screen(t,theta_full,allrows,V,a.sector_screen_samples,screen_chain(),a.eval_burn,a.eval_thin,chart)
            if method!='direct':data.update(requested_screen_method=method,screen_fallback_reason=reason)
            data.update(identity=ident,seed=seed,V=V,raw=str(raw))
            runner.write_json(screenfile,data)
        runner.write_csv(dest/'raw_sector_screen.csv',data['sectors'])
        if getattr(a,'sector_labels',None):
            from fullpf_sector_search import select_explicit_sectors
            candidates=select_explicit_sectors(data['sectors'],a.sector_labels)
        else:candidates=shortlist(data['sectors'],a.sector_budget,target)
        runner.write_json(dest/'sector_coverage.json',dict(scheduled=[r['id'] for r in candidates],
                        enumerated=len(data['sectors']),budget=a.sector_budget,explicit_sectors=getattr(a,'sector_labels',None),shortlist=candidates))
        for rank,r in enumerate(candidates):
            candidate=dest/r['id'];candidate.mkdir(exist_ok=True)
            sec=projectors(t.g,r['momentum'],r['point'])
            paths=[];failed=[];complex_state=None
            active=chart
            if active is not None:
                try:active.quotient(sec)
                except ValueError as e:
                    if 'zero by Bloch' not in str(e):raise
                    active=None
            initial=theta if active is not None else theta_full
            if chart is not None and active is None:
                initial=release(chart,theta,a.release_jitter,stable(a.rng_seed,seed,V,r['id'],'early_release'))
            for i,jitter in enumerate((0.,.02,.08)):
                if i==0 and active is None and chart is None and r.get('weight')==0 and r.get('weight_error')==0:
                    failed.append('exact-zero estimated raw support; begin jittered determinant');continue
                state=candidate/f'complex_{i}'
                u=initial.copy()
                if jitter:
                    rng=np.random.default_rng(stable(a.rng_seed,seed,V,r['id'],i))
                    if active is not None:
                        n=active.norb;u[:2*n]+=jitter*rng.normal(size=2*n)/np.sqrt(2*72)
                    else:
                        q,j,eta=t.unpack(u);q=q+jitter*(rng.normal(size=q.shape)+1j*rng.normal(size=q.shape))/np.sqrt(2*t.g.Ns)
                        u=t.pack(q,j,eta)
                try:
                    best,rep=stage(a,t,cfg,u,sec,state,a.sector_steps,'sector_vap',raw,chart=active)
                    complex_state=state
                    paths.append(dict(kind='complex',state=str(state),measurement=str(state),E_per_site=rep['E_per_site'],E_per_site_error=rep['chain_error_per_site']))
                    rows.append(row(rep,state,r['id'],rank));write_scan(a,seed,rows)
                    break
                except ValueError as e:
                    if 'No nonzero projected starts' not in str(e):raise
                    failed.append(str(e))
            if complex_state is None:
                runner.write_json(candidate/'sector_result.json',dict(complete=False,failed_starts=failed,sector=r))
                continue
            if a.tr and r['real_sector']:
                phase_screen=rep.get('tr_phase_screen') if getattr(a,'optimal_tr_phase',False) else None
                chosen_phase=phase_screen['phase'] if phase_screen and phase_screen['resolved'] else None
                both=getattr(a,'tr_phase_budget',1)==2
                phases=[0.,np.pi/2] if chosen_phase is None else ([chosen_phase,float((chosen_phase+np.pi/2)%np.pi)] if both else [chosen_phase,0.,np.pi/2])
                for i,phase in enumerate(phases):
                    trsec=projectors(t.g,r['momentum'],r['point'],True,float(phase));state=candidate/f'real_{i}'
                    try:
                        _,rep=stage(a,t,cfg,best,trsec,state,a.tr_steps,'time_reversal',complex_state,chart=active)
                        paths.append(dict(kind=f'real_phase_{i}',state=str(state),measurement=str(state),E_per_site=rep['E_per_site'],E_per_site_error=rep['chain_error_per_site']))
                        rows.append(row(rep,state,r['id'],rank));write_scan(a,seed,rows)
                        if chosen_phase is not None and not both:break
                    except ValueError as e:
                        if 'No nonzero projected starts' not in str(e):raise
                        failed.append(str(e))
            if active is not None and active.norb<t.norb:
                # Lift the actual best observed restricted checkpoint; the
                # small orthogonal orbital kick permits symmetry-broken intrinsic
                # coordinates while the exact physical projector is unchanged.
                selected=min(paths,key=lambda x:x['E_per_site'])
                from vmc_symmetry_selection import full_symmetry_selection
                strict_before_release,_=full_symmetry_selection(r,paths)
                if a.tr and strict_before_release is not None:selected=strict_before_release
                state=candidate/'release'
                # Resume the actual saved parent of a legacy completed or
                # partial release; never rewrite its physical identity.
                if (state/'config.json').exists():
                    prior=read(state/'config.json').get('source_run')
                    matches=[x for x in paths if prior and Path(x['state']).resolve()==Path(prior).resolve()]
                    if matches:selected=matches[0]
                parent=Path(selected['state']);old=read(parent/'config.json')['projection']
                chosen=projectors(t.g,r['momentum'],r['point'],old['time_reversal'],old['phase'])
                reduced=np.load(parent/'reduced_params.npz')['theta']
                lifted=release(active,reduced,a.release_jitter,stable(a.rng_seed,seed,V,r['id'],'release'))
                try:
                    _,rep=stage(a,t,cfg,lifted,chosen,state,a.release_steps,'release',parent)
                    paths.append(dict(kind='release',state=str(state),measurement=str(state),E_per_site=rep['E_per_site'],E_per_site_error=rep['chain_error_per_site']))
                    rows.append(row(rep,state,r['id'],rank));write_scan(a,seed,rows)
                except ValueError as e:
                    if 'No nonzero projected starts' not in str(e):raise
                    failed.append('release: '+str(e))
            selected=min(paths,key=lambda x:x['E_per_site'])
            measurement,obs=final_order(a,t,cfg,selected)
            selected['measurement']=str(measurement)
            selected['quantum_numbers_file']=final_quantum(a,t,cfg,selected)
            for rr in rows:
                if rr['run_dir']==selected['state']:
                    rr.update(obs,measurement_dir=str(measurement),order_is_final=True,quantum_numbers_file=selected['quantum_numbers_file'])
            from vmc_symmetry_selection import full_symmetry_selection
            strict,strict_status=full_symmetry_selection(r,paths)
            if strict is not None and strict['state']!=selected['state']:
                strict_measurement,strict_obs=final_order(a,t,cfg,strict)
                strict['measurement']=str(strict_measurement)
                strict['quantum_numbers_file']=final_quantum(a,t,cfg,strict)
                for rr in rows:
                    if rr['run_dir']==strict['state']:
                        rr.update(strict_obs,measurement_dir=str(strict_measurement),order_is_final=True,quantum_numbers_file=strict['quantum_numbers_file'])
            partner_path=None
            partner_id=r.get('tr_partner')
            if partner_id and partner_id!=r['id'] and not any(z['id']==partner_id for z in candidates):
                from slater_tr_partner import save_partner
                partner_row=next(z for z in data['sectors'] if z['id']==partner_id)
                partner_path=save_partner(t,selected,r,partner_row,candidate/'TR_partner')
            runner.write_json(candidate/'sector_result.json',dict(complete=True,sector=r,results=paths,TR_partner=partner_path,
                              best=selected,best_full_symmetry=strict,full_symmetry_status=strict_status,
                              failed_starts=failed,raw=str(raw),
                              chart_path='full' if chart is None else ('early_release' if active is None else 'bloch_then_release')))
        write_scan(a,seed,rows)
    if a.auto_scan:
        from analyze_slater_symmetry_scan import collect
        collect(Path(a.scan_root or a.output))

def write_scan(a,seed,rows):
    # Atomic CSV for analysis during active Slurm jobs.
    root=Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    tmp=root/f'slater_scan_{seed}.tmp';runner.write_csv(tmp,rows);tmp.replace(root/f'slater_scan_{seed}.csv')

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--L1',type=int,default=2);p.add_argument('--L2',type=int,default=1)
    p.add_argument('--t',type=float,default=1.);p.add_argument('--t1',type=float,default=-.5);p.add_argument('--t2',type=float,default=.5)
    p.add_argument('--nf',type=int);p.add_argument('--filling',default='11/36')
    p.add_argument('--V-values',nargs='+',type=float);p.add_argument('--V-min',type=float);p.add_argument('--V-max',type=float);p.add_argument('--V-step',type=float)
    p.add_argument('--direction',choices=('up','down'),default='down');p.add_argument('--scan-mode',choices=('continuation','independent'),default='continuation')
    p.add_argument('--seeds',nargs='+',default=PRESETS);p.add_argument('--random-seeds',type=int,default=-1,help='-1: one seed per TR-distinct physical q/irrep')
    p.add_argument('--seed-index',type=int);p.add_argument('--list-seeds',action='store_true')
    p.add_argument('--rng-seed',type=int,default=2026);p.add_argument('--seed-amplitude',type=float,default=.09)
    p.add_argument('--irrep-start-trials',type=int,default=0,help='Try exact point-irrep-weighted determinant shells per targeted random seed (0 retains old starts)')
    p.add_argument('--random-amplitude',type=float,default=.5);p.add_argument('--jitter',type=float,default=.01)
    p.add_argument('--backflow',choices=('none','bond'),default='bond');p.add_argument('--jastrow-shells',type=int,default=4)
    p.add_argument('--raw-chart',choices=('full','bloch72'),default='full')
    p.add_argument('--release-steps',type=int,default=24);p.add_argument('--release-jitter',type=float,default=.005)
    p.add_argument('--raw-steps',type=int,default=200);p.add_argument('--continuation-steps',type=int,default=100)
    p.add_argument('--raw-samples',type=int,default=8192);p.add_argument('--raw-lr',type=float);p.add_argument('--raw-shift',type=float)
    raw_schedule.add_arguments(p)
    p.add_argument('--sector-mode',choices=('all','raw-only'),default='all')
    p.add_argument('--sector-steps',type=int,default=90);p.add_argument('--sector-screen-samples',type=int,default=4096)
    p.add_argument('--sector-screen-method',choices=('direct','commuted','commuted-guarded'),default='direct')
    p.add_argument('--sector-labels',nargs='+',help='Explicit sector ids or momentum:point from coverage CSV');p.add_argument('--sector-budget',type=int,default=2);p.add_argument('--tr-steps',type=int,default=40)
    p.add_argument('--tr',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--samples',type=int,default=8192);p.add_argument('--eval-samples',type=int,default=16384)
    p.add_argument('--order-samples',type=int,default=16384);p.add_argument('--intermediate-order-samples',type=int,default=2048)
    p.add_argument('--raw-order-samples',type=int);p.add_argument('--chains',type=int,default=32)
    p.add_argument('--quantum-samples',type=int,default=128,help='Independent final-state symmetry overlap checks; 0 skips, otherwise rounded to >=4 chain frames')
    p.add_argument('--threads',type=int,default=3);p.add_argument('--micro',type=int,default=55)
    p.add_argument('--raw-micro',type=int,help='Raw-only sweep size; otherwise inherit --micro')
    p.add_argument('--raw-thin',type=int,help='Raw-only training thinning; otherwise inherit --thin')
    p.add_argument('--thin',type=int,default=1);p.add_argument('--eval-thin',type=int,default=2)
    p.add_argument('--burn',type=int,default=6);p.add_argument('--eval-burn',type=int,default=96)
    p.add_argument('--raw-burn',type=int,default=64);p.add_argument('--global-probability',type=float,default=.01)
    p.add_argument('--balanced-probability',type=float,default=0.)
    p.add_argument('--local-filter',action=argparse.BooleanOptionalAction,default=False)
    p.add_argument('--global-filter',action=argparse.BooleanOptionalAction,default=False)
    p.add_argument('--correction-span',type=int,default=1);p.add_argument('--lr',type=float,default=.01);p.add_argument('--shift',type=float,default=.05)
    p.add_argument('--max-mib',type=int,default=8192);p.add_argument('--sr-blas-threads',type=int,default=3);p.add_argument('--sr-precondition-rank',type=int,default=64)
    p.add_argument('--sr-parameter-row-rank',type=int,default=0,help='Optional exact fixed-shift parameter CG row preconditioner; 0 unchanged')
    p.add_argument('--sr-mixed-iterations',type=int,default=0,help='Optional early single-precision sample CG, final exact residual')
    p.add_argument('--raw-sr-parameter-row-rank',type=int,help='Raw-only parameter row CG preconditioner rank override')
    p.add_argument('--raw-sr-mixed-iterations',type=int,help='Override mixed SR only during raw training')
    p.add_argument('--gauge-sectors',action='store_true',help='Include verified gauge-compensated point irreps for fixed even Nf')
    p.add_argument('--optimal-tr-phase',action='store_true',help='Optional one real-component VAP after optimizing its phase on the complex-state energy pool')
    p.add_argument('--projected-overlap-fraction',type=float,default=0.,help='Optional fraction of each projected VAP stage using overlap-only trust region before energy control')
    p.add_argument('--raw-overlap-fraction',type=float,default=0.,help='Optional fraction of each V raw stage using overlap-only trust region before energy control (experimental)')
    p.add_argument('--cg-tol',type=float,default=1e-5);p.add_argument('--cg-maxiter',type=int,default=100);p.add_argument('--dual-rows',type=int,default=1024)
    p.add_argument('--max-norm',type=float,default=1.);p.add_argument('--radius',type=float,default=.1);p.add_argument('--min-ess',type=float,default=.5)
    p.add_argument('--max-backtracks',type=int,default=5);p.add_argument('--control',choices=('energy','overlap'),default='energy')
    p.add_argument('--tr-phase-budget',choices=(1,2),type=int,default=1,help='With optimal TR phase screen, budget 2 optimizes it and orthogonal real phase; otherwise both default')
    p.add_argument('--control-subset-samples',type=int,default=0,help='Optional paired candidate-energy gate; 0 uses full exact control')
    p.add_argument('--control-subset-sigma',type=float,default=4.)
    p.add_argument('--control-subset-progressive',action='store_true',help='Optional nested two-look candidate gate with full-pool old energies')
    p.add_argument('--correlation-engine',choices=('auto','direct','native','embedding'),default='auto')
    p.add_argument('--competition-only',action='store_true',help='Measure exact LC/CO/CDW only; omit other orbital/bond maps')
    p.add_argument('--order-micro',type=int,help='Independent final-order sweep size')
    p.add_argument('--order-thin',type=int,help='Independent final-order thinning')
    p.add_argument('--output',type=Path);p.add_argument('--scan-root',type=Path);p.add_argument('--start-raw-root',type=Path)
    p.add_argument('--start-legacy-root',type=Path,help='Import completed run_slater72_vscan.py raw points and remeasure in common normalization')
    p.add_argument('--auto-scan',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--resume',action='store_true',help='Compatible stages are resumed automatically')
    return p

def main(argv=None):
    p=parser();a=p.parse_args(argv)
    if any(s.startswith('pf_') or s=='random_pair' for s in a.seeds):p.error('Slater-only: no pairing seeds')
    t,cfg=make(a,'normal',0.)
    if a.gauge_sectors and t.nf%2:p.error('Gauge sectors need even Nf')
    count=len(roster(t.g,a.gauge_sectors,t.nf)) if a.random_seeds==-1 else a.random_seeds
    names=seed_candidates(a.seeds,count)
    if a.list_seeds:
        for i,name in enumerate(names):
            r=seed_plan(t.g,name,a.gauge_sectors,t.nf)
            print(f'{i}\t{name}'+('' if r is None else f'\t{r["target_momentum"]}\t{r["target_point"]}\t{r["background"]}'))
        return
    if a.output is None:p.error('Supply --output')
    if any(v is not None and v<1 for v in (a.order_micro,a.order_thin)):p.error('Invalid order sampling override')
    if a.competition_only and a.correlation_engine=='direct':p.error('Competition-only needs native or embedding engine')
    if a.start_legacy_root and a.start_raw_root:p.error('Choose only one raw source')
    if a.sector_labels:
        if a.sector_mode=='raw-only' or not a.start_raw_root:p.error('Explicit coverage fill requires --start-raw-root and projected VAP')
        if Path(a.start_raw_root).resolve()==Path(a.output).resolve():p.error('Use a separate output root for explicit coverage fill')
    if a.seed_index is not None:
        if not 0<=a.seed_index<len(names):p.error('Invalid seed index')
        names=[names[a.seed_index]]
    if not 0<=a.irrep_start_trials<=128:p.error('Invalid irrep start trials (0..128)')
    if a.control_subset_progressive and not a.control_subset_samples:p.error('Progressive subset requires --control-subset-samples')
    if a.control_subset_samples<0 or (a.control_subset_samples and (a.chains<4 or a.control_subset_samples<4*a.chains or a.control_subset_samples%a.chains or a.control_subset_samples>=max(a.samples,a.raw_samples) or a.control!='energy' or not np.isfinite(a.control_subset_sigma) or a.control_subset_sigma<3)):p.error('Subset control needs energy control, >=4 complete chain frames, sigma >=3')
    if not 0<=a.projected_overlap_fraction<1 or (a.projected_overlap_fraction and a.control!='energy'):p.error('VAP_OVERLAP_FRACTION needs 0<=fraction<1 and energy control')
    if not 0<=a.raw_overlap_fraction<1 or (a.raw_overlap_fraction and a.control!='energy'):p.error('RAW_OVERLAP_FRACTION needs 0<=fraction<1 and energy control')
    if any(v is not None and not 0<=v<=512 for v in (a.sr_parameter_row_rank,a.raw_sr_parameter_row_rank)):p.error('Parameter row preconditioner rank must be in 0..512')
    if any(v is not None and not 0<=v<=3*a.cg_maxiter for v in (a.sr_mixed_iterations,a.raw_sr_mixed_iterations)):p.error('Invalid mixed SR iterations (0..3*CG_MAXITER)')
    if any(v is not None and v<1 for v in (a.raw_micro,a.raw_thin)):p.error('Invalid raw sampling override')
    if min(a.chains,a.threads,a.micro,a.thin,a.eval_thin,a.correction_span,a.max_mib)<1 or a.chains<4:p.error('Invalid sampling settings')
    if any(n%a.chains or n<a.chains for n in (a.samples,a.eval_samples,a.order_samples,a.raw_samples,a.sector_screen_samples)) or min(a.eval_samples,a.sector_screen_samples)<4*a.chains:p.error('Sample counts must be divisible by chains; eval/screen need >=4 frames')
    if a.intermediate_order_samples<0 or (a.intermediate_order_samples and min(a.intermediate_order_samples,a.order_samples)%a.chains) or (a.raw_order_samples is not None and (a.raw_order_samples<a.chains or a.raw_order_samples%a.chains)):
        p.error('Intermediate/raw order samples must contain complete chain frames')
    if min(a.raw_steps,a.continuation_steps,a.sector_steps,a.release_steps,a.tr_steps,a.sector_budget,a.burn,a.eval_burn,a.raw_burn)<0:p.error('Negative budget')
    if a.release_jitter<0:p.error('Negative release jitter')
    if a.quantum_samples<0:p.error('Negative quantum-number sample budget')
    if not 0<=a.balanced_probability<1-a.global_probability:p.error('Invalid balanced proposal fraction')
    if not 0<=a.global_probability<1 or not 0<a.min_ess<=1 or min(a.lr,a.shift,a.radius,a.max_norm)<=0:p.error('Invalid optimization parameter')
    for b in (True,False):raw_schedule.plan(a,b,a.chains)
    opts=vars(a).copy();opts['default_v_range']=[1.5,4.,.2];a.V_values=runner.build_v_values(opts)
    from vmc_run_lock import writer_lock
    for seed in names:
        with writer_lock(a.output,seed):scan(a,seed)

if __name__=='__main__':main()
