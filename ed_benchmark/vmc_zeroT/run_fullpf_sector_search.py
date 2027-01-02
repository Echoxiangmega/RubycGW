#!/usr/bin/env python3
"""All-ordinary-symmetry-sector VAP from completed raw full-Pfaffian states.

Screen ALL permitted q and little-group irreps, not a fixed Gamma sector.
By default optimize two TR-distinct exploratory candidates; budget=0 keeps
the exhaustive mode. A raw PAV energy is NOT a bound on an unoptimized sector.
For compatible periodic72 raw states, exact quotient VAP is followed by release.
"""
import argparse,hashlib,json,fcntl
from pathlib import Path
import numpy as np
import run_fullpf_symmetry_stages as staged
import run_fullpf_vap as vap
from run_unrestricted_vmc import geometry,write_json
from fullpf_sector_search import enumerate_sectors,overlap_screen,ESTIMATOR_VERSION,select_shortlist,select_explicit_sectors
from fullpf_symmetry import projectors

def seed_for(*values):
    return int.from_bytes(hashlib.sha256(repr(values).encode()).digest()[:4],'little')%(2**31-128)

def screen_model(cfg):
    """Quantities that affect the intrinsic state, the torus or H."""
    fields = ('geometry','L1','L2','Ns','Nf','nf','filling','t','t1','t2','V',
              'ansatz','backflow','jastrow_shells','restricted_periodic72')
    model = {k:cfg.get(k) for k in fields}
    # Fresh walkers first run the raw trial's own proposal kernel. Its
    # settings can differ from those used by the subsequent projected walk.
    for key in ('global_probability','balanced_probability','global_filter','local_filter'):
        if key in cfg:
            model[key] = cfg[key]
    return model


def checked_raw(entry):
    """Read parameters once before running a frozen array assignment."""
    raw = Path(entry['raw'])
    cfg,summary,sha = staged.complete_raw(raw)
    if (sha!=entry['raw_sha'] or cfg['V']!=entry['V'] or cfg['seed']!=entry['seed']
            or ('model' in entry and entry['model']!=screen_model(cfg))):
        raise ValueError(f'Raw checkpoint or model changed after plan creation: {raw}')
    return cfg,summary,sha


def check_screen(entry,screen):
    identity = screen.get('identity',{})
    valid_estimator=screen.get('estimator')==ESTIMATOR_VERSION or (
        identity.get('screen_method') in ('commuted','commuted-guarded')
        and screen.get('estimator')=='commuted_H_left_explicit_node_correction_v1')
    if (identity.get('raw_sha')!=entry['raw_sha'] or not valid_estimator
            or screen.get('V')!=entry['V'] or screen.get('seed')!=entry['seed']):
        raise ValueError(f"Frozen plan and raw screen disagree: {entry['raw']}")
    if identity.get('rows')!=entry.get('all_sectors',entry['sectors']):
        raise ValueError(f"Screen roster differs: {entry['raw']}")
    context = screen.get('context')
    if context is not None and 'model' in entry and context['model']!=entry['model']:
        raise ValueError(f"Screen Hamiltonian differs: {entry['raw']}")


def screen_raw(raw,root,a,rows,samples,verified=None):
    """Share a single screen across array tasks; keep the raw wavefunction intact."""
    root.mkdir(parents=True,exist_ok=True)
    path=root/'raw_sector_screen.json'
    cfg,summary,sha=staged.complete_raw(raw) if verified is None else verified
    identity=dict(estimator=ESTIMATOR_VERSION,raw_sha=sha,samples=samples,chains=a['chains'],micro=a['micro'],
                  eval_burn=a['eval_burn'],eval_thin=a['eval_thin'],rows=rows)
    method=a.get('sector_screen_method','direct')
    if method!='direct':identity['screen_method']=method
    # The theta hash alone does not identify H or the sampling kernel.
    # Retain the old identity for verified v2 checkpoints and add the fields
    # needed to detect a future change of model or Markov settings.
    sampling = ('global_probability','balanced_probability','raw_burn','correction_span')
    context = dict(model=screen_model(cfg),
                   sampling={k:a[k] for k in sampling})
    with (root/'.screen.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.is_file():
            old=staged.read(path)
            if (old.get('identity')==identity and old.get('V')==cfg['V'] and old.get('seed')==cfg['seed']
                    and old.get('context',context)==context):
                return old
            if not old.get('identity',{}).get('estimator'):
                # v1 energy may miss raw-node contributions. Preserve it
                # for provenance and recompute with the node-safe numerator.
                archived=root/'raw_sector_screen_legacy_v1.json'
                if archived.exists():raise ValueError(f'Legacy screen already archived: {archived}')
                path.replace(archived)
            else:raise ValueError(f'Screen settings changed: use a new output root ({path})')
        for name in ('sector_search','gauge_sector_search'):
            prior=raw.parent/name/'raw_sector_screen.json'
            if prior.resolve()==path.resolve() or not prior.is_file():continue
            cached=staged.read(prior)
            if (cached.get('identity')==identity and cached.get('V')==cfg['V'] and cached.get('seed')==cfg['seed']
                    and cached.get('context')==context):
                write_json(path,cached)
                print('[reused exact sector screen]',prior,flush=True)
                return cached
        t,theta,cfg,_=vap.read_start(raw,a['threads'])
        seed=seed_for(sha,'sector-screen');reason=None;drawn=None
        if method!='direct':
            from types import SimpleNamespace
            from fullpf_periodic_projection import periodic_trial,restrict
            from vmc_screen_commuted import screen_commuted,guard_reason
            v=SimpleNamespace(**dict(a,seed=seed,eval_samples=samples,eval_probes=0))
            chain=vap.sampler(t,projectors(t.g,'off','none'),v,0)
            chart=periodic_trial(t,cfg) if cfg.get('restricted_periodic72') else None
            if chart is not None:restrict(t,chart,theta)
            try:
                drawn=chain.draw(theta,samples,v.eval_burn,v.eval_thin)
                result=screen_commuted(t,theta,rows,cfg['V'],samples,chain,v.eval_burn,v.eval_thin,chart,drawn=drawn)
                if method=='commuted-guarded':reason=guard_reason(result,t)
            except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
                reason='commuted screen numerical guard: '+str(exc)
        if method=='direct' or reason is not None:
            result=overlap_screen(t,theta,cfg,rows,a,samples,seed,drawn=drawn)
        if method!='direct':result.update(requested_screen_method=method,screen_fallback_reason=reason)
        result.update(identity=identity,context=context,raw=str(raw.resolve()),V=cfg['V'],seed=cfg['seed'])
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

def run_direct_candidate(raw,root,a,row,steps):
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
            probe=report.get('tr_phase_screen') if a.get('optimal_tr_phase') else None
            best_phase=probe['phase'] if probe and probe['resolved'] else None
            both=a.get('tr_phase_budget',1)==2
            alternatives=([0.,float(np.pi/2)] if best_phase is None else
                          ([best_phase,float((best_phase+np.pi/2)%np.pi)] if both else [best_phase,0.,float(np.pi/2)]))
            for i,phase in enumerate(alternatives):
                rs=dict(s,tr=True,phase=phase,steps=a['tr_steps'],level='real_vap',
                        projection=projectors(g,row['momentum'],row['point'],True,phase).description())
                attempt=dest/f'real_{i}';attempt.mkdir(exist_ok=True)
                try:
                    state,report=train(a,complex_state,attempt/'state',rs,base_seed+200+i)
                    order=finish(a,rs,state,attempt,base_seed+300+i)
                    outcomes.append(dict(kind=f'real_phase_{i}',state=str(state),measurement=str(order),
                      E_per_site=report['E_per_site'],E_per_site_error=report.get('chain_error_per_site'),
                      initial_pav=report.get('before')))
                    if best_phase is not None and not both:break
                except staged.SectorUnavailable as e:
                    failed.append(dict(kind=f'real_phase_{i}',reason=str(e)))
        # Failed complex starts are UNRESOLVED, never evidence of higher E.
        best=min(outcomes,key=lambda x:x['E_per_site']) if outcomes else None
        from vmc_symmetry_selection import full_symmetry_selection
        strict,strict_status=full_symmetry_selection(row,outcomes)
        result=dict(spec=spec,complete=complex_state is not None,best_full_symmetry=strict,full_symmetry_status=strict_status,
                    tr_restored=bool(any(x['kind'].startswith('real_') for x in outcomes)),results=outcomes,
                    failed_starts=failed,best=best)
        write_trajectory(raw,dest,outcomes)
        write_json(result_path,result)
        print('[sector result]',row['id'],row['momentum'],row['point'],best,flush=True)
        return result

def run_compatible_candidate(raw,root,a,row,steps,full,p,tp,rawcfg,sha):
    """Restricted exact combined-sector VAP, one screened TR phase, then full release.
    All trajectory states are actual measured checkpoints; retain a restricted
    reference if the released finite-step optimization has higher energy.
    """
    from types import SimpleNamespace
    from run_periodic72_hybrid_vscan import restricted_stage
    cfg_keys=('geometry','L1','L2','filling','nf','t','t1','t2','V','ansatz','seed',
              'backflow','jastrow_shells','trial_kind','pf_engine','kernel_backend','amplitude_kernel',
              'pf_threads','random_kind','periodic_random_kind','random_amplitude','derivative_kernel',
              'optimizer','direction','scan_mode','shell_index','shell_sector')
    cfg={k:rawcfg[k] for k in cfg_keys if k in rawcfg}
    cfg['trial_kind']='fullpf_only';cfg['pf_threads']=a['threads']
    g=full.g
    dest=root/row['id'];dest.mkdir(parents=True,exist_ok=True)
    result_path=dest/'sector_result.json'
    release_steps=min(a['release_steps'],steps-1)
    restricted_steps=steps-release_steps
    spec=dict(raw=str(raw),raw_sha=sha,sector=row,steps=steps,tr_steps=a['tr_steps'],
              opts=a,execution='late_release_exact_quotient',restricted_steps=restricted_steps,release_steps=release_steps)
    seed=seed_for(sha,row['id'],a['seed'],'late-release')
    ns=SimpleNamespace(opts=a,projected_control='energy')
    with (dest/'.candidate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if result_path.exists():
            old=staged.read(result_path)
            if old.get('spec')!=spec:raise ValueError(f'Sector run settings changed: {dest}; choose a new output')
            if old.get('complete'):return old
        outcomes=[];phases=[];fail=[]
        def stage_spec(level,n,phys):
            return dict(level=level,momentum=row['momentum'],point=row['point'],steps=n,
                        tr=phys.real,phase=phys.angle,projection=phys.description())
        def restricted(source,theta,phys,level,n,idx,name):
            folder=dest/name;folder.mkdir(exist_ok=True)
            state=folder/'state'
            use=ns
            if level=='tr_phase_pav':
                cap=max(4*a['chains'],(2048//a['chains'])*a['chains'])
                use=SimpleNamespace(opts=dict(a,eval_samples=min(a['eval_samples'],cap)),projected_control='energy')
            try:
                tnew,header,report=restricted_stage(use,full,p,theta,cfg,state,source,phys,n,level,seed+idx)
            except ValueError as e:
                if 'No nonzero projected starts' in str(e):raise staged.SectorUnavailable(str(e))
                raise
            return tnew,state,report,stage_spec(level,n,phys)
        def remember(state,report,s,kind):
            outcomes.append(dict(kind=kind,state=str(state),E_per_site=report['E_per_site'],
                E_per_site_error=report.get('chain_error_per_site'),initial_pav=report.get('before'),
                spec=s,computed_projection_images=report.get('computed_projection_images')))
        phys=projectors(g,row['momentum'],row['point'])
        try:
            tp,source,report,s=restricted(raw,tp,phys,'sector_vap',restricted_steps,1,'restricted_complex')
        except staged.SectorUnavailable as e:
            # A compatible character is not a guarantee of nonzero overlap.
            # The direct route can open support by independent full jitter.
            write_json(dest/'restricted_unavailable.json',dict(reason=str(e),raw_sha=sha))
            return None
        remember(source,report,s,'restricted_complex')
        if a['tr'] and row['real_sector'] and a.get('tr_phase_budget',1)==2:
            # Optimize two orthogonal real starts from the SAME complex
            # checkpoint; a PAV ranking alone is not a VAP ranking.
            probe=report.get('tr_phase_screen') if a.get('optimal_tr_phase') else None
            first=float(probe['phase']) if probe and probe['resolved'] else 0.
            alternatives=(first,float((first+np.pi/2)%np.pi))
            real_states=[]
            for i,phase in enumerate(alternatives):
                rs=projectors(g,row['momentum'],row['point'],True,phase)
                try:
                    unew,ps,pr,ss=restricted(source,tp,rs,'time_reversal',a['tr_steps'],20+i,f'restricted_real_{i}')
                    remember(ps,pr,ss,f'restricted_real_phase_{i}')
                    phases.append(dict(phase=phase,E_per_site=pr['E_per_site'],
                        E_per_site_error=pr.get('chain_error_per_site'),method='independent_VAP_from_shared_complex',state=str(ps)))
                    real_states.append((unew,ps,pr,ss,rs))
                except staged.SectorUnavailable as e:
                    fail.append(dict(kind=f'restricted_real_phase_{i}',reason=str(e)))
            if real_states:
                tp,source,report,s,phys=min(real_states,key=lambda x:x[2]['E_per_site'])
            else:fail.append(dict(kind='TR',reason='both real starts unavailable; retain complex reference'))
        elif a['tr'] and row['real_sector']:
            trained=False
            probe=report.get('tr_phase_screen') if a.get('optimal_tr_phase') else None
            if probe and probe['resolved']:
                choice=probe['selected'];rs=projectors(g,row['momentum'],row['point'],True,choice['phase'])
                try:
                    unew,ps,pr,ss=restricted(source,tp,rs,'time_reversal',a['tr_steps'],20,'restricted_real_optimal')
                    tp,source,report,s,phys=unew,ps,pr,ss,rs;trained=True
                    phases.append(dict(phase=choice['phase'],E_per_site=choice['pav_E_per_site'],
                        E_per_site_error=choice['pav_E_per_site_error'],method='complex_pool_real_subspace'))
                    remember(source,report,s,'restricted_real')
                except staged.SectorUnavailable as e:
                    fail.append(dict(kind='optimal_real',reason=str(e)))
            # Fallback to two independent PAVs if the shared-pool optimal
            # phase is unavailable; the default still uses this route.
            for i,phase in enumerate(() if trained else (0.,float(np.pi/2))):
                rs=projectors(g,row['momentum'],row['point'],True,phase)
                try:
                    _,ps,pr,_=restricted(source,tp,rs,'tr_phase_pav',0,10+i,f'phase_pav_{i}')
                    phases.append(dict(phase=phase,E_per_site=pr['E_per_site'],
                                       E_per_site_error=pr.get('chain_error_per_site'),state=str(ps)))
                except staged.SectorUnavailable as e:
                    fail.append(dict(kind=f'phase_pav_{i}',reason=str(e)))
            if phases and not trained:
                choice=min(phases,key=lambda x:(x['E_per_site'],x['phase']))
                phys=projectors(g,row['momentum'],row['point'],True,choice['phase'])
                tp,source,report,s=restricted(source,tp,phys,'time_reversal',a['tr_steps'],20,'restricted_real')
                remember(source,report,s,'restricted_real')
            elif not trained:
                fail.append(dict(kind='TR',reason='both real starts numerically unresolved; retain complex reference'))
        # Exact full-space release (not stochastic image subsampling). A
        # fixed number of steps may be worse, so never discard its parent.
        s=stage_spec('release',release_steps,phys)
        released,report=train(a,source,dest/'release'/'state',s,seed+50,release=True)
        remember(released,report,s,'released')
        best=min(outcomes,key=lambda x:x['E_per_site'])
        from vmc_symmetry_selection import full_symmetry_selection
        strict,strict_status=full_symmetry_selection(row,outcomes)
        # Every real intermediate gets a smaller correlation measurement
        # with original normalization. Full measurement for the selected
        # best, and keep both the last tied parent and released candidate.
        raw_record=dict(level='raw',index=0,run_dir=str(raw),measurement_dir=str(raw),
                    parameter_sha256=sha,parent_parameter_sha256=None,projection=None,is_final=False)
        plans=[];records=[raw_record];parent=sha
        for i,o in enumerate(outcomes,1):
            state=Path(o['state']);s=o['spec'];is_release=(i==len(outcomes))
            is_best=(o is best)
            is_strict=o is strict
            measured_final=is_release or is_best or is_strict
            meas_a=dict(a,order_samples=a['order_samples'] if is_best or is_strict else min(a['order_samples'],a['intermediate_order_samples']))
            if not is_best and not is_strict:
                meas_a.pop('order_micro',None);meas_a.pop('order_thin',None)
            basis=a['basis'] if is_best or is_strict else a['intermediate_basis']
            write_json(state/'symmetry_stage_meta.json',dict(level=s['level'],is_final=measured_final,
                         workflow_kind='all_sector_vap',workflow=str(dest),
                         chosen_best=is_best,fully_symmetry_resolved_best=is_strict,restricted_reference=not is_release))
            order=staged.measure_stage(meas_a,s,state,state.parent,seed+100+i,basis)
            o['measurement']=str(order)
            h=staged.param_sha(state)
            records.append(dict(level=s['level'],index=i,run_dir=str(state),measurement_dir=str(order),
                        parameter_sha256=h,parent_parameter_sha256=staged.read(state/'config.json').get('source_theta_sha256',parent),projection=s['projection'],is_final=is_release))
            plans.append(dict(s,index=i,is_final=is_release));parent=h
        # Build actual parent-linked paths. With two real branches, a
        # linear list would incorrectly claim real1 descended from real0.
        # Equal hashes are possible for a zero-step or rejected update.
        # Explicit source paths disambiguate them; the typical path uses
        # stage identities below rather than hash uniqueness.
        bypath={str(Path(r['run_dir']).resolve()):(r,p) for r,p in zip(records[1:],plans)}
        def path_lineage(terminal):
            path=[];seen=set();current=str(Path(terminal).resolve());base=str(raw.resolve())
            while current!=base:
                if current in seen or current not in bypath:raise ValueError('Broken restricted source path')
                seen.add(current);rr,pp=bypath[current];path.append((rr,pp))
                src=staged.read(Path(current)/'config.json').get('source_run')
                if not src:raise ValueError('Missing actual parent path')
                current=str(Path(src).resolve())
            path.reverse();rs=[raw_record];ps=[]
            for i,(rr,pp) in enumerate(path,1):
                final=i==len(path);rs.append(dict(rr,index=i,is_final=final));ps.append(dict(pp,index=i,is_final=final))
            return dict(raw_dir=str(raw),raw_parameter_sha256=sha,plan=ps,records=rs,workflow_kind='all_sector_vap',complete=True)
        main_path=path_lineage(outcomes[-1]['state'])
        write_json(dest/'symmetry_stages.json',main_path)
        chosen_paths={r['run_dir'] for r in main_path['records']}
        for i,o in enumerate(outcomes):
            if o['state'] in chosen_paths:continue
            folder=dest/f'tr_trajectory_{i}';folder.mkdir(exist_ok=True)
            write_json(folder/'symmetry_stages.json',path_lineage(o['state']))
        result=dict(spec=spec,complete=True,tr_restored=bool(best['spec']['tr']),
                    best_full_symmetry=strict,full_symmetry_status=strict_status,
                    tr_phase_screen=phases,results=outcomes,failed_starts=fail,best=best)
        write_json(result_path,result)
        print('[late-release sector result]',row['id'],row['momentum'],row['point'],best,flush=True)
        return result

def selected_row(base,selection):
    return {**base,**{k:selection[k] for k in ('tr_partner','tr_partner_momentum','tr_partner_point','selection_reason') if k in selection}}

def save_tr_partner(row,result,threads):
    """Exact antiunitary partner of the best optimized state, not another VAP.
    Its energy is identical for the real Hamiltonian; do not report a
    fictitious independent Monte Carlo measurement.
    """
    best=result.get('best')
    if (not best or row.get('tr_partner') in (None,row['id'])
            or 'tr_partner_momentum' not in row):return
    source=Path(best['state'])
    t,theta,cfg,sha=vap.read_start(source,threads)
    original=cfg['projection']
    q=','.join(map(str,original['q']))
    p=projectors(t.g,q,original['point'],original['time_reversal'],original['phase'])
    partner=projectors(t.g,row['tr_partner_momentum'],row['tr_partner_point'])
    if (p.real or not np.array_equal(p.forward,partner.forward) or not np.allclose(p.coeff.conj(),partner.coeff,atol=1e-10,rtol=0)
            or not np.array_equal(getattr(p,'gauge_mask',None),getattr(partner,'gauge_mask',None))):
        raise ValueError('TR partner projector is not the exact conjugate')
    F,J,B=t.unpack(theta);transformed=t.pack(F.conj(),np.conjugate(J),B.conj())
    dest=Path(source).parent.parent/'TR_partner';dest.mkdir(exist_ok=True)
    # source.parent.parent is the sector candidate folder (complex/state,
    # restricted/state or release/state).
    h=vap.digest(transformed);meta=dest/'partner.json'
    info=dict(source_state=str(source),source_parameter_sha256=sha,
              parameter_sha256=h,projection=partner.description(),
              E_per_site=best['E_per_site'],E_per_site_error=best.get('E_per_site_error'),
              exact_conjugation=True,independent_mc=False,
              note='Equal expectation by time reversal; no separate energy optimization or sampling')
    if meta.exists():
        if staged.read(meta)!=info or vap.digest(np.load(dest/'final_params.npz',allow_pickle=False)['theta'])!=h:
            raise ValueError('Existing PF TR partner has a different source')
    model={k:cfg[k] for k in ('geometry','L1','L2','t','t1','t2','V','filling','nf','Ns','Nf','seed',
        'backflow','jastrow_shells','rng_seed','kernel_backend','amplitude_kernel','pf_engine','pf_threads','nparam') if k in cfg}
    model.update(ansatz='pfaffian',trial_kind='fullpf_vap',projection=partner.description(),restricted_periodic72=False,
                 steps=0,source_run=str(source),source_theta_sha256=sha,exact_TR_partner=True)
    if 'vap' in cfg:
        model['vap']=dict(cfg['vap'],momentum=row['tr_partner_momentum'],point=row['tr_partner_point'],tr=False,phase=0.,steps=0)
    summary=dict(model,steps_completed=0,final_parameter_sha256=h,
        E_per_site=best['E_per_site'],chain_error_per_site=best.get('E_per_site_error'),
        energy_measurement='inherited_exact_TR_conjugation')
    if not meta.exists():vap.save_npz(dest/'final_params.npz',theta=transformed)
    # A partner is now a valid frozen checkpoint for optional independent
    # energy/order remeasurement, but the inherited energy is not an
    # independent sample. Existing equivalent legacy partner metadata reused.
    for name,payload in [('config.json',model),('summary.json',summary)]:
        out=dest/name
        if out.exists() and staged.read(out)!=payload:raise ValueError('Existing partner checkpoint metadata differs')
        if not out.exists():write_json(out,payload)
    if not meta.exists():write_json(meta,info)
    return str(dest)

def run_candidate(raw,root,a,row,steps):
    raw=Path(raw).resolve();root=Path(root).resolve();a=options(a)
    cfg,_,sha=staged.complete_raw(raw)
    if a['defer_release'] and cfg.get('restricted_periodic72') and steps>1 and a['release_steps']>0:
        from fullpf_periodic_projection import periodic_trial,restrict,quotient
        full,theta,_,_=vap.read_start(raw,a['threads']);p=periodic_trial(full,cfg)
        phys=projectors(full.g,row['momentum'],row['point'])
        try:quotient(p,phys)
        except ValueError as e:
            if 'incompatible with zero supercell momentum' not in str(e):raise
            print('[sector search] incompatible tied momentum; start unrestricted',row['id'],flush=True)
        else:
            tp=restrict(full,p,theta)
            result=run_compatible_candidate(raw,root,a,row,steps,full,p,tp,cfg,sha)
            if result is not None:
                save_tr_partner(row,result,a['threads'])
                return result
            print('[sector search] tied start has no support; retry unrestricted',row['id'],flush=True)
    result=run_direct_candidate(raw,root,a,row,steps)
    save_tr_partner(row,result,a['threads'])
    return result

def options(a):
    # These must be full, exact samples even when the legacy path used probes.
    return {**dict(defer_release=True,release_steps=12,intermediate_order_samples=2048),**a,**dict(probes=0,eval_probes=0,full_from=0,order_probes=0,correlation_probes=0)}

def run_all(raw,root,a,steps,screen_samples,budget=2,explicit=None):
    raw=Path(raw).resolve();root=Path(root).resolve();a=options(a)
    verified=staged.complete_raw(raw)
    g,nf=geometry(verified[0])
    if verified[0].get('gauge_sectors'):a['gauge_sectors']=True
    gauge=bool(a.get('gauge_sectors'))
    rows=enumerate_sectors(g,gauge,nf)
    screen=screen_raw(raw,root,a,rows,screen_samples,verified)
    meta=verified[0].get('momentum_seed') or {}
    tid=meta.get('target_sector_id')
    if tid not in {r['id'] for r in rows}:tid=None
    selected=select_explicit_sectors(screen['sectors'],explicit) if explicit else select_shortlist(screen['sectors'],budget,meta.get('target_q'),tid)
    scheduled={r['id'] for r in selected}
    write_json(root/'sector_coverage.json',dict(expected=len(rows),scheduled=sorted(scheduled),selection=selected,
        screening_only=bool(len(selected)<len(rows)),not_scheduled=[r['id'] for r in rows if r['id'] not in scheduled]))
    byid={r['id']:r for r in rows}
    for r in selected:run_candidate(raw,root,a,selected_row(byid[r['id']],r),steps)

def build_plan(raw_root,output,V,seeds,gauge=False):
    entries=[];cache={}
    for summary in sorted(Path(raw_root).resolve().rglob('raw/summary.json')):
        raw=summary.parent
        if not (raw/'config.json').is_file():continue
        cfg,rep,sha=staged.complete_raw(raw)
        if V is not None and abs(float(cfg['V'])-V)>1e-9:continue
        if seeds and cfg['seed'] not in seeds:continue
        g,nf=geometry(cfg);signed=bool(gauge or cfg.get('gauge_sectors'))
        key=tuple(cfg[k] for k in ('geometry','L1','L2','t','t1','t2'))+(nf,signed)
        if key not in cache:cache[key]=enumerate_sectors(g,signed,nf)
        entries.append(dict(raw=str(raw),raw_sha=sha,V=cfg['V'],seed=cfg['seed'],model=screen_model(cfg),sectors=cache[key],
                            **({'sector_search_dir':'gauge_sector_search'} if signed else {})))
    if not entries:raise ValueError('No completed raw states match the requested V/seeds')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise ValueError('Plan already exists. Use a new path (array mapping must stay frozen)')
    write_json(output,dict(version=1,entries=entries))
    jobs=sum(len(x['sectors']) for x in entries)
    print(f'{len(entries)} raw states; screen-only array 0-{len(entries)-1}; {jobs} independent sector jobs, VAP array 0-{jobs-1}',flush=True)
    return jobs

def build_shortlist_plan(source,output,budget):
    """Freeze two-sector jobs after every raw screen; no changing array mapping.
    Keep all_sectors separately so reuse of the complete screen is verified.
    """
    if Path(output).exists():raise ValueError('Shortlist plan already exists; use a new frozen path')
    entries=staged.read(source)['entries'];out_entries=[]
    coverage=[]
    for e in entries:
        raw=Path(e['raw']);root=raw.parent/e.get('sector_search_dir','sector_search');screen=staged.read(root/'raw_sector_screen.json')
        cfg,_,_=checked_raw(e)
        check_screen(dict(e,model=screen_model(cfg)),screen)
        all_rows=e.get('all_sectors',e['sectors'])
        meta=cfg.get('momentum_seed') or {}
        tid=meta.get('target_sector_id')
        if tid not in {r['id'] for r in all_rows}:tid=None
        ranked=select_shortlist(screen['sectors'],budget,meta.get('target_q'),tid)
        byid={r['id']:r for r in all_rows}
        selected=[byid[r['id']] for r in ranked]
        out_entries.append(dict(e,model=screen_model(cfg),all_sectors=all_rows,sectors=selected,selection=ranked))
        coverage.append((root/'sector_coverage.json',dict(expected=len(all_rows),scheduled=[r['id'] for r in selected],
                    selection=ranked,screening_only=bool(budget and budget<len(all_rows)),
                    not_scheduled=[r['id'] for r in all_rows if r not in selected])))
    # Do not alter coverage for earlier entries if any later screen is stale.
    for path,report in coverage:
        write_json(path,report)
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    write_json(Path(output),dict(version=2,source_plan=str(Path(source).resolve()),budget=budget,entries=out_entries))
    jobs=sum(len(e['sectors']) for e in out_entries)
    print(f'{len(out_entries)} raw states, {jobs} shortlisted jobs, VAP array 0-{jobs-1}',flush=True)
    return jobs

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-root',type=Path);p.add_argument('--write-plan',type=Path)
    p.add_argument('--write-shortlist-plan',type=Path,help='After node-safe screening, freeze selected sectors from --plan')
    p.add_argument('--V',type=float);p.add_argument('--seeds',nargs='+')
    p.add_argument('--plan',type=Path);p.add_argument('--job-index',type=int)
    p.add_argument('--list-plan',action='store_true',help='Print stable array indices and available raw PAV diagnostics')
    p.add_argument('--screen-only',action='store_true',help='One shared PAV screen per raw, no VAP')
    p.add_argument('--raw',type=Path,help='Direct single completed raw input, all sectors')
    p.add_argument('--output',type=Path,help='New per-raw analysis directory (default raw parent/sector_search)')
    p.add_argument('--sector-steps',type=int,default=60)
    p.add_argument('--screen-samples',type=int,default=1024)
    p.add_argument('--sector-labels',nargs='+',help='Explicit sector ids or momentum:point for direct --raw coverage fill')
    p.add_argument('--sector-budget',type=int,default=2,help='Default 2 TR-distinct exploratory sectors, 0 exhaustive')
    p.add_argument('--release-steps',type=int,default=12,help='Full-space steps at end of compatible sector VAP (included in sector-steps)')
    p.add_argument('--defer-release',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--intermediate-order-samples',type=int,default=2048,help='Intermediate correlation samples; full order-samples for best measured candidate')
    p.add_argument('--release-jitter',type=float,default=.005)
    p.add_argument('--sr-mixed-iterations',type=int,default=0)
    p.add_argument('--optimal-tr-phase',action='store_true')
    p.add_argument('--gauge-sectors',action='store_true',help='Resolve gauge-compensated point group (even Nf)')
    p.add_argument('--projected-overlap-fraction',type=float,default=0.)
    p.add_argument('--order-micro',type=int);p.add_argument('--order-thin',type=int)
    p.add_argument('--order-competition-only',action='store_true')
    staged.add_options(p)
    z=p.parse_args(argv)
    if z.sector_labels:
        if z.raw is None or z.plan is not None or z.screen_only or z.output is None:
            p.error('--sector-labels requires direct --raw VAP and a separate --output')
        if z.output.resolve() in [(z.raw.resolve().parent/name).resolve() for name in ('sector_search','gauge_sector_search')]:
            p.error('Use a separate output root for explicit coverage fill')
    if not 0<=z.sr_mixed_iterations<=300:p.error('Mixed SR iterations must be in 0..300')
    if z.write_plan is not None:
        if z.raw_root is None:p.error('--write-plan needs --raw-root')
        return build_plan(z.raw_root,z.write_plan,z.V,z.seeds,z.gauge_sectors)
    if z.write_shortlist_plan is not None:
        if z.plan is None:p.error('--write-shortlist-plan requires --plan')
        return build_shortlist_plan(z.plan,z.write_shortlist_plan,z.sector_budget)
    a=options(staged.resolved(vars(z),dict(point='none',threads=3,sr_blas_threads=3,batch=64,max_mib=8192,micro=55,basis='ab')))
    if z.sr_mixed_iterations:a['sr_mixed_iterations']=z.sr_mixed_iterations
    if z.optimal_tr_phase:a['optimal_tr_phase']=True
    if z.gauge_sectors:a['gauge_sectors']=True
    if not 0<=z.projected_overlap_fraction<1:p.error('Projected overlap fraction must be in [0,1)')
    if z.projected_overlap_fraction:a['projected_overlap_fraction']=z.projected_overlap_fraction
    for k in ('order_micro','order_thin'):
        val=getattr(z,k)
        if val is not None:
            if val<1:p.error('Order sampling overrides must be positive')
            a[k]=val
    if z.order_competition_only:a['order_competition_only']=True
    a.update(release_jitter=z.release_jitter,release_steps=z.release_steps,defer_release=z.defer_release,
             intermediate_order_samples=z.intermediate_order_samples)
    if z.release_steps<1 or z.intermediate_order_samples<a['chains'] or z.intermediate_order_samples%a['chains'] or z.sector_steps<1 or z.screen_samples<4*a['chains'] or z.screen_samples%a['chains'] or z.sector_budget<0 or not np.isfinite(z.release_jitter) or z.release_jitter<=0:
        p.error('Invalid steps, screen samples, budget or release jitter')
    if z.plan is not None:
        entries=staged.read(z.plan)['entries']
        if any(r['id'].startswith('g') for e in entries for r in e['sectors']):a['gauge_sectors']=True
        if z.output is not None and len(entries)>1:p.error('--output applies to a single raw only; use default separate directories for multi-raw plan')
        if z.list_plan:
            print('index\tV\tseed\tq\tirrep\tweight\tweight_error\tPAV_E/N\tPAV_error\tstatus')
            j=0
            for e in entries:
                raw=Path(e['raw']);root=z.output or raw.parent/e.get('sector_search_dir','sector_search')
                sr=staged.read(root/'raw_sector_screen.json') if (root/'raw_sector_screen.json').is_file() else {}
                if sr:check_screen(e,sr)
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
        verified=checked_raw(e)
        root=z.output or raw.parent/e.get('sector_search_dir','sector_search')
        screen_raw(raw,root,a,e.get('all_sectors',e['sectors']),z.screen_samples,verified)
        if not z.screen_only:
            selection=next((r for r in e.get('selection',[]) if r['id']==s['id']),{})
            run_candidate(raw,root,a,selected_row(s,selection),z.sector_steps)
    elif z.raw is not None:
        raw=z.raw.resolve();cfg0=staged.read(raw/'config.json')
        signed=bool(a.get('gauge_sectors') or cfg0.get('gauge_sectors'))
        root=z.output or raw.parent/('gauge_sector_search' if signed else 'sector_search')
        if z.screen_only:
            verified=staged.complete_raw(raw);g,nf=geometry(verified[0])
            screen_raw(raw,root,a,enumerate_sectors(g,bool(a.get('gauge_sectors') or verified[0].get('gauge_sectors')),nf),z.screen_samples,verified)
        else:run_all(raw,root,a,z.sector_steps,z.screen_samples,z.sector_budget,z.sector_labels)
    else:p.error('Supply --raw or --plan, or --raw-root with --write-plan')
    if a['auto_scan'] and not z.screen_only:
        staged.scan(raw.parent,a)

if __name__=='__main__':main()
