"""PAV (zero steps) or VAP from an unrestricted Pfaffian training directory."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import run_unrestricted_vmc as runner
from fullpf_symmetry import projectors, POINTS
from fullpf_projected_sampler import ProjectedSampler
from fullpf_projected import ProjectedPool, evaluate, sr_system
from fullpf_stats import energy_diagnostics
from measure_fullpf_order import read_parameters
from unrestricted_ansatz import block_error, sr_direction


def read_start(run, threads, initial=False):
    cfg = json.loads((run/'config.json').read_text())
    if (cfg.get('ansatz') != 'pfaffian' or cfg.get('geometry') not in ('primitive','ring3','fullpf72')
            or cfg.get('trial_kind') in ('slater72','periodic72')):
        raise ValueError('Need an unrestricted spinless Pfaffian run')
    _,theta,digest = read_parameters(run,initial)
    if (run/'summary.json').is_file():
        summary = json.loads((run/'summary.json').read_text())
        for field in ('t','t1','t2','V','L1','L2','geometry','ansatz','jastrow_shells','backflow'):
            if field in summary and field in cfg and cfg[field]!=summary[field]:
                raise ValueError(f'Input {field} disagrees with the training summary')
    else:
        summary = {}
    cfg.update(trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',
               mc_seed=None,sr_scratch_dir=None,packed_sr=False,packed_layout='active',
               amplitude_kernel='cached',pf_threads=threads,derivative_kernel='auto')
    g,nf = runner.geometry(cfg)
    if summary.get('Nf',nf)!=nf or summary.get('Ns',g.Ns)!=g.Ns:
        raise ValueError('Input particles or lattice size disagree with the training summary')
    t = runner.make_trial(g,nf,cfg)
    if theta.shape != (t.nparam,) or not np.isfinite(cfg['V']):
        raise ValueError('Incompatible parameter layout or Hamiltonian')
    return t,theta,cfg,digest


def sampler(t, sec, a, stream):
    seed = np.random.SeedSequence([a.seed,stream])
    return ProjectedSampler(t,sec,seed,a.chains,a.micro,False,a.global_probability,
                            a.balanced_probability,a.raw_burn,a.correction_span)


def validation_values(t,theta,sec,v,occ,logs,batch,probes,seed):
    """Full orbit sums by default, paired stochastic numerators on request.

    Conditional on the entire Markov history, the two energy estimates
    have independent noise, including across repeats of the same state.
    The mean square half-difference estimates the extra variance of their
    average. It is already included in the chain error.
    """
    pool = ProjectedPool(sec,occ,logs)
    stats = dict(unique=len(pool.occ),eval_probes=probes)
    if not probes or probes>=len(sec.coeff):
        local,_,_ = evaluate(t,theta,sec,pool.occ,pool.logs,v,batch=batch)
        stats.update(energy_method='complete',probe_error_per_site=0.)
        return local[pool.index],stats
    offsets = np.random.default_rng(seed).random((len(occ),2))
    pair,_,_ = evaluate(t,theta,sec,occ,logs,v,batch=batch,
                        probes=probes,offsets=offsets,paired=True)
    delta = (pair[:,0]-pair[:,1])*.5
    stats.update(energy_method='paired_probes',probe_replicas=2,
                 probe_error_per_site=np.linalg.norm(delta.real)/(len(occ)*t.g.Ns),
                 probe_variance_per_site=np.mean(abs(delta)**2)/t.g.Ns)
    return pair.mean(axis=1),stats


def energy_report(t,theta,sec,v,a,stream):
    start = perf_counter()
    chain = sampler(t,sec,a,stream)
    occ,logs,stats = chain.draw(theta,a.eval_samples,a.eval_burn,a.eval_thin)
    split = perf_counter()
    values,method = validation_values(t,theta,sec,v,occ,logs,a.batch,a.eval_probes,
                                      np.random.SeedSequence([a.seed,stream,1]))
    mean = values.mean()
    result = energy_diagnostics(values,a.chains)
    variance = np.mean(abs(values-mean.real)**2)/t.g.Ns
    if method['energy_method']=='complete':
        result['variance_per_site'] = variance
    else:
        # Do not report probe noise as a property of the wavefunction.
        # ESS and R-hat here are for the noisy energy estimator only.
        result['noisy_variance_per_site'] = variance
        for name in ('energy_ess_estimate','energy_split_rhat'):
            if name in result:
                result['noisy_'+name] = result.pop(name)
    result.update(E=mean.real,E_imag=mean.imag,E_per_site=mean.real/t.g.Ns,**method,
                  block_error_per_site=block_error(values,a.chains)/t.g.Ns,
                  samples=len(values),sampler=stats,
                  sampling_seconds=split-start,evaluation_seconds=perf_counter()-split,
                  seed_stream=stream)
    if 'energy_chain_error' in result:
        result['chain_error_per_site'] = result['energy_chain_error']/t.g.Ns
    if (getattr(a,'optimal_tr_phase',False) and method['energy_method']=='complete' and sec.q is not None
            and not sec.real and np.max(abs(sec.coeff.imag))<1e-12):
        from fullpf_projected_sampler import coherent_logs
        from fullpf_tr_phase import optimal_real_phase
        try:result['tr_phase_screen']=optimal_real_phase(coherent_logs(logs,sec),values,a.chains,t.g.Ns)
        except (ValueError,np.linalg.LinAlgError) as exc:result['tr_phase_screen']=dict(resolved=False,reason=str(exc))
    return result


def step(t,theta,chain,v,a,burn,iteration,restriction=None):
    start = perf_counter()
    from fullpf_periodic_projection import lift
    expanded = theta if restriction is None else lift(t,restriction,theta)
    occ,logs,stats = chain.draw(expanded,a.samples,burn,a.thin)
    drawn = perf_counter()
    sector = chain.sector
    pool = ProjectedPool(sector,occ,logs)
    # Absolute (one-based) index makes the schedule independent of --steps
    # when resuming. No extra random numbers are consumed during exact SR.
    probes = 0 if a.full_from and iteration >= a.full_from else a.probes
    offsets = chain.rng.random((len(pool.occ),2)) if probes else None
    el,z,j = evaluate(t,expanded,sector,pool.occ,pool.logs,v,True,a.batch,a.max_mib,
                      probes,offsets,a.sr_scratch_dir,restriction=restriction)
    evaluated = perf_counter()
    from contextlib import nullcontext
    blas = nullcontext()
    sr_threads = getattr(a,'sr_blas_threads',0)
    if sr_threads:
        try:
            from threadpoolctl import threadpool_limits
            blas = threadpool_limits(limits=sr_threads,user_api='blas')
        except ImportError:
            raise RuntimeError('Install threadpoolctl to use --sr-blas-threads')
    with blas:
        design,g,f = sr_system(t if restriction is None else restriction,sector,pool.weights,el,z,j,a.max_mib,a.sr_scratch_dir)
        del z,j
        d,info = sr_direction(design,g,a.shift,tol=a.cg_tol,maxiter=a.cg_maxiter,
                              solver='auto',dual_max_rows=a.dual_rows,sample_force=f,
                              precondition_rank=getattr(a,'sr_precondition_rank',64),
                              mixed_until=getattr(a,'sr_mixed_iterations',0),mixed_max_mib=a.max_mib,
                              parameter_row_rank=getattr(a,'sr_parameter_row_rank',0),
                              mixed_dual=getattr(a,'sr_mixed_dual',False))
        if not np.isfinite(d).all() or g@d < 0:
            raise FloatingPointError('Invalid projected SR direction')
        delta = -a.lr*d
        delta *= min(1.,a.max_norm/max(np.linalg.norm(delta),1.e-300),
                     a.radius/max(np.linalg.norm(design@delta),1.e-300))
        info['sr_blas_limit'] = sr_threads
        info['sr_design_bytes'] = design.nbytes
        del design
    solved = perf_counter()
    energy = float((pool.weights@el).real)
    accepted = False
    candidate = None
    ess = 0.
    subset=getattr(a,'control_subset_samples',0)
    subset_active=(a.control=='energy' and not probes and 4*a.chains<=subset<len(pool.index) and subset%a.chains==0)
    subset_report=None
    for attempt in range(a.max_backtracks+1):
        new = theta+delta
        new_full = new if restriction is None else lift(t,restriction,new)
        # Energy-controlled VAP usually accepts a high-overlap trial.
        # Compute signed amplitudes with the energy sweep instead of
        # factoring all images a second time. Bound the extra root buffer.
        roots = logs_new = candidate_logs = None
        try:
            prep = t.prepare(new_full)
        except (ValueError,FloatingPointError):
            prep = None
        if (prep is not None and a.control=='energy' and not subset_active and 40<=t.nf<=192
                and t.g.Ns>=144 and prep.has_backflow and a.min_ess<=.9
                and 4*pool.logs.nbytes <= a.max_mib*2**20):
            from fullpf_projected import image_energy_logs
            logs_new,roots = image_energy_logs(prep,sector,pool.occ,v,a.batch)
        ess = 0.
        if prep is not None:
            try:
                candidate_logs,w,ess = pool.reweight(prep,logs_new)
            except (ValueError,FloatingPointError):
                pass
        if candidate_logs is not None and ess >= a.min_ess:
            if a.control == 'energy':
                mask = w > 0
                if subset_active:
                    from vmc_control_subset import evaluate_gate
                    if getattr(a,'control_subset_progressive',False):
                        from vmc_control_progressive import progressive_gate as evaluate_gate
                    def eval_ids(ids):return evaluate(t,new_full,sector,pool.occ[ids],candidate_logs[ids],v,batch=a.batch)[0]
                    subset_report,_,vals=evaluate_gate(pool,w,el,a.chains,subset,1e-4*(g@delta),
                        eval_ids,getattr(a,'control_subset_sigma',4.),a.min_ess)
                    if subset_report['accept']:candidate=energy+subset_report['delta'];accepted=True
                    else:
                        candidate=float((w[mask]@vals[mask]).real)
                        accepted=candidate<=energy+1.e-4*(g@delta)
                else:
                    test,_,_ = evaluate(t,new_full,sector,pool.occ[mask],candidate_logs[mask],v,
                                         batch=a.batch,image_energy=None if roots is None else roots[mask])
                    candidate = float((w[mask]@test).real)
                    accepted = candidate <= energy+1.e-4*(g@delta)
            else:
                accepted = True
        if accepted:
            theta = new
            break
        delta *= .5
    if subset_active:
        info.update(control_subset=subset_report,reweighted_E_is_subset_estimate=bool(subset_report and subset_report['accept']))
    chain.retain_endpoints(theta if restriction is None else lift(t,restriction,theta),
                           pool,candidate_logs if accepted else pool.logs)
    end = perf_counter()
    row = dict(E_per_site=energy/t.g.Ns,
               reweighted_E_per_site=None if candidate is None else candidate/t.g.Ns,
               **stats,unique=len(pool.occ),samples=a.samples,accepted=accepted,
               probes=probes,full_sum=not probes or probes>=len(sector.coeff),
               step_norm=np.linalg.norm(delta) if accepted else 0.,
               gradient_norm=np.linalg.norm(g),ess_fraction=ess,backtracks=attempt,
               sampling_seconds=drawn-start,energy_gradient_seconds=evaluated-drawn,
               sr_seconds=solved-evaluated,control_seconds=end-solved,total_seconds=end-start,
               **info)
    return theta,row


def digest(theta):
    return hashlib.sha256(theta.tobytes()).hexdigest()


def save_npz(path,**data):
    tmp = path.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:
        np.savez(f,**data)
    tmp.replace(path)


def save(out,theta,chain,history,key):
    # A single atomic file owns parameters, chain configurations, RNG and trace.
    save_npz(out/'checkpoint.npz',theta=theta,step=len(history),key=key,
             history=json.dumps(history,default=lambda x:x.item(),allow_nan=False),
             rng=json.dumps(chain.rng.bit_generator.state),
             occ=np.empty((0,0),np.int64) if chain.occ is None else chain.occ)
    runner.write_csv(out/'trace.csv',history)


def restore(out,theta,chain,key):
    with np.load(out/'checkpoint.npz',allow_pickle=False) as data:
        if data['key'].item()!=key:
            raise ValueError('Cannot resume with different input state, model, sector or sampler')
        hist = json.loads(data['history'].item())
        u = data['theta']
        x = data['occ']
        if len(hist) != int(data['step']) or u.shape != theta.shape or not np.isfinite(u).all():
            raise ValueError('Invalid VAP checkpoint')
        if hist:
            if (x.shape != (chain.chains,chain.trial.nf) or x.dtype.kind!='i'
                    or x.min()<0 or x.max()>=chain.trial.g.Ns or (np.diff(x,axis=1)<=0).any()):
                raise ValueError('Invalid checkpoint walkers')
            chain.occ = x
        elif x.size or not np.array_equal(u,theta):
            raise ValueError('Invalid initial checkpoint')
        chain.rng.bit_generator.state = json.loads(data['rng'].item())
    return u,hist


def validation_record(out,key):
    """Written last, after both the final state and the independent report."""
    files = ('checkpoint.npz','final_params.npz','config.json','summary.json')
    if (out/'before.json').is_file():
        files += ('before.json',)
    return dict(key=key,files={name:hashlib.sha256((out/name).read_bytes()).hexdigest()
                              for name in files})


def completed_report(out,key,hashes,theta,steps,need_before):
    """Never count a reused report as a fresh sample or skip an unfinished fit."""
    try:
        record = json.loads((out/'validation_record.json').read_text())
        if record != validation_record(out,key):
            return None
        summary = json.loads((out/'summary.json').read_text())
    except (OSError,ValueError):
        return None
    if (summary.get('steps_completed')!=steps or summary.get('source_hashes')!=hashes
            or summary.get('final_parameter_sha256')!=digest(theta)
            or (need_before and summary.get('before') is None)):
        return None
    return summary


def run(a):
    t,theta,cfg,initial_hash = read_start(a.run,a.threads,a.initial)
    parent_hash=initial_hash
    if getattr(a,'release_periodic72',False):
        from fullpf_periodic_projection import periodic_trial,release_perturbation
        if not cfg.get('restricted_periodic72'):
            raise ValueError('Release requires an expanded periodic72 stage')
        p=periodic_trial(t,cfg)
        theta,release_norm=release_perturbation(t,p,theta,a.release_jitter,a.release_seed)
        initial_hash=digest(theta)
        cfg['restricted_periodic72']=False
        cfg.pop('quotient_images',None)
        cfg['released_periodic72']=True
        cfg['release_relative_norm']=release_norm
    elif cfg.get('restricted_periodic72'):
        raise ValueError('Use periodic72 restricted training or explicitly --release-periodic72')
    # A definite-sector intrinsic state can have exactly zero overlap with
    # another sector. This explicit independent restart opens its support;
    # it is not part of the PAV measurement of the original raw state.
    if getattr(a,'sector_jitter',0.):
        rng=np.random.default_rng(a.seed+84721)
        f,v0,eta=t.unpack(theta)
        noise=rng.normal(size=t.norb)+1j*rng.normal(size=t.norb)
        noise*=a.sector_jitter*np.linalg.norm(f[t.upper])/max(np.linalg.norm(noise),1.e-300)
        f[t.upper]+=noise
        f[t.upper[1],t.upper[0]]=-f[t.upper]
        theta=t.pack(f,v0,eta)
        initial_hash=digest(theta)
        cfg['sector_restart_relative_norm']=a.sector_jitter
    t.global_probability = a.global_probability
    t.balanced_probability = a.balanced_probability
    t.global_filter = a.global_filter
    t.local_filter = a.local_filter
    sector = projectors(t.g,a.momentum,a.point,a.tr,a.phase)
    source_v=cfg['V']
    target_v=getattr(a,'target_v',None)
    if target_v is not None:
        if (not np.isfinite(target_v) or a.initial or getattr(a,'release_periodic72',False)
                or cfg.get('projection')!=sector.description() or cfg.get('restricted_periodic72')
                or not (a.run/'summary.json').is_file()):
            raise ValueError('V continuation requires a completed unrestricted state with the same projector')
        cfg['V']=target_v
        cfg['source_V']=source_v
        cfg['cross_V_continuation']=True
        # These describe an operation on the current initial parameters, not
        # an ancestral release performed at a different V.
        cfg.pop('released_periodic72',None)
        cfg.pop('release_relative_norm',None)
    v = cfg['V']
    chain = sampler(t,sector,a,0)
    out = a.output
    if a.raw_burn and a.eval_burn==0:
        raise ValueError('Use projected thermalization after raw warmup')
    if out.resolve()==a.run.resolve():
        raise ValueError('Use a new output directory for projected states')
    options = {k:str(x.resolve()) if isinstance(x,Path) else x for k,x in vars(a).items()}
    signature = {k:x for k,x in options.items() if k not in
                 ('resume','output','steps','max_mib','sr_scratch_dir','run','skip_before','reuse_complete')}
    if signature.get('target_v') is None:
        signature.pop('target_v',None)
    # Preserve the resume key of runs made before these optional controls.
    if signature['correction_span'] == 1:
        signature.pop('correction_span')
    if not signature['local_filter']:
        signature.pop('local_filter')
    if signature['eval_probes'] == 0:
        signature.pop('eval_probes')
    if signature['full_from'] == 0:
        signature.pop('full_from')
    if signature.get('sr_blas_threads',0)==0:
        signature.pop('sr_blas_threads',None)
    if signature.get('sr_precondition_rank',64)==64:
        signature.pop('sr_precondition_rank',None)
    if not signature.get('optimal_tr_phase',False):signature.pop('optimal_tr_phase',None)
    overlap_steps=int(a.steps*getattr(a,'overlap_fraction',0.))
    signature.pop('overlap_fraction',None)
    if overlap_steps:signature['projected_overlap_steps']=overlap_steps
    if not signature.get('control_subset_samples',0):
        signature.pop('control_subset_samples',None);signature.pop('control_subset_sigma',None)
    if not signature.get('control_subset_progressive',False):signature.pop('control_subset_progressive',None)
    if not signature.get('sr_parameter_row_rank',0):signature.pop('sr_parameter_row_rank',None)
    if not signature.get('sr_mixed_dual',False):signature.pop('sr_mixed_dual',None)
    else:signature['sr_mixed_dual_max_mib']=a.max_mib
    if not signature.get('sr_mixed_iterations',0):signature.pop('sr_mixed_iterations',None)
    else:signature['sr_mixed_max_mib']=a.max_mib
    if not signature.get('sector_jitter',0.):
        signature.pop('sector_jitter',None)
    if not signature.get('release_periodic72',False):
        for key in ('release_periodic72','release_jitter','release_seed'):
            signature.pop(key,None)
    model = {k:cfg[k] for k in ('geometry','L1','L2','t','t1','t2','V','backflow','jastrow_shells')}
    model.update(Ns=t.g.Ns,Nf=t.nf)
    key = hashlib.sha256(json.dumps([model,initial_hash,signature],
                                     sort_keys=True).encode()).hexdigest()
    files = ('fullpf_projected.py','fullpf_projected_sampler.py','fullpf_symmetry.py',
             'fullpf_kernels.py','fullpf_columns.py','fullpf_joint.py','fullpf_transitions.py','fullpf_sr.py',
             'fullpf_stats.py','fullpf_periodic_projection.py',
             'run_fullpf_vap.py','measure_fullpf_order.py','../native_ed/geometry.py')
    hashes = runner.source_hashes(cfg)
    if hasattr(sector,'gauge_mask'):files+=('fullpf_gauge_symmetry.py',)
    if getattr(a,'control_subset_samples',0):files+=('vmc_control_subset.py',)
    if getattr(a,'control_subset_progressive',False):files+=('vmc_control_progressive.py',)
    if getattr(a,'optimal_tr_phase',False):files+=('fullpf_tr_phase.py',)
    hashes.update({name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                   for name in files})
    # The incoming theta is always an unrestricted base vector. The new
    # projector replaces the preceding one when chaining stages.
    previous = cfg.get('projection')
    cfg.update(trial_kind='fullpf_vap',projection=sector.description(),vap=options,
               source_run=str(a.run.resolve()),source_theta_sha256=parent_hash,
               source_projection=previous,run_dir=str(out.resolve()),steps=a.steps,
               samples=a.samples,eval_samples=a.eval_samples,chains=a.chains,
               burn=a.burn,thin=a.thin,eval_burn=a.eval_burn,rng_seed=a.seed,
               global_probability=a.global_probability,balanced_probability=a.balanced_probability,
               global_filter=a.global_filter,local_filter=a.local_filter,
               measure_orders=False,pair_basis='off',pair_samples=0,mode='mc',optimizer='sr')
    history = []
    first = None
    if a.resume:
        theta,history = restore(out,theta,chain,key)
        if len(history)>a.steps:
            raise ValueError('Requested total steps precede checkpoint')
        if getattr(a,'reuse_complete',False) and len(history)==a.steps:
            done = completed_report(out,key,hashes,theta,a.steps,not a.skip_before)
            if done is not None:
                print('Reusing completed validation, no new samples',out,'E/N',done['E_per_site'],flush=True)
                return done
        if (out/'before.json').is_file():
            first = json.loads((out/'before.json').read_text())
    else:
        out.mkdir(parents=True,exist_ok=False)
        save_npz(out/'initial_params.npz',theta=theta)
        if a.steps:
            save(out,theta,chain,history,key)
    runner.write_json(out/'config.json',cfg)
    print('VAP' if a.steps else 'PAV',model,sector.description(),flush=True)
    if a.steps and not a.skip_before and first is None:
        with np.load(out/'initial_params.npz',allow_pickle=False) as data:
            initial = data['theta']
        if digest(initial) != initial_hash:
            raise ValueError('Corrupt initial state')
        first = energy_report(t,initial,sector,v,a,1)
        runner.write_json(out/'before.json',first)
        print('PAV E/N',first['E_per_site'],flush=True)
    from types import SimpleNamespace
    for i in range(len(history),a.steps):
        use=SimpleNamespace(**dict(vars(a),control='overlap')) if i<overlap_steps else a
        theta,row = step(t,theta,chain,v,use,a.burn if i else a.eval_burn,i+1)
        history.append(dict(step=i+1,control=use.control,**row))
        save(out,theta,chain,history,key)
        print(f"{i+1}/{a.steps} E/N={row['E_per_site']:.9f} moved={row['moved']:.3f} "
              f"ESS={row['ess_fraction']:.3f} update={row['accepted']} "
              f"{row['total_seconds']:.2f}s",flush=True)
    # Fresh streams for validation. PAV-only runs use the same stream as
    # a VAP run's before.json, allowing like-for-like comparisons.
    result = energy_report(t,theta,sector,v,a,2 if a.steps else 1)
    summary = dict(**model,**result,projection=sector.description(),source_hashes=hashes,
                   computed_projection_images=len(sector.coeff),restricted_periodic72=False,
                   release_relative_norm=cfg.get('release_relative_norm'),
                   steps_completed=len(history),updates=sum(r['accepted'] for r in history),
                   initial_parameter_sha256=initial_hash,source_theta_sha256=parent_hash,final_parameter_sha256=digest(theta),
                   before=first)
    if target_v is not None:
        summary['source_V']=source_v
    if first is not None:
        summary['change_per_site'] = result['E_per_site']-first['E_per_site']
        if 'chain_error_per_site' in result and 'chain_error_per_site' in first:
            summary['change_chain_error_per_site'] = np.hypot(result['chain_error_per_site'],
                                                              first['chain_error_per_site'])
    save_npz(out/'final_params.npz',theta=theta)
    runner.write_json(out/'summary.json',summary)
    if a.steps:
        runner.write_json(out/'validation_record.json',validation_record(out,key))
    print(result['energy_method'],'E/N',result['E_per_site'],'chain error',result.get('chain_error_per_site'),
          'split Rhat',result.get('energy_split_rhat',result.get('noisy_energy_split_rhat')),flush=True)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path,help='Directory with config.json and final_params.npz')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--momentum',default='gamma',help='gamma, K, Kp, M, q1,q2 or off')
    p.add_argument('--point',choices=POINTS,default='none')
    p.add_argument('--sr-scratch-dir',type=Path,help='Existing local directory for file-backed SR derivatives')
    p.add_argument('--local-filter',action='store_true',help='Early Jastrow test for local proposals')
    p.add_argument('--global-filter',action='store_true',help='Early Jastrow test for global proposals')
    p.add_argument('--tr',action='store_true',help='Real part after space-group projection')
    p.add_argument('--phase',type=float,default=0.,help='TR phase in radians')
    p.add_argument('--sector-jitter',type=float,default=0.,help='Explicit nonzero full-Pfaffian restart perturbation when a sector has no support')
    p.add_argument('--release-periodic72',action='store_true',help='Untie a periodic72-derived expanded state, add H-breaking noise')
    p.add_argument('--release-jitter',type=float,default=.005,help='Relative norm of nonperiodic pairing perturbation')
    p.add_argument('--release-seed',type=int,default=93012)
    p.add_argument('--target-v',type=float,help='Continue a completed unrestricted projected state at a new V (same projector)')
    p.add_argument('--initial',action='store_true',help='Use initial_params.npz')
    p.add_argument('--resume',action='store_true',help='Resume VAP to --steps total updates attempted')
    p.add_argument('--reuse-complete',action='store_true',
                   help='With --resume, reuse a verified finished validation at the requested step')
    p.add_argument('--skip-before',action='store_true',help='Skip independent initial PAV evaluation')
    p.add_argument('--eval-probes',type=int,default=0,
                   help='Screening only. Two independent quadratures of this many images each. 0 is exact')
    p.add_argument('--correction-span',type=int,default=1,
                   help='Max raw sweeps in one image per projected MH test, capped at frame boundaries')
    p.add_argument('--full-from',type=int,default=0,
                   help='Use complete image sums for training starting at this 1-based step (0 disables)')
    p.add_argument('--control',choices=('overlap','energy'),default='overlap')
    p.add_argument('--control-subset-samples',type=int,default=0,help='Optional paired candidate-energy gate; 0 uses full exact control')
    p.add_argument('--control-subset-sigma',type=float,default=4.)
    p.add_argument('--control-subset-progressive',action='store_true',help='Optional nested two-look candidate gate with full-pool old energies')
    p.add_argument('--overlap-fraction',type=float,default=0.,help='Early overlap-only trust-region fraction before final energy control')
    p.add_argument('--optimal-tr-phase',action='store_true',help='Estimate optimal real component from exact complex energy pool')
    p.add_argument('--sr-mixed-dual',action='store_true',help='Optional single-precision compact sample factor, final exact double residual')
    for name,value in (('steps',0),('samples',256),('eval-samples',1024),('chains',16),
                       ('burn',4),('raw-burn',0),('thin',2),('eval-burn',64),('eval-thin',2),
                       ('micro',None),('seed',93011),('threads',1),('max-mib',3072),
                       ('batch',16),('probes',0),('cg-maxiter',100),('dual-rows',2048),('max-backtracks',5),
                       ('sr-blas-threads',0),('sr-precondition-rank',64),('sr-mixed-iterations',0),('sr-parameter-row-rank',0)):
        p.add_argument('--'+name,type=int,default=value)
    for name,value in (('shift',.05),('lr',.01),('max-norm',.25),('radius',.1),
                       ('cg-tol',1.e-6),('min-ess',.6),('global-probability',.01),
                       ('balanced-probability',0.)):
        p.add_argument('--'+name,type=float,default=value)
    a = p.parse_args(argv)
    if a.control_subset_progressive and not a.control_subset_samples:p.error('Progressive subset requires --control-subset-samples')
    if a.control_subset_samples<0 or (a.control_subset_samples and (a.chains<4 or a.control_subset_samples<4*a.chains or a.control_subset_samples%a.chains or a.control_subset_samples>=a.samples or a.control!='energy' or not np.isfinite(a.control_subset_sigma) or a.control_subset_sigma<3)):p.error('Subset control needs energy control, >=4 complete chain frames, sigma >=3')
    if not 0<=a.overlap_fraction<1 or (a.overlap_fraction and a.control!='energy'):p.error('Overlap fraction requires 0<=fraction<1 and energy control')
    if not 0<=a.sr_parameter_row_rank<=512:p.error('Parameter row preconditioner rank must be in 0..512')
    if not 0<=a.sr_mixed_iterations<=3*a.cg_maxiter:
        p.error('Early mixed SR iterations must be between 0 and 3*CG_MAXITER')
    if not np.isfinite(a.sector_jitter) or a.sector_jitter<0:
        p.error('sector-jitter must be finite and nonnegative')
    if a.sr_scratch_dir is not None and not a.sr_scratch_dir.is_dir():
        p.error('Use an existing --sr-scratch-dir')
    if not 0 < a.global_probability < 1:
        p.error('Use 0 < --global-probability < 1')
    if a.eval_probes<0 or a.eval_probes==1:
        p.error('Use 0 for full energy evaluation or --eval-probes >=2 for paired screening')
    if a.correction_span<1 or a.full_from<0 or (a.full_from and not a.probes):
        p.error('Need positive --correction-span and nonnegative --full-from with --probes')
    if a.probes and (a.probes<2 or a.control!='overlap'):
        p.error('Use >=2 image probes with overlap control, or 0 for the full sum')
    if (a.steps<0 or a.seed<0 or a.max_backtracks<0 or a.sr_blas_threads<0 or a.sr_precondition_rank<1 or min(a.burn,a.eval_burn)<0
            or min(a.batch,a.threads,a.cg_maxiter,a.max_mib,a.thin,a.eval_thin,a.samples)<1
            or a.chains<2 or a.eval_samples<4*a.chains or a.eval_samples%a.chains or a.samples%a.chains
            or not 0 < a.min_ess <= 1 or (a.resume and not a.steps)
            or not all(np.isfinite(x) and x>0 for x in (a.shift,a.lr,a.max_norm,a.radius,a.cg_tol))):
        p.error('Check step, sample, chain and SR controls. Use complete frames and >=4 evaluation frames')
    return run(a)


if __name__ == '__main__':
    main()
