#!/usr/bin/env python3
"""Freeze and independently remeasure competitive PF/Slater energies.

No optimization, no changes to source checkpoints, no pairing measurement.
The actual saved physical projector (and exact valid quotient, if tied) is
used, never a default Gamma or automatically released state. Stream complete
frames of independent chains with atomic resume for large sample counts.
"""
import argparse,csv,hashlib,json,fcntl
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import numpy as np
import run_unrestricted_vmc as runner
import run_fullpf_vap as vap
from fullpf_symmetry import projectors
from fullpf_sector_search import momentum_label
from fullpf_stats import energy_diagnostics
from unrestricted_ansatz import block_error
from fullpf_projected import ProjectedPool

MODEL=('Ns','Nf','t','t1','t2','V','backflow','jastrow_shells')

def read(p):return json.loads(Path(p).read_text())
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def number(x):
    try:y=float(x);return y if np.isfinite(y) else None
    except (TypeError,ValueError):return None

def source(row):
    run=Path(row['run_dir']).resolve()
    cfg=read(run/'config.json');report=read(run/'summary.json')
    theta=np.load(run/'final_params.npz',allow_pickle=False)['theta']
    sha=digest(theta);expected=row.get('final_parameter_sha256') or row.get('parameter_sha256')
    if sha!=report.get('final_parameter_sha256') or (expected and sha!=expected):
        raise ValueError(f'Parameters changed: {run}')
    if report.get('steps_completed')!=cfg.get('steps'):raise ValueError(f'Incomplete source: {run}')
    from fullpf_stats import check_final_checkpoint
    # Slater/Bloch and periodic PF may have reduced checkpoint theta while
    # summary hashes name the expanded full wavefunction. Compare the
    # recorded step budget; the full parameter file is checked above.
    checkpoint=run/'checkpoint.npz'
    if checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as z:
            if 'step' in z and int(z['step'])!=report['steps_completed']:raise ValueError(f'Stale source summary: {run}')
            if 'theta' in z and not cfg.get('restricted_chart') and not cfg.get('restricted_periodic72') and digest(z['theta'])!=sha:
                raise ValueError(f'Checkpoint/source hash mismatch: {run}')
    model={k:report.get(k,cfg.get(k)) for k in MODEL}
    if any(x is None for x in model.values()):raise ValueError(f'Missing physical model metadata: {run}')
    if abs(float(row['V'])-model['V'])>1e-10 or abs(float(row['E_per_site'])-report['E_per_site'])>1e-10:
        raise ValueError(f'Stale scan row: {run}')
    proj=cfg.get('projection')
    return dict(run_dir=str(run),ansatz=cfg['ansatz'],seed=cfg['seed'],model=model,projection=proj,
        parameter_sha256=sha,prior_E_per_site=report['E_per_site'],
        prior_error_per_site=report.get('chain_error_per_site'),
        LC=number(row.get('competition_LC_opposite_intertriangle_qmax')),
        CO=number(row.get('competition_CO_full_intertriangle_qmax')),
        restricted_chart=bool(cfg.get('restricted_chart')),
        restricted_periodic72=bool(cfg.get('restricted_periodic72')))

def canonical_sector(row):
    """Physical momentum/point irrep; TR phase is not a sector label."""
    cfg=read(Path(row['run_dir'])/'config.json')
    p=cfg.get('projection')
    if not p or p.get('q') is None:return ('raw',)
    q=tuple(float(x) for x in np.round(np.mod(p['q'],1.),10)%1)
    return q,p['point']

def model_group(row,ans):
    # CSV text from different independent routes may format 4, 4.0 etc.
    keys=[]
    for k in MODEL:
        v=row.get(k)
        keys.append(v if k=='backflow' else (number(v) if number(v) is not None else v))
    return ans,tuple(keys)

def row_energy_error(r):
    for k in ('chain_error_per_site','E_per_site_error','block_error_per_site'):
        v=number(r.get(k))
        if v is not None and v>=0:return v
    return None

def select_candidate_rows(rr,top,include_seeds,include_raw=False,within_sigma=None,
                          within_gap=None,order_window=None,sector_winners=False,sector_key=None):
    """Select prior observed candidates, not bounds on unseen sectors."""
    byseed={};bysector={};allrows=rr
    def energy(r):return float(r['E_per_site'])
    def skey(r):
        if sector_key is not None:return sector_key(r)
        return r.get('sector_id') or r.get('sector') or 'raw'
    for r in rr:
        s=r.get('seed') or r.get('branch')
        if s not in byseed or energy(r)<energy(byseed[s]):byseed[s]=r
        key=(s,skey(r))
        if key not in bysector or energy(r)<energy(bysector[key]):bysector[key]=r
    rr=sorted(bysector.values(),key=energy);wanted={}
    def use(r,why):wanted.setdefault(r['run_dir'],(r,[]))[1].append(why)
    for r in rr[:top]:use(r,'lowest_seed_sector')
    if rr:
        best=rr[0];best_err=row_energy_error(best)
        for r in rr:
            gap=energy(r)-energy(best);err=row_energy_error(r)
            if within_gap is not None and gap<=within_gap:use(r,'within_energy_gap')
            if within_sigma is not None and best_err is not None and err is not None:
                if gap<=within_sigma*np.hypot(best_err,err):use(r,'within_combined_SE')
    if include_raw:
        raws=[r for r in rr if (r.get('level') or r.get('stage') or '').lower()=='raw']
        if raws:use(min(raws,key=energy),'lowest_raw')
    for name in include_seeds:
        if name in byseed:use(byseed[name],'preset_'+name)
    for name,k in [('LC','competition_LC_opposite_intertriangle_qmax'),('CO','competition_CO_full_intertriangle_qmax')]:
        usable=[r for r in rr if number(r.get(k)) is not None]
        if usable:use(max(usable,key=lambda r:number(r[k])),'strongest_'+name)
        if order_window is not None:
            # Select a competitive low-energy checkpoint with substantial
            # ACTUAL order, not merely a seed named after this order. Keep
            # distinct intermediate/cross-V states if their orders differ.
            valid=[r for r in allrows if number(r.get(k)) is not None]
            if valid:
                mx=max(number(r[k]) for r in valid)
                if mx>0:
                    family=[r for r in valid if number(r[k])>=order_window*mx]
                    use(min(family,key=energy),'lowest_high_'+name)
    if sector_winners:
        seen=set()
        for r in rr:
            sec=skey(r)
            if sec not in seen:
                use(r,'lowest_observed_physical_sector');seen.add(sec)
    # A selected refinement candidate is a PAIR, not a noisy winner.
    # Preserve the actual immutable parent and update even if the usual
    # same-seed/same-sector deduplication keeps only one.
    selected_pairs={r.get('refinement_pair_id') for r,_ in wanted.values() if r.get('refinement_pair_id')}
    for r in allrows:
        if r.get('refinement_pair_id') in selected_pairs:
            use(r,'retained_refinement_pair_'+str(r.get('refinement_role','member')))
    return list(wanted.values())

def make_plan(a):
    rows=[]
    for s in a.csv:
        path=Path(s).resolve()
        if path.is_dir():
            candidates=(path/'scan'/'correlation_scan.csv',path/'continuation_scan.csv',path/'correlation_scan.csv')
            path=next((x for x in candidates if x.is_file()),candidates[0])
        with path.open() as f:
            for row in csv.DictReader(f):
                if number(row.get('E_per_site')) is None:continue
                level=(row.get('level') or row.get('stage') or '').lower()
                if level=='raw' and not a.include_raw:continue
                if level not in ('raw','vap','pav','sector_vap','time_reversal','release','cross_v_continuation'):continue
                if a.V and not any(abs(float(row['V'])-v)<1e-9 for v in a.V):continue
                rows.append(row)
    groups=defaultdict(list)
    # Preserve ordering and group identity for an ordinary pre-upgrade
    # frozen plan; normalize numeric CSV fields only for the new selectors
    # or merging a cross-V route.
    new_selection=(any(getattr(a,k,None) is not None for k in ('within_sigma','within_gap','order_window'))
        or getattr(a,'sector_winners',False)
        or any((r.get('level') or r.get('stage') or '').lower()=='cross_v_continuation' for r in rows))
    for row in rows:
        ans=row.get('ansatz')
        if not ans:ans=read(Path(row['run_dir'])/'config.json').get('ansatz')
        group=model_group(row,ans) if new_selection else (ans,)+tuple(row.get(k) for k in MODEL)
        groups[group].append(row)
    chosen=[]
    for _,rr in sorted(groups.items(),key=lambda x:repr(x[0])):
        use_canonical=(getattr(a,'sector_winners',False) or
            any((r.get('level') or r.get('stage') or '').lower()=='cross_v_continuation' for r in rr))
        keys={r['run_dir']:canonical_sector(r) for r in rr} if use_canonical else {}
        keyfunc=(lambda r:keys[r['run_dir']]) if use_canonical else None
        selected=select_candidate_rows(rr,a.top,a.include_seeds,a.include_raw,
            getattr(a,'within_sigma',None),getattr(a,'within_gap',None),getattr(a,'order_window',None),
            getattr(a,'sector_winners',False),keyfunc)
        for r,why in selected:
            item=dict(source(r),reason=why)
            if r.get('refinement_pair_id'):
                item.update(refinement_pair_id=r['refinement_pair_id'],refinement_role=r.get('refinement_role'))
            chosen.append(item)
    if not chosen:raise ValueError('No completed candidates matching the requested V')
    for i,r in enumerate(chosen):r['index']=i
    p=Path(a.plan).resolve();p.parent.mkdir(parents=True,exist_ok=True)
    obj=dict(format='frozen_vmc_remeasurement_v1',candidates=chosen)
    if p.exists() and read(p)!=obj:raise ValueError('Frozen plan already exists with different states; choose another file')
    runner.write_json(p,obj)
    list_plan(p)

def list_plan(path):
    for r in read(path)['candidates']:
        m=r['model'];p=r['projection'] or {}
        print(f"{r['index']}\t{r['ansatz']}\tNs={m['Ns']} V={m['V']}\t{r['seed']}\t{p.get('q')} {p.get('point')} TR={p.get('time_reversal')}\t{r['prior_E_per_site']:.9f}\t{','.join(r['reason'])}")

def prepare(candidate,threads):
    run=Path(candidate['run_dir']);cfg=read(run/'config.json');summary=read(run/'summary.json')
    actual=source(dict(run_dir=str(run),V=candidate['model']['V'],E_per_site=candidate['prior_E_per_site'],
                       parameter_sha256=candidate['parameter_sha256']))
    for key in ('ansatz','seed','model','projection','parameter_sha256','restricted_chart','restricted_periodic72'):
        if actual[key]!=candidate[key]:raise ValueError('Frozen candidate identity changed: '+key)
    theta=np.load(run/'final_params.npz',allow_pickle=False)['theta']
    if candidate['ansatz']=='pfaffian':
        t,theta,cfg,_=vap.read_start(run,threads)
    elif candidate['ansatz']=='slater':
        g,nf=runner.geometry(cfg);t=runner.make_trial(g,nf,dict(cfg,trial_kind='slater_fullspace',kernel_backend='numba'))
        t.pf_threads=threads;t.slater_shells=cfg['jastrow_shells']
        if theta.shape!=(t.nparam,):raise ValueError('Expected expanded Slater orbitals')
    else:raise ValueError('Unknown ansatz')
    p=candidate['projection']
    sec=projectors(t.g,'off' if not p or p['q'] is None else momentum_label(t.g,p['q']),
                   'none' if not p else p['point'],False if not p else p['time_reversal'],0. if not p else p['phase'])
    if p and sec.description()!=p:
        # JSON q floats are from the original projector; numerical rounding
        # may differ at 1 ulp when converting back to rational labels.
        if p.keys()!=sec.description().keys() or not np.allclose(p['q'],sec.q,atol=1e-12) or any(p[k]!=sec.description()[k] for k in p if k!='q'):
            raise ValueError('Saved physical projector cannot be reproduced')
    physical=sec.description()
    if candidate['restricted_periodic72']:
        from fullpf_periodic_projection import periodic_trial,restrict,quotient
        chart=periodic_trial(t,cfg);restrict(t,chart,theta);sec=quotient(chart,sec)
    if candidate['restricted_chart']:
        from slater_periodic_chart import Chart
        chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']);chart.restrict(theta);sec=chart.quotient(sec)
    return t,theta,sec,physical

def run(a):
    plan=read(a.plan)
    if a.max_chunks<0:raise ValueError('Negative chunk limit')
    if not 0<=a.index<len(plan['candidates']):raise ValueError('Candidate index outside frozen roster')
    c=plan['candidates'][a.index]
    dest=Path(a.output).resolve()/f'candidate_{a.index:04d}';dest.mkdir(parents=True,exist_ok=True)
    # Slurm retries must not write the same atomic checkpoint concurrently.
    # Keep the lock across every chunk, and let process exit release it.
    with (dest/'.run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise RuntimeError(f'Candidate {a.index} already running in this output') from exc
        return _run_candidate(a,c,dest)

def interaction_counts(x):
    """Exact diagonal operator dH/dV = sum_triangle sum_{i<j} n_i n_j.
    The model numbers each triangle's three adjacent sites consecutively.
    With sorted occupied sites each pair lies at distance one or two in
    the occupied list. No additional coherent image evaluation is needed.
    """
    tri=np.sort(np.asarray(x,dtype=np.int64),axis=1)//3
    return ((tri[:,1:]==tri[:,:-1]).sum(axis=1)+(tri[:,2:]==tri[:,:-2]).sum(axis=1)).astype(np.int32)


def _run_candidate(a,c,dest):
    t,theta,sec,physical=prepare(c,a.threads);V=c['model']['V']
    seed=int.from_bytes(hashlib.sha256(f'{a.rng_seed}:{c["parameter_sha256"]}:{c["projection"]}:{a.index}'.encode()).digest()[:4],'little')
    balance=a.balanced_probability if a.balanced_probability is not None else (.4 if c['ansatz']=='pfaffian' else 0.)
    if not 0<=balance<1-a.global_probability:raise ValueError('Invalid proposal probabilities')
    if min(a.chains,a.micro,a.threads,a.thin,a.correction_span,a.samples,a.chunk_samples)<1 or min(a.burn,a.raw_burn)<0:
        raise ValueError('Invalid sampling settings')
    if a.samples%a.chains or a.chunk_samples%a.chains or a.samples<4*a.chains or a.chunk_samples<a.chains:
        raise ValueError('Samples/chunks must contain complete chain frames')
    if c['ansatz']=='pfaffian':
        from fullpf_projected_sampler import ProjectedSampler
        t.global_probability=a.global_probability;t.balanced_probability=balance
        chain=ProjectedSampler(t,sec,seed,a.chains,a.micro,False,a.global_probability,balance,a.raw_burn,a.correction_span)
    else:
        from slater_projected import SlaterSampler
        chain=SlaterSampler(t,sec,seed,a.chains,a.micro,a.global_probability,a.correction_span,a.raw_burn,balance)
    cfg=dict(candidate=c,samples=a.samples,chunk_samples=a.chunk_samples,chains=a.chains,micro=a.micro,
      seed=seed,thin=a.thin,burn=a.burn,raw_burn=a.raw_burn,global_probability=a.global_probability,
      balanced_probability=balance,correction_span=a.correction_span,threads=a.threads,
      physical_projection=physical,computed_images=len(sec.coeff),method='independent_exact_energy')
    with_v_slope=bool(getattr(a,'with_v_slope',False))
    if with_v_slope:cfg['with_v_slope']=True
    ident=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    if (dest/'config.json').exists() and read(dest/'config.json').get('identity')!=ident:
        raise ValueError('Remeasurement settings/source changed; use a new output')
    runner.write_json(dest/'config.json',dict(cfg,identity=ident))
    cp=dest/'checkpoint.npz';values=np.empty(0,complex);counts=np.empty(0,np.int32);elapsed=0.
    if cp.exists():
        with np.load(cp,allow_pickle=False) as z:
            if z['identity'].item()!=ident:raise ValueError('Invalid resume identity')
            values=z['values'];chain.occ=z['occ'];elapsed=float(z['elapsed'])
            if with_v_slope:
                counts=z['interaction_counts']
                if len(counts)!=len(values) or np.any(counts<0) or np.any(counts>t.nf):raise ValueError('Invalid saved interaction counts')
            if (len(values)%a.chains or len(values)>a.samples or not np.isfinite(values).all()
                    or chain.occ.shape!=(a.chains,t.nf) or np.any(chain.occ<0) or np.any(chain.occ>=t.g.Ns)
                    or np.any(np.diff(chain.occ,axis=1)<=0)):
                raise ValueError('Invalid saved chain frames or configurations')
            chain.rng.bit_generator.state=json.loads(z['rng'].item())
    chunks_done=0
    while len(values)<a.samples:
        count=min(a.chunk_samples,a.samples-len(values));st=perf_counter()
        x,logs,_=chain.draw(theta,count,a.burn if not len(values) else 0,a.thin)
        if c['ansatz']=='pfaffian':
            el,_=vap.validation_values(t,theta,sec,V,x,logs,a.batch,0,seed)
        else:
            from slater_projected import evaluate
            pool=ProjectedPool(sec,x,logs);el=evaluate(t,theta,sec,pool.occ,pool.logs,V)[0][pool.index]
        values=np.concatenate([values,el]);elapsed+=perf_counter()-st
        extra={}
        if with_v_slope:
            counts=np.concatenate([counts,interaction_counts(x)]);extra['interaction_counts']=counts
        vap.save_npz(cp,identity=ident,values=values,occ=chain.occ,
                     rng=json.dumps(chain.rng.bit_generator.state),elapsed=elapsed,**extra)
        progress=energy_diagnostics(values,a.chains) if len(values)>=4*a.chains else {}
        if 'energy_chain_error' in progress:progress['chain_error_per_site']=progress['energy_chain_error']/t.g.Ns
        runner.write_json(dest/'progress.json',dict(samples_completed=len(values),samples_requested=a.samples,
                          E_per_site=float(values.mean().real/t.g.Ns),elapsed_seconds=elapsed,
                          partial=(len(values)<a.samples),**progress))
        print(f"[remeasure] {a.index} {c['seed']} V={V} {len(values)}/{a.samples} E/N={values.mean().real/t.g.Ns:.9f}",flush=True)
        chunks_done+=1
        if a.max_chunks and chunks_done>=a.max_chunks and len(values)<a.samples:
            print('[paused] Complete checkpoint saved; rerun the identical command to resume.',flush=True);return
    d=energy_diagnostics(values,a.chains);mean=values.mean()
    result=dict(cfg,E_per_site=float(mean.real/t.g.Ns),E_imag_per_site=float(mean.imag/t.g.Ns),
        E_per_site_error=d['energy_chain_error']/t.g.Ns,block_error_per_site=block_error(values,a.chains)/t.g.Ns,
        variance_per_site=float(np.mean(abs(values-mean.real)**2)/t.g.Ns),elapsed_seconds=elapsed,**d)
    if with_v_slope:
        sd=energy_diagnostics(counts.astype(complex),a.chains)
        result.update(dE_dV_per_site=float(counts.mean()/t.g.Ns),dE_dV_error_per_site=sd['energy_chain_error']/t.g.Ns,
                      slope_ess=sd.get('energy_ess_estimate'),slope_rhat=sd.get('energy_split_rhat'))
    runner.write_json(dest/'summary.json',result)

def orders(a):
    """Independently remeasure LC/CO/CDW, never optimize or measure pairing."""
    plan=read(a.plan)
    if not 0<=a.index<len(plan['candidates']):raise ValueError('Candidate index outside frozen roster')
    if not a.tag or not a.tag.replace('-','').replace('_','').isalnum():
        raise ValueError('Order tag must contain only letters, numbers, hyphens, underscores')
    if min(a.chains,a.threads,a.micro,a.thin,a.correction_span,a.batch)<1 or a.chains<4 or a.samples<4*a.chains or a.samples%a.chains or min(a.burn,a.raw_burn)<0:
        raise ValueError('Order measurement needs complete chain frames, at least four chains and four frames')
    if not 0<=a.global_probability<1:
        raise ValueError('Invalid global probability')
    c=plan['candidates'][a.index]
    dest=Path(a.output).resolve()/f'candidate_{a.index:04d}'/f'orders_{a.tag}'
    from vmc_run_lock import writer_lock
    with writer_lock(dest,'orders'):
        return _orders_candidate(a,c,dest)

def _orders_candidate(a,c,dest):
    t,theta,sec,physical=prepare(c,a.threads);V=c['model']['V']
    balance=a.balanced_probability if a.balanced_probability is not None else (.4 if c['ansatz']=='pfaffian' else 0.)
    if not 0<=balance<1-a.global_probability:raise ValueError('Invalid proposal probabilities')
    seed=int.from_bytes(hashlib.sha256(f'orders:{a.rng_seed}:{c["parameter_sha256"]}:{c["projection"]}:{a.index}'.encode()).digest()[:4],'little')
    cfg=dict(candidate=c,samples=a.samples,chains=a.chains,threads=a.threads,micro=a.micro,thin=a.thin,
        burn=a.burn,raw_burn=a.raw_burn,seed=seed,global_probability=a.global_probability,
        balanced_probability=balance,correction_span=a.correction_span,correlation_engine=a.correlation_engine,
        physical_projection=physical,computed_images=len(sec.coeff),measure_energy=a.energy,
        method='independent_exact_LC_CO_CDW_only')
    if a.competition_only:cfg['competition_only']=True
    ident=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    conf=dest/'config.json';done=dest/'summary.json'
    if conf.exists() and read(conf).get('identity')!=ident:
        raise ValueError('Order settings/source changed; choose another --tag or --output')
    if done.exists():
        r=read(done)
        if r.get('identity')!=ident or r.get('source_theta_sha256')!=c['parameter_sha256']:
            raise ValueError('Stale completed order measurement')
        print(f'Candidate {a.index} order measurement already complete',flush=True)
        return r
    runner.write_json(conf,dict(cfg,identity=ident))
    if c['ansatz']=='pfaffian':
        from fullpf_projected_sampler import ProjectedSampler
        t.global_probability=a.global_probability;t.balanced_probability=balance
        chain=ProjectedSampler(t,sec,seed,a.chains,a.micro,False,a.global_probability,balance,a.raw_burn,a.correction_span)
    else:
        from slater_projected import SlaterSampler
        chain=SlaterSampler(t,sec,seed,a.chains,a.micro,a.global_probability,a.correction_span,a.raw_burn,balance)
    start=perf_counter();x,logs,stats=chain.draw(theta,a.samples,a.burn,a.thin);sampled=perf_counter()
    subgroup=None
    if physical['q'] is None:
        source_cfg=read(Path(c['run_dir'])/'config.json')
        if c['restricted_periodic72']:
            from fullpf_periodic_projection import periodic_trial,supercell_maps
            subgroup=supercell_maps(periodic_trial(t,source_cfg))
        if c['restricted_chart']:
            from slater_periodic_chart import Chart
            subgroup=Chart(t,source_cfg['L1'],source_cfg['L2'],source_cfg['bloch_counts']).maps
    if c['ansatz']=='pfaffian':
        from fullpf_projected_correlations import measure_correlations
        obs=measure_correlations(t,theta,x,logs,sec,dest,a.chains,probes=0,seed=seed+1,subgroup=subgroup,competition_only=a.competition_only)
    else:
        from slater_correlations import measure
        obs=measure(t,theta,x,logs,sec,dest,a.chains,a.correlation_engine,subgroup=subgroup,competition_only=a.competition_only)
    extra={}
    if a.energy:
        if c['ansatz']=='pfaffian':
            local,_=vap.validation_values(t,theta,sec,V,x,logs,a.batch,0,seed+2)
        else:
            from slater_projected import evaluate
            pool=ProjectedPool(sec,x,logs);local=evaluate(t,theta,sec,pool.occ,pool.logs,V)[0][pool.index]
        d=energy_diagnostics(local,a.chains)
        extra=dict(E_per_site=float(local.mean().real/t.g.Ns),E_per_site_error=d['energy_chain_error']/t.g.Ns,
                   E_per_site_imag=float(local.mean().imag/t.g.Ns),**d)
    result=dict(cfg,**obs,**extra,identity=ident,source_theta_sha256=c['parameter_sha256'],
        sampling_seconds=sampled-start,total_seconds=perf_counter()-start,sampler=stats)
    runner.write_json(done,result)
    print(f'Candidate {a.index} {c["seed"]} order measurement complete: {a.samples} samples',flush=True)
    return result

def collect_orders(a):
    if not a.tag or not a.tag.replace('-','').replace('_','').isalnum():raise ValueError('Invalid order tag')
    root=Path(a.output).resolve();rows=[]
    for path in sorted(root.glob(f'candidate_*/orders_{a.tag}/summary.json')):
        r=read(path);c=r['candidate'];conf=read(path.parent/'config.json')
        if r.get('identity')!=conf.get('identity') or r.get('source_theta_sha256')!=c['parameter_sha256']:
            raise ValueError(f'Stale order summary: {path}')
        e=read(path.parent.parent/'summary.json') if (path.parent.parent/'summary.json').exists() else None
        if e and e.get('candidate')==c:
            energy,err,provenance=e['E_per_site'],e['E_per_site_error'],'independent_energy_remeasurement'
        elif 'E_per_site' in r:
            energy,err,provenance=r['E_per_site'],r['E_per_site_error'],'order_measurement_pool'
        else:energy,err,provenance=c['prior_E_per_site'],c['prior_error_per_site'],'source_checkpoint'
        row=dict(**c['model'],ansatz=c['ansatz'],seed=c['seed'],index=c['index'],source=c['run_dir'],
            projection=str(c['projection']),level='raw' if c['projection'] is None else 'sector_vap',
            run_dir=c['run_dir'],final_parameter_sha256=c['parameter_sha256'],
            E_per_site=energy,E_per_site_error=err,chain_error_per_site=err,energy_provenance=provenance,
            order_samples=r['samples'],order_micro=r['micro'],order_thin=r['thin'],order_correction_span=r['correction_span'])
        row.update({k:v for k,v in r.items() if k.startswith('competition_')})
        rows.append(row)
    if rows:runner.write_csv(root/f'remeasured_orders_{a.tag}.csv',rows)
    print(f'{len(rows)} measured order candidates',flush=True)
    return rows

def collect(a):
    root=Path(a.output).resolve();rows=[]
    for f in sorted(root.glob('candidate_*/summary.json')):
        d=read(f);c=d.pop('candidate')
        rows.append(dict(**c['model'],ansatz=c['ansatz'],seed=c['seed'],index=c['index'],
            projection=str(c['projection']),source=c['run_dir'],prior_E_per_site=c['prior_E_per_site'],
            E_per_site=d['E_per_site'],E_per_site_error=d['E_per_site_error'],
            samples=d['samples'],dE_dV_per_site=d.get('dE_dV_per_site'),dE_dV_error_per_site=d.get('dE_dV_error_per_site'),energy_ess_estimate=d.get('energy_ess_estimate'),energy_split_rhat=d.get('energy_split_rhat')))
    write=[]
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in MODEL)].append(r)
    for _,rr in sorted(groups.items(),key=lambda x:repr(x[0])):
        rr.sort(key=lambda r:r['E_per_site']);winner=rr[0]
        for r in rr:
            diff=r['E_per_site']-winner['E_per_site'];err=np.hypot(r['E_per_site_error'],winner['E_per_site_error']) if r is not winner else 0.
            write.append(dict(r,delta_E_per_site=diff,combined_error_per_site=err,
                             gap_in_combined_SE=diff/err if err else None))
    if write:runner.write_csv(root/'remeasured_energies.csv',write)
    print(f'{len(write)} measured candidates')

def frozen_v(a):
    """Energy at new V for the same frozen source and exact sampled pool.
    Propagate E-count covariance using the per-frame local energies rather
    than independently adding errors from two averages.
    """
    root=Path(a.output).resolve();rows=[]
    if not all(np.isfinite(a.V_values)):raise ValueError('Nonfinite V')
    for f in sorted(root.glob('candidate_*/summary.json')):
        d=read(f)
        if not d.get('with_v_slope'):continue
        c=d['candidate'];cfg=read(f.parent/'config.json')
        with np.load(f.parent/'checkpoint.npz',allow_pickle=False) as z:
            if z['identity'].item()!=cfg['identity']:raise ValueError('Frozen sample identity mismatch')
            el=z['values'];n=z['interaction_counts']
        if len(el)!=d['samples'] or len(n)!=len(el) or not np.isfinite(el).all() or not np.isfinite(n).all():
            raise ValueError('Incomplete frozen sample pool')
        V=c['model']['V'];Ns=c['model']['Ns'];ch=d['chains']
        for new in a.V_values:
            sample=el+(new-V)*n;diag=energy_diagnostics(sample,ch)
            rows.append(dict(**dict(c['model'],V=new),source_V=V,seed=c['seed'],ansatz=c['ansatz'],
                index=c['index'],projection=json.dumps(c['projection']),source=c['run_dir'],
                parameter_sha256=c['parameter_sha256'],samples=len(el),
                frozen_E_per_site=float(sample.mean().real/Ns),
                frozen_E_per_site_error=diag['energy_chain_error']/Ns,
                dE_dV_per_site=d['dE_dV_per_site'],dE_dV_error_per_site=d['dE_dV_error_per_site'],
                frozen_energy_ess=diag.get('energy_ess_estimate'),frozen_energy_rhat=diag.get('energy_split_rhat')))
    if not rows:raise ValueError('No complete candidates measured with --with-v-slope')
    groups=defaultdict(list)
    for x in rows:groups[tuple(x[k] for k in MODEL)].append(x)
    ordered=[]
    for _,rr in sorted(groups.items(),key=lambda x:repr(x[0])):
        rr.sort(key=lambda x:x['frozen_E_per_site']);best=rr[0]
        for x in rr:
            gap=x['frozen_E_per_site']-best['frozen_E_per_site']
            err=float(np.hypot(x['frozen_E_per_site_error'],best['frozen_E_per_site_error'])) if x is not best else 0.
            ordered.append(dict(x,frozen_gap_per_site=gap,frozen_gap_combined_error=err,
                                frozen_gap_in_SE=gap/err if err else None))
    runner.write_csv(root/'frozen_V_energies.csv',ordered)
    print(f'{len(ordered)} frozen-state target-V energies; not reoptimized energies',flush=True)
    return ordered

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('plan');q.add_argument('--csv',nargs='+',required=True);q.add_argument('--plan',type=Path,required=True)
    q.add_argument('--top',type=int,default=3);q.add_argument('--include-seeds',nargs='*',default=['lc_opposite','ps_co_even'])
    q.add_argument('--V',nargs='+',type=float);q.add_argument('--include-raw',action='store_true')
    q.add_argument('--within-sigma',type=float,help='Also include observed seed/sector states within this many combined standard errors of the lowest')
    q.add_argument('--within-gap',type=float,help='Also include observed seed/sector states within this energy/site gap')
    q.add_argument('--order-window',type=float,help='Also include lowest-energy checkpoint with each order at least this fraction of maximum observed')
    q.add_argument('--sector-winners',action='store_true',help='Also include each measured physical Q/irrep winner (may be many)')
    q=sub.add_parser('list');q.add_argument('--plan',type=Path,required=True)
    q=sub.add_parser('run');q.add_argument('--plan',type=Path,required=True);q.add_argument('--index',type=int,required=True)
    q.add_argument('--output',type=Path,required=True);q.add_argument('--samples',type=int,default=262144)
    q.add_argument('--chunk-samples',type=int,default=8192);q.add_argument('--chains',type=int,default=32)
    q.add_argument('--threads',type=int,default=3);q.add_argument('--micro',type=int,default=124)
    q.add_argument('--thin',type=int,default=2);q.add_argument('--burn',type=int,default=96);q.add_argument('--raw-burn',type=int,default=64)
    q.add_argument('--global-probability',type=float,default=.01);q.add_argument('--balanced-probability',type=float)
    q.add_argument('--correction-span',type=int,default=1);q.add_argument('--rng-seed',type=int,default=921033)
    q.add_argument('--with-v-slope',action='store_true',help='Save exact per-sample interaction counts for cheap frozen cross-V energies')
    q.add_argument('--batch',type=int,default=64);q.add_argument('--max-chunks',type=int,default=0,help='Pause after this many chunks; 0 runs all remaining')
    q=sub.add_parser('collect');q.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('frozen-v');q.add_argument('--output',type=Path,required=True);q.add_argument('--V-values',nargs='+',type=float,required=True)
    q=sub.add_parser('orders');q.add_argument('--plan',type=Path,required=True);q.add_argument('--index',type=int,required=True)
    q.add_argument('--output',type=Path,required=True);q.add_argument('--tag',default='default')
    q.add_argument('--samples',type=int,default=16384);q.add_argument('--chains',type=int,default=32)
    q.add_argument('--threads',type=int,default=3);q.add_argument('--micro',type=int,default=248)
    q.add_argument('--thin',type=int,default=2);q.add_argument('--burn',type=int,default=96);q.add_argument('--raw-burn',type=int,default=64)
    q.add_argument('--global-probability',type=float,default=.01);q.add_argument('--balanced-probability',type=float)
    q.add_argument('--correction-span',type=int,default=2);q.add_argument('--rng-seed',type=int,default=813029)
    q.add_argument('--correlation-engine',choices=('auto','native','direct','embedding'),default='auto')
    q.add_argument('--competition-only',action='store_true',help='Fast exact LC and diagonal CO/CDW; skip other orbital/bond maps')
    q.add_argument('--energy',action='store_true');q.add_argument('--batch',type=int,default=64)
    q=sub.add_parser('collect-orders');q.add_argument('--output',type=Path,required=True);q.add_argument('--tag',default='default')
    a=p.parse_args(argv)
    if a.command=='plan':
        if a.top<0 or any(v is not None and (not np.isfinite(v) or v<0) for v in (a.within_sigma,a.within_gap)) or (
                a.order_window is not None and not 0<a.order_window<=1):
            p.error('Invalid candidate selection thresholds')
        make_plan(a)
    elif a.command=='list':list_plan(a.plan)
    elif a.command=='run':run(a)
    elif a.command=='orders':orders(a)
    elif a.command=='collect-orders':collect_orders(a)
    elif a.command=='frozen-v':frozen_v(a)
    else:collect(a)
if __name__=='__main__':main()
