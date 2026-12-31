#!/usr/bin/env python3
"""Experimental frozen energy control variate with exact projected sampling.

Choose a commuting partial projector Q (P Q=P) on an independent pilot.
Evaluate centered (H-Eref)Qpsi/Ppsi on every projected configuration and
compute the exact full-P local energy on a uniform random subset *within
each independent chain*. Add the Horvitz-Thompson correction 1/f.
Conditional on the complete Markov pool and the fixed Q, the estimated
energy mean equals the full-image local-energy mean in expectation over
the independent correction draw. No changes to optimization or sampling
target. Default production remeasurement remains complete exact H.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import read,prepare,interaction_counts
from fullpf_projected import ProjectedPool
from fullpf_symmetry import projectors
from fullpf_sector_search import momentum_label
from fullpf_stats import energy_diagnostics
from unrestricted_ansatz import block_error
from vmc_run_lock import writer_lock
from vmc_commuted_energy import subgroup_pilot,subgroup_projectors,commuted_from_images,commuted_energy
import run_unrestricted_vmc as runner
import run_fullpf_vap as vap

def setup(c,threads):
    t,theta,sec,physical=prepare(c,threads)
    if physical is None or physical.get('q') is None:raise ValueError('Commuted CV requires a projected frozen state')
    P=projectors(t.g,momentum_label(t.g,physical['q']),physical['point'],physical['time_reversal'],physical['phase'])
    chart=None;cfg=read(Path(c['run_dir'])/'config.json')
    if c.get('restricted_chart'):
        from slater_periodic_chart import Chart
        chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts'])
    elif c.get('restricted_periodic72'):
        from fullpf_periodic_projection import periodic_trial
        chart=periodic_trial(t,cfg)
    return t,theta,sec,P,chart

def sampler(t,sec,a,seed,balance):
    if t.ansatz=='slater':
        from slater_projected import SlaterSampler
        return SlaterSampler(t,sec,seed,a.chains,a.micro,a.global_probability,a.correction_span,a.raw_burn,balance)
    from fullpf_projected_sampler import ProjectedSampler
    return ProjectedSampler(t,sec,seed,a.chains,a.micro,False,a.global_probability,balance,a.raw_burn,a.correction_span)

def full_local(t,theta,sec,occ,logs,V,batch):
    if t.ansatz=='slater':
        from slater_projected import evaluate
        return evaluate(t,theta,sec,occ,logs,V)[0]
    from fullpf_projected import evaluate
    return evaluate(t,theta,sec,occ,logs,V,batch=batch)[0]

def image_full(t,theta,sec,occ,V,batch):
    if t.ansatz=='slater':
        from slater_projected import image_energy_logs
        return image_energy_logs(t.prepare(theta),sec,occ,V)
    from fullpf_projected import image_energy_logs
    return image_energy_logs(t.prepare(theta),sec,occ,V,batch)

def keys(q):
    return [(m.tobytes(),bool(sg)) for m,sg in zip(q.forward,getattr(q,'gauge_mask',np.zeros(len(q.coeff),bool)))]

def partial_leakage(t,theta,sec,pool,q):
    """Absolute Q/P amplitude leakage; reuse existing full-P image logs."""
    from fullpf_projected_sampler import coherent_logs
    lookup={k:i for i,k in enumerate(keys(sec))};tags=keys(q)
    if all(k in lookup for k in tags):ell=pool.logs[:,[lookup[k] for k in tags]]
    elif t.ansatz=='slater':
        from slater_projected import image_logs
        ell=image_logs(t.prepare(theta),q,pool.occ)
    else:
        from fullpf_projected_sampler import image_logs
        ell=image_logs(t.prepare(theta),q,pool.occ)
    leak=np.abs(np.exp(coherent_logs(ell,q)-coherent_logs(pool.logs,sec))-1.)
    if not np.isfinite(leak).all():raise FloatingPointError('Invalid partial amplitude leakage')
    return leak

def strata_partition(feature,strata):
    return np.array_split(np.argsort(feature,kind='stable'),strata)

def stratum_variances(residual,leak,strata):
    """Independent pilot variance across leakage quantiles within each
    chain. The pooled floor prevents tiny/noisy strata from losing support."""
    if residual.shape!=leak.shape or residual.ndim!=2 or residual.shape[0]<2*strata:return None
    rows=[]
    for j in range(residual.shape[1]):
        parts=strata_partition(leak[:,j],strata)
        rows.append([float(np.var(residual[ix,j],ddof=1)) for ix in parts])
    v=np.mean(rows,axis=0)
    if not np.isfinite(v).all() or np.any(v<0):return None
    return np.maximum(v,.1*float(v.mean())).tolist()

def stratum_allocation(counts,variances,total):
    """Integer Neyman-style allocation minimizing conditional variance.
    Every nonempty stratum has at least one uniformly chosen frame."""
    counts=np.asarray(counts,int);variances=np.asarray(variances,float)
    if len(counts)!=len(variances) or min(counts)<1 or total<len(counts) or total>sum(counts) or not np.isfinite(variances).all() or np.any(variances<0):
        raise ValueError('Invalid stratified correction budget')
    m=np.ones(len(counts),int)
    while int(m.sum())<total:
        gain=np.where(m<counts,counts**2*variances/(m*(m+1)),-np.inf)
        m[np.argmax(gain)]+=1
    return m

def choose_stratified_frames(frames,chains,fraction,leak,variances,rng):
    """A deterministic partition conditional on the complete cheap pool.
    Random uniform correction within each stratum; exact HT multipliers."""
    m=min(frames,max(1,int(round(frames*fraction))))
    strata=len(variances) if variances is not None else 1
    if strata<2 or m<strata or frames<strata or leak.shape!=(frames,chains):
        return choose_frames(frames,chains,fraction,rng),np.full((m,chains),frames/m)
    selections=np.empty((m,chains),int);weights=np.empty((m,chains),float)
    counts=np.array([len(ix) for ix in np.array_split(np.arange(frames),strata)])
    alloc=stratum_allocation(counts,variances,m)
    for j in range(chains):
        parts=strata_partition(leak[:,j],strata)
        selected=[];multipliers=[]
        for ix,k in zip(parts,alloc):
            sel=rng.choice(ix,int(k),replace=False)
            selected.extend(sel.tolist());multipliers.extend([len(ix)/k]*len(sel))
        order=np.argsort(selected);selections[:,j]=np.asarray(selected)[order];weights[:,j]=np.asarray(multipliers)[order]
    return selections,weights


def fraction_predictions(sample_cost,H_cost,image_fraction,relative_residual,fractions):
    """Independent-pilot heuristic; conditional HT mean is independent of
    this cost model. Costs exclude the one-time pilot."""
    out=[]
    for f in fractions:
        ratio=1.+(1./f-1.)*relative_residual
        gain=(sample_cost+H_cost)/(sample_cost+H_cost*(image_fraction+f))/ratio
        out.append(dict(correction_fraction=float(f),predicted_variance_ratio=float(ratio),predicted_efficiency_gain=float(gain)))
    return sorted(out,key=lambda r:r['predicted_efficiency_gain'],reverse=True)


def pilot(t,theta,sec,P,chart,a,c,seed,balance):
    V=c['model']['V'];Eref=float(c['prior_E_per_site']*t.g.Ns)
    if not np.isfinite(Eref):raise ValueError('Nonfinite frozen reference energy')
    pilot_wall,pilot_cpu=time.perf_counter(),time.process_time()
    ch=sampler(t,sec,a,seed,balance)
    st,ct=time.perf_counter(),time.process_time();x,logs,_=ch.draw(theta,a.pilot_samples,a.burn,a.thin);sample_seconds=time.perf_counter()-st;sample_cpu=time.process_time()-ct
    pool=ProjectedPool(sec,x,logs);st,ct=time.perf_counter(),time.process_time()
    ql,local=image_full(t,theta,sec,pool.occ,V,a.batch)
    full=commuted_from_images(t,theta,sec,pool.occ,pool.logs,V,Eref,sec,ql,local)
    H_seconds=time.perf_counter()-st;H_cpu=time.process_time()-ct
    variance=float(pool.weights@((full.real-pool.weights@full.real)**2))
    try:
        rank=subgroup_pilot(t,theta,P,sec,pool.occ,pool.logs,pool.weights,chart)
    except (ValueError,FloatingPointError,OverflowError,np.linalg.LinAlgError) as exc:
        return dict(Eref=Eref,pilot_seed=seed,pilot_samples=a.pilot_samples,pilot_total_seconds=time.perf_counter()-pilot_wall,
            pilot_total_cpu_seconds=time.process_time()-pilot_cpu,pilot_energy_per_site=float(pool.weights@full.real/t.g.Ns),
            pilot_energy_variance=variance,pilot_sampling_seconds=sample_seconds,pilot_full_H_seconds=H_seconds,
            full_images=len(sec.coeff),alternatives=[],selected=None,fallback_reason='Partial projector numerical guard: '+str(exc))
    lookup={k:i for i,k in enumerate(keys(sec))};reports=[]
    for row in rank:
        q=row['projector']
        if len(q.coeff)>=len(sec.coeff) or row['leakage']>a.max_leakage:continue
        tags=keys(q)
        try:
            if all(k in lookup for k in tags):
                ix=[lookup[k] for k in tags];cheap=commuted_from_images(t,theta,sec,pool.occ,pool.logs,V,Eref,q,ql[:,ix],local[:,ix])
            else:cheap=commuted_energy(t,theta,sec,pool.occ,pool.logs,V,Eref,q,a.batch)
        except (ValueError,FloatingPointError,OverflowError,np.linalg.LinAlgError):
            continue # no reduced Q if its finite estimator is unsafe
        d=full-cheap;mean_square=float(pool.weights@(d.real*d.real))
        # Auto mode uses measured process CPU costs and a conservative
        # residual second moment from independent chain means. Fixed mode
        # retains the original wall-time pilot for existing checkpoints.
        fraction=len(q.coeff)/len(sec.coeff)
        if getattr(a,'auto_correction_fraction',False):
            rc=(d.real[pool.index]**2).reshape(-1,a.chains).mean(0)
            upper=mean_square+2*float(rc.std(ddof=1)/np.sqrt(a.chains))
            frames=min(getattr(a,'chunk_samples',a.samples),a.samples)//a.chains
            fractions=sorted({f for f in (.125,.25,.5,a.correction_fraction) if round(f*frames)>=8})
            if not fractions:fractions=[a.correction_fraction]
            predictions=fraction_predictions(sample_cpu,H_cpu,fraction,upper/max(variance,1e-300),fractions)
            best_fraction=predictions[0]
            extra=dict(pilot_fraction_predictions=predictions,residual_second_moment_with_chain_margin=upper,pilot_cost_metric='process_CPU')
        else:
            best_fraction=fraction_predictions(sample_seconds,H_seconds,fraction,mean_square/max(variance,1e-300),[a.correction_fraction])[0]
            extra={}
        if getattr(a,'correction_strata',1)>1:
            try:
                leak=partial_leakage(t,theta,sec,pool,q)[pool.index].reshape(-1,a.chains)
                res=d.real[pool.index].reshape(-1,a.chains)
                extra['stratum_variances']=stratum_variances(res,leak,a.correction_strata)
            except (ValueError,FloatingPointError,OverflowError,np.linalg.LinAlgError):
                extra['stratum_variances']=None
        reports.append(dict(translation_indices=row['translation_indices'],subgroup_size=row['subgroup_size'],
            images=len(q.coeff),leakage=row['leakage'],mean_square_residual=mean_square,**best_fraction,**extra))
    best=max(reports,key=lambda r:r['predicted_efficiency_gain'],default=None)
    selected=best if best is not None and best['predicted_efficiency_gain']>=a.min_predicted_gain else None
    return dict(Eref=Eref,pilot_seed=seed,pilot_samples=a.pilot_samples,pilot_total_seconds=time.perf_counter()-pilot_wall,pilot_total_cpu_seconds=time.process_time()-pilot_cpu,pilot_energy_per_site=float(pool.weights@full.real/t.g.Ns),
        pilot_energy_variance=float(variance),pilot_sampling_seconds=sample_seconds,pilot_full_H_seconds=H_seconds,
        full_images=len(sec.coeff),pilot_sampling_cpu_seconds=sample_cpu,pilot_full_H_cpu_seconds=H_cpu,alternatives=reports,selected=selected,
        fallback_reason=None if selected else 'No reduced Q passes independent pilot efficiency/leakage threshold')

def corrected_frames(pool,cheap,exact,selected_frames,multipliers=None):
    """Apply HT correction on distinct chain-frame occurrences (not roots)."""
    if selected_frames.ndim!=2:raise ValueError('Need complete independent chain columns')
    m,ch=selected_frames.shape;frames=len(pool.index)//ch
    if not 1<=m<=frames or np.any(selected_frames<0) or np.any(selected_frames>=frames) or not np.all(np.diff(selected_frames,axis=0)>0):
        raise ValueError('Invalid independently chosen correction frames')
    index=pool.index.reshape(frames,ch)
    cc=np.arange(ch)[None,:]
    ids=index[selected_frames,cc];v=np.asarray(cheap)[index].copy()
    mult=frames/m if multipliers is None else np.asarray(multipliers)
    if multipliers is not None and (mult.shape!=selected_frames.shape or not np.isfinite(mult).all() or np.any(mult<1.)):
        raise ValueError('Invalid HT multipliers')
    correction=(np.asarray(exact)[ids]-np.asarray(cheap)[ids])*mult
    v[selected_frames,cc]+=correction
    return v.ravel(),ids

def choose_frames(frames,chains,fraction,rng):
    m=min(frames,max(1,int(round(frames*fraction))))
    out=np.empty((m,chains),np.int64)
    for i in range(chains):out[:,i]=np.sort(rng.choice(frames,m,replace=False))
    return out

def config_settings(a,c,physical,balance):
    out=dict(candidate=c,physical_projection=physical,samples=a.samples,chains=a.chains,
        chunk_samples=a.chunk_samples,micro=a.micro,thin=a.thin,burn=a.burn,raw_burn=a.raw_burn,
        global_probability=a.global_probability,balanced_probability=balance,correction_span=a.correction_span,
        rng_seed=a.rng_seed,threads=a.threads,batch=a.batch,pilot_samples=a.pilot_samples,
        correction_fraction=a.correction_fraction,max_leakage=a.max_leakage,min_predicted_gain=a.min_predicted_gain,
        with_v_slope=a.with_v_slope,method='commuted_cv_frozen_v1')
    if getattr(a,'auto_correction_fraction',False):out['auto_correction_fraction']=True
    if getattr(a,'correction_strata',1)>1:out['correction_strata']=a.correction_strata
    return out

def run(a,c,dest):
    t,theta,sec,P,chart=setup(c,a.threads);V=c['model']['V'];Ns=t.g.Ns
    balance=a.balanced_probability if a.balanced_probability is not None else (.4 if t.ansatz=='pfaffian' else 0.)
    if not 0<=balance<1-a.global_probability:raise ValueError('Invalid proposal probabilities')
    settings=config_settings(a,c,P.description(),balance)
    identity=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    cf=dest/'config.json';decision_file=dest/'pilot.json';cp=dest/'checkpoint.npz'
    if cf.exists() and read(cf).get('identity')!=identity:raise ValueError('CV settings changed; choose another output')
    runner.write_json(cf,dict(settings,identity=identity))
    seedbase=int.from_bytes(hashlib.sha256(f'CV:{a.rng_seed}:{c["parameter_sha256"]}:{a.index}'.encode()).digest()[:8],'little')
    # Different independent random streams used for pilot, Markov samples and
    # correction frames. Persist the latter two on each completed chunk.
    seedseq=np.random.SeedSequence(seedbase);seeds=seedseq.generate_state(3,dtype=np.uint64)
    if not decision_file.exists():
        decision=pilot(t,theta,sec,P,chart,a,c,int(seeds[0]),balance)
        runner.write_json(decision_file,dict(decision,identity=identity))
    else:
        decision=read(decision_file)
        if decision.get('identity')!=identity:raise ValueError('CV pilot identity mismatch')
    selected=decision['selected'];Q=None
    chosen_fraction=float(selected.get('correction_fraction',a.correction_fraction)) if selected else 1.
    if not 0<chosen_fraction<=1:raise ValueError('Saved pilot correction fraction is invalid')
    if selected is not None:
        rows=subgroup_projectors(t,P,chart)
        qrow=next((r for r in rows if r['translation_indices']==selected['translation_indices']),None)
        if qrow is None or qrow['images']!=selected['images']:raise ValueError('CV pilot projector no longer available')
        Q=qrow['projector']
    ch=sampler(t,sec,a,int(seeds[1]),balance);rng=np.random.default_rng(int(seeds[2]))
    vals=np.empty(0,complex);cheap_all=np.empty(0,complex);counts=np.empty(0,np.int32)
    elapsed=cpu_elapsed=sampling_seconds=eval_seconds=0.
    exact_roots=cheap_roots=correction_samples=numerical_fallback_chunks=stratified_chunks=0
    if cp.exists():
        with np.load(cp,allow_pickle=False) as z:
            if z['identity'].item()!=identity:raise ValueError('CV resume identity changed')
            vals=z['values'];cheap_all=z['cheap_values'];ch.occ=z['occ']
            ch.rng.bit_generator.state=json.loads(z['rng'].item());rng.bit_generator.state=json.loads(z['correction_rng'].item())
            elapsed,cpu_elapsed,sampling_seconds,eval_seconds=map(float,z['times'])
            work=list(map(int,z['work_counts']))
            exact_roots,cheap_roots,correction_samples=work[:3]
            numerical_fallback_chunks=work[3] if len(work)>3 else 0
            stratified_chunks=work[4] if len(work)>4 else 0
            if a.with_v_slope:counts=z['interaction_counts']
        if (len(vals)>a.samples or len(vals)%a.chains or len(cheap_all)!=len(vals) or
            not np.isfinite(vals).all() or not np.isfinite(cheap_all).all() or
            ch.occ.shape!=(a.chains,t.nf) or np.any(ch.occ<0) or np.any(ch.occ>=Ns) or
            np.any(np.diff(ch.occ,axis=1)<=0) or (a.with_v_slope and (len(counts)!=len(vals) or np.any(counts<0) or np.any(counts>t.nf)))):
            raise ValueError('Invalid CV resume pool')
    done=0
    while len(vals)<a.samples:
        size=min(a.chunk_samples,a.samples-len(vals));wall0,cpu0=time.perf_counter(),time.process_time()
        x,logs,_=ch.draw(theta,size,a.burn if not len(vals) else 0,a.thin);st=time.perf_counter()
        pool=ProjectedPool(sec,x,logs)
        cheap=None
        if Q is not None:
            try:
                cheap=commuted_energy(t,theta,sec,pool.occ,pool.logs,V,decision['Eref'],Q,a.batch)
            except (ValueError,FloatingPointError,OverflowError,np.linalg.LinAlgError):
                # The failure is a deterministic property of this frozen
                # configuration pool, so full exact replacement preserves
                # the conditional mean. No random draw was made yet.
                numerical_fallback_chunks+=1
        if cheap is None:
            exact=full_local(t,theta,sec,pool.occ,pool.logs,V,a.batch);new=exact[pool.index];cheap_frames=new.copy()
            exact_roots+=len(exact);correction_samples+=size
        else:
            frames=size//a.chains
            variances=selected.get('stratum_variances') if getattr(a,'correction_strata',1)>1 else None
            multipliers=None
            if variances is not None:
                try:leak=partial_leakage(t,theta,sec,pool,Q)[pool.index].reshape(frames,a.chains)
                except (ValueError,FloatingPointError,OverflowError,np.linalg.LinAlgError):leak=None
                if leak is not None:
                    choice,multipliers=choose_stratified_frames(frames,a.chains,chosen_fraction,leak,variances,rng)
                    if min(frames,choice.shape[0])>=len(variances):stratified_chunks+=1
                else:choice=choose_frames(frames,a.chains,chosen_fraction,rng)
            else:choice=choose_frames(frames,a.chains,chosen_fraction,rng)
            index=pool.index.reshape(frames,a.chains);uids=np.unique(index[choice,np.arange(a.chains)[None,:]])
            exact=np.full(len(cheap),np.nan+1j*np.nan)
            exact[uids]=full_local(t,theta,sec,pool.occ[uids],pool.logs[uids],V,a.batch)
            new,_=corrected_frames(pool,cheap,exact,choice,multipliers)
            cheap_frames=cheap[pool.index]
            cheap_roots+=len(cheap);exact_roots+=len(uids);correction_samples+=choice.size
        vals=np.concatenate([vals,new]);cheap_all=np.concatenate([cheap_all,cheap_frames])
        extra={}
        if a.with_v_slope:
            counts=np.concatenate([counts,interaction_counts(x)]);extra['interaction_counts']=counts
        elapsed+=time.perf_counter()-wall0;cpu_elapsed+=time.process_time()-cpu0
        sampling_seconds+=st-wall0;eval_seconds+=time.perf_counter()-st
        vap.save_npz(cp,identity=identity,values=vals,cheap_values=cheap_all,occ=ch.occ,**extra,
            rng=json.dumps(ch.rng.bit_generator.state),correction_rng=json.dumps(rng.bit_generator.state),
            times=np.array([elapsed,cpu_elapsed,sampling_seconds,eval_seconds]),work_counts=np.array([exact_roots,cheap_roots,correction_samples,numerical_fallback_chunks,stratified_chunks]))
        progress_diag=energy_diagnostics(vals,a.chains)
        if 'energy_chain_error' in progress_diag:progress_diag['chain_error_per_site']=progress_diag['energy_chain_error']/Ns
        runner.write_json(dest/'progress.json',dict(samples_completed=len(vals),samples_requested=a.samples,partial=len(vals)<a.samples,numerical_fallback_chunks=numerical_fallback_chunks,stratified_chunks=stratified_chunks,
            E_per_site=float(vals.mean().real/Ns),exact_roots=exact_roots,cheap_roots=cheap_roots,elapsed_seconds=elapsed,**progress_diag))
        print(f'[commuted CV] {len(vals)}/{a.samples}, E/N={vals.mean().real/Ns:.9f}, exact roots={exact_roots}',flush=True)
        done+=1
        if a.max_chunks and done>=a.max_chunks and len(vals)<a.samples:return
    mean=vals.mean();stat=energy_diagnostics(vals,a.chains);cheapstat=energy_diagnostics(cheap_all,a.chains)
    diffstat=energy_diagnostics(vals-cheap_all,a.chains)
    result=dict(settings,identity=identity,method='commuted_cv_frozen_v1' if Q is not None else 'full_exact_fallback',
        physical_projection=P.description(),computed_images=len(sec.coeff),partial_images=len(Q.coeff) if Q is not None else len(sec.coeff),
        pilot=decision,E_per_site=float(mean.real/Ns),E_imag_per_site=float(mean.imag/Ns),
        E_per_site_error=stat['energy_chain_error']/Ns,block_error_per_site=block_error(vals,a.chains)/Ns,
        variance_per_site=float(np.mean(abs(vals-mean.real)**2)/Ns),elapsed_seconds=elapsed,cpu_seconds=cpu_elapsed,
        sampling_seconds=sampling_seconds,evaluation_seconds=eval_seconds,exact_roots=exact_roots,cheap_roots=cheap_roots,
        correction_samples=correction_samples,selected_correction_fraction=chosen_fraction,selected_stratum_variances=selected.get('stratum_variances') if selected else None,stratified_chunks=stratified_chunks,numerical_fallback_chunks=numerical_fallback_chunks,cheap_E_per_site=float(cheap_all.mean().real/Ns),cheap_error_per_site=cheapstat['energy_chain_error']/Ns,
        correction_mean_per_site=float((vals-cheap_all).mean().real/Ns),correction_error_per_site=diffstat['energy_chain_error']/Ns,**stat)
    if a.with_v_slope:
        sd=energy_diagnostics(counts.astype(complex),a.chains)
        result.update(dE_dV_per_site=float(counts.mean()/Ns),dE_dV_error_per_site=sd['energy_chain_error']/Ns,
            slope_ess=sd.get('energy_ess_estimate'),slope_rhat=sd.get('energy_split_rhat'))
    runner.write_json(dest/'summary.json',result)
    print(json.dumps({k:result[k] for k in ('method','partial_images','samples','E_per_site','E_per_site_error','exact_roots','cheap_roots','elapsed_seconds','cpu_seconds')},indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--index',type=int,required=True);p.add_argument('--output',type=Path,required=True)
    for k,v in dict(samples=262144,chunk_samples=8192,pilot_samples=1024,chains=32,threads=3,micro=124,thin=2,burn=96,raw_burn=64,correction_span=1,rng_seed=921033,batch=64,max_chunks=0).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--global-probability',type=float,default=.01);p.add_argument('--balanced-probability',type=float)
    p.add_argument('--correction-strata',type=int,default=1,choices=(1,2,4),help='Optional leakage strata from independent pilot');p.add_argument('--auto-correction-fraction',action='store_true',help='Independent pilot selects among fixed correction fractions using CPU costs');p.add_argument('--correction-fraction',type=float,default=.25);p.add_argument('--max-leakage',type=float,default=.05);p.add_argument('--min-predicted-gain',type=float,default=1.1)
    p.add_argument('--with-v-slope',action='store_true');a=p.parse_args()
    if (min(a.samples,a.chunk_samples,a.pilot_samples,a.chains,a.threads,a.micro,a.thin,a.correction_span,a.batch)<1
        or a.chains<4 or a.samples<4*a.chains or a.pilot_samples<4*a.chains or any(z%a.chains for z in (a.samples,a.chunk_samples,a.pilot_samples))
        or min(a.burn,a.raw_burn,a.max_chunks)<0 or not 0<a.correction_fraction<1 or not 0<=a.max_leakage or a.min_predicted_gain<1
        or not 0<=a.global_probability<1 or not np.isfinite([a.correction_fraction,a.max_leakage,a.min_predicted_gain,a.global_probability]).all()):p.error('Invalid chain budgets or CV settings')
    plan=read(a.plan)
    if not 0<=a.index<len(plan['candidates']):p.error('Candidate index outside plan')
    dest=a.output.resolve()/f'candidate_{a.index:04d}';dest.mkdir(parents=True,exist_ok=True)
    with writer_lock(dest,'commuted_cv'):run(a,plan['candidates'][a.index],dest)
if __name__=='__main__':main()
