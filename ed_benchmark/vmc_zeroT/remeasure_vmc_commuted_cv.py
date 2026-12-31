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

def pilot(t,theta,sec,P,chart,a,c,seed,balance):
    V=c['model']['V'];Eref=float(c['prior_E_per_site']*t.g.Ns)
    if not np.isfinite(Eref):raise ValueError('Nonfinite frozen reference energy')
    pilot_wall,pilot_cpu=time.perf_counter(),time.process_time()
    ch=sampler(t,sec,a,seed,balance)
    st=time.perf_counter();x,logs,_=ch.draw(theta,a.pilot_samples,a.burn,a.thin);sample_seconds=time.perf_counter()-st
    pool=ProjectedPool(sec,x,logs);st=time.perf_counter()
    ql,local=image_full(t,theta,sec,pool.occ,V,a.batch)
    full=commuted_from_images(t,theta,sec,pool.occ,pool.logs,V,Eref,sec,ql,local)
    H_seconds=time.perf_counter()-st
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
        # Stratified (fixed count per chain) HT correction is no worse
        # than Bernoulli correction in this conditional per-frame model.
        ratio=1.+(1./a.correction_fraction-1.)*mean_square/max(variance,1e-300)
        # Conservative pilot cost model: exact subset F plus Q all.
        fraction=len(q.coeff)/len(sec.coeff)
        pred=(sample_seconds+H_seconds)/(sample_seconds+H_seconds*(fraction+a.correction_fraction))/ratio
        reports.append(dict(translation_indices=row['translation_indices'],subgroup_size=row['subgroup_size'],
            images=len(q.coeff),leakage=row['leakage'],mean_square_residual=mean_square,
            predicted_variance_ratio=ratio,predicted_efficiency_gain=pred))
    best=max(reports,key=lambda r:r['predicted_efficiency_gain'],default=None)
    selected=best if best is not None and best['predicted_efficiency_gain']>=a.min_predicted_gain else None
    return dict(Eref=Eref,pilot_seed=seed,pilot_samples=a.pilot_samples,pilot_total_seconds=time.perf_counter()-pilot_wall,pilot_total_cpu_seconds=time.process_time()-pilot_cpu,pilot_energy_per_site=float(pool.weights@full.real/t.g.Ns),
        pilot_energy_variance=float(variance),pilot_sampling_seconds=sample_seconds,pilot_full_H_seconds=H_seconds,
        full_images=len(sec.coeff),alternatives=reports,selected=selected,
        fallback_reason=None if selected else 'No reduced Q passes independent pilot efficiency/leakage threshold')

def corrected_frames(pool,cheap,exact,selected_frames):
    """Apply HT correction on distinct chain-frame occurrences (not roots)."""
    if selected_frames.ndim!=2:raise ValueError('Need complete independent chain columns')
    m,ch=selected_frames.shape;frames=len(pool.index)//ch
    if not 1<=m<=frames or np.any(selected_frames<0) or np.any(selected_frames>=frames) or not np.all(np.diff(selected_frames,axis=0)>0):
        raise ValueError('Invalid independently chosen correction frames')
    index=pool.index.reshape(frames,ch)
    cc=np.arange(ch)[None,:]
    ids=index[selected_frames,cc];v=np.asarray(cheap)[index].copy()
    correction=(np.asarray(exact)[ids]-np.asarray(cheap)[ids])*(frames/m)
    v[selected_frames,cc]+=correction
    return v.ravel(),ids

def choose_frames(frames,chains,fraction,rng):
    m=min(frames,max(1,int(round(frames*fraction))))
    out=np.empty((m,chains),np.int64)
    for i in range(chains):out[:,i]=np.sort(rng.choice(frames,m,replace=False))
    return out

def config_settings(a,c,physical,balance):
    return dict(candidate=c,physical_projection=physical,samples=a.samples,chains=a.chains,
        chunk_samples=a.chunk_samples,micro=a.micro,thin=a.thin,burn=a.burn,raw_burn=a.raw_burn,
        global_probability=a.global_probability,balanced_probability=balance,correction_span=a.correction_span,
        rng_seed=a.rng_seed,threads=a.threads,batch=a.batch,pilot_samples=a.pilot_samples,
        correction_fraction=a.correction_fraction,max_leakage=a.max_leakage,min_predicted_gain=a.min_predicted_gain,
        with_v_slope=a.with_v_slope,method='commuted_cv_frozen_v1')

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
    if selected is not None:
        rows=subgroup_projectors(t,P,chart)
        qrow=next((r for r in rows if r['translation_indices']==selected['translation_indices']),None)
        if qrow is None or qrow['images']!=selected['images']:raise ValueError('CV pilot projector no longer available')
        Q=qrow['projector']
    ch=sampler(t,sec,a,int(seeds[1]),balance);rng=np.random.default_rng(int(seeds[2]))
    vals=np.empty(0,complex);cheap_all=np.empty(0,complex);counts=np.empty(0,np.int32)
    elapsed=cpu_elapsed=sampling_seconds=eval_seconds=0.
    exact_roots=cheap_roots=correction_samples=numerical_fallback_chunks=0
    if cp.exists():
        with np.load(cp,allow_pickle=False) as z:
            if z['identity'].item()!=identity:raise ValueError('CV resume identity changed')
            vals=z['values'];cheap_all=z['cheap_values'];ch.occ=z['occ']
            ch.rng.bit_generator.state=json.loads(z['rng'].item());rng.bit_generator.state=json.loads(z['correction_rng'].item())
            elapsed,cpu_elapsed,sampling_seconds,eval_seconds=map(float,z['times'])
            work=list(map(int,z['work_counts']))
            exact_roots,cheap_roots,correction_samples=work[:3]
            numerical_fallback_chunks=work[3] if len(work)>3 else 0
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
            frames=size//a.chains;choice=choose_frames(frames,a.chains,a.correction_fraction,rng)
            index=pool.index.reshape(frames,a.chains);uids=np.unique(index[choice,np.arange(a.chains)[None,:]])
            exact=np.full(len(cheap),np.nan+1j*np.nan)
            exact[uids]=full_local(t,theta,sec,pool.occ[uids],pool.logs[uids],V,a.batch)
            new,_=corrected_frames(pool,cheap,exact,choice)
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
            times=np.array([elapsed,cpu_elapsed,sampling_seconds,eval_seconds]),work_counts=np.array([exact_roots,cheap_roots,correction_samples,numerical_fallback_chunks]))
        progress_diag=energy_diagnostics(vals,a.chains)
        if 'energy_chain_error' in progress_diag:progress_diag['chain_error_per_site']=progress_diag['energy_chain_error']/Ns
        runner.write_json(dest/'progress.json',dict(samples_completed=len(vals),samples_requested=a.samples,partial=len(vals)<a.samples,numerical_fallback_chunks=numerical_fallback_chunks,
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
        correction_samples=correction_samples,numerical_fallback_chunks=numerical_fallback_chunks,cheap_E_per_site=float(cheap_all.mean().real/Ns),cheap_error_per_site=cheapstat['energy_chain_error']/Ns,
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
    p.add_argument('--correction-fraction',type=float,default=.25);p.add_argument('--max-leakage',type=float,default=.05);p.add_argument('--min-predicted-gain',type=float,default=1.1)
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
