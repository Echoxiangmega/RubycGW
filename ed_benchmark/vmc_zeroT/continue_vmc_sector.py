#!/usr/bin/env python3
"""Continue a completed Slater/Pfaffian state at a new coupling V.

Use the actual physical projector and, by default, the exact saved chart.
Never select Gamma or another irrep implicitly, never overwrite a source,
and never replace the all-sector raw scan.  The latter explores new states;
this is a complementary warm-start route for established competitors.
"""
import argparse,csv,fcntl,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import run_unrestricted_vmc as r
import run_slater_symmetry_vscan as d
import run_periodic72_hybrid_vscan as hybrid
import run_fullpf_symmetry_stages as staged
import run_fullpf_vap as vap
from remeasure_vmc_competitors import read,source,prepare
from fullpf_symmetry import projectors
from fullpf_sector_search import momentum_label
from fullpf_projected_correlations import measure_correlations
from fullpf_periodic_projection import periodic_trial,restrict,quotient
from slater_periodic_chart import Chart

def opts(a):
    argv=[]
    for k in ('threads','chains','samples','eval_samples','order_samples','micro','thin','eval_thin',
              'burn','eval_burn','raw_burn','lr','shift','sr_mixed_iterations','sr_precondition_rank',
              'max_mib','correction_span'):
        argv+=['--'+k.replace('_','-'),str(getattr(a,k))]
    argv+=['--sr-blas-threads',str(a.threads),'--control',a.control,'--projected-overlap-fraction',str(getattr(a,'projected_overlap_fraction',0.)),'--output',str(a.output),
           '--competition-only','--intermediate-order-samples',str(a.order_samples),'--rng-seed',str(a.seed)]
    if getattr(a,'sr_parameter_row_rank',0):argv+=['--sr-parameter-row-rank',str(a.sr_parameter_row_rank)]
    if getattr(a,'control_subset_samples',0):argv+=['--control-subset-samples',str(a.control_subset_samples),'--control-subset-sigma',str(a.control_subset_sigma)]
    if getattr(a,'control_subset_progressive',False):argv+=['--control-subset-progressive']
    return d.parser().parse_args(argv)

def model_cfg(c,src,t,V):
    # Keep only verified physical/model inputs, not ancestral stage keys.
    keys=('geometry','L1','L2','filling','nf','t','t1','t2','ansatz','seed','backflow',
          'jastrow_shells','trial_kind','pf_engine','kernel_backend','amplitude_kernel',
          'random_kind','periodic_random_kind','random_amplitude','derivative_kernel',
          'optimizer','direction','scan_mode','rng_seed','momentum_seed')
    out={k:src[k] for k in keys if k in src}
    out.update(V=V,nf=t.nf,pf_threads=t.pf_threads,
        cross_V_continuation=True,source_V=c['model']['V'],
        source_parameter_sha256=c['parameter_sha256'])
    return out

def physical_sector(t,p):
    if p is None or p['q'] is None:
        raise ValueError('Continuation needs a completed projected state, not raw; run the all-sector scan separately')
    sec=projectors(t.g,momentum_label(t.g,p['q']),p['point'],p['time_reversal'],p['phase'])
    if sec.description()!=p:raise ValueError('Cannot reproduce exact physical projection')
    return sec

def keep_initial_candidate(dest,c,cfg,t,theta,physical,initial,computed_images):
    """Retain the exact parent wavefunction at the new Hamiltonian V.
    This is a separate full-space candidate with an independent energy
    measurement already made by --check-initial-samples, not a retrain.
    """
    path=Path(dest)/'initial_state';sha=vap.digest(theta)
    if sha!=c['parameter_sha256']:raise ValueError('Expanded frozen parent changed')
    model=dict(cfg,ansatz=c['ansatz'],trial_kind='slater_fullspace' if c['ansatz']=='slater' else 'fullpf_only',
               projection=physical,restricted_chart=False,restricted_periodic72=False,nparam=len(theta),
               Ns=t.g.Ns,Nf=t.nf,steps=0,source_run=c['run_dir'],source_theta_sha256=sha,
               frozen_parent_at_target_V=True)
    report=dict(model,steps_completed=0,final_parameter_sha256=sha,initial_parameter_sha256=sha,
        E_per_site=initial['E_per_site'],chain_error_per_site=initial.get('chain_error_per_site'),
        samples=initial.get('samples'),energy_measurement='independent_frozen_parent_at_target_V',
        initial_measurement_computed_images=computed_images)
    if (path/'summary.json').exists():
        if read(path/'config.json')!=model or read(path/'summary.json')!=report or vap.digest(np.load(path/'final_params.npz',allow_pickle=False)['theta'])!=sha:
            raise ValueError('Existing retained parent candidate changed')
    else:
        path.mkdir(parents=True,exist_ok=True)
        vap.save_npz(path/'final_params.npz',theta=theta)
        r.write_json(path/'config.json',model);r.write_json(path/'summary.json',report)
    return str(path)

def run(a,c,dest):
    if dest.resolve()==Path(c['run_dir']).resolve():raise ValueError('Use a new output directory')
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'.continuation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return locked(a,c,dest)

def locked(a,c,dest):
    src=Path(c['run_dir']);s_cfg=read(src/'config.json')
    t,theta,computed,physical=prepare(c,a.threads)
    sec=physical_sector(t,physical)
    release=bool(a.release_chart)
    if release:computed=sec
    chart=None;u=theta
    if c['restricted_chart'] and not release:
        chart=Chart(t,s_cfg['L1'],s_cfg['L2'],s_cfg['bloch_counts']);u=chart.restrict(theta)
    elif c['restricted_periodic72'] and not release:
        chart=periodic_trial(t,s_cfg);u=restrict(t,chart,theta)
    settings={k:v for k,v in vars(a).items() if k not in ('source','plan','index','output','V_values')}
    if not settings.get('sr_parameter_row_rank',0):settings.pop('sr_parameter_row_rank',None)
    if not settings.get('projected_overlap_fraction'):settings.pop('projected_overlap_fraction',None)
    if not settings.get('control_subset_samples'):
        settings.pop('control_subset_samples',None);settings.pop('control_subset_sigma',None)
    if not settings.get('control_subset_progressive',False):settings.pop('control_subset_progressive',None)
    if not settings.get('same_v',False):settings.pop('same_v',None)
    identity=dict(source=c,target_V=a.target_v,release_chart=release,steps=a.steps,options=settings)
    meta=dest/'continuation.json'
    if meta.exists() and read(meta)!=identity:raise ValueError('Existing continuation has different source or options')
    r.write_json(meta,identity)
    cfg=model_cfg(c,s_cfg,t,a.target_v)
    if c['ansatz']=='slater':
        o=opts(a);o.output=dest
        cfg.update(Ns=t.g.Ns,Nf=t.nf,nparam=t.nparam)
        if chart is not None:cfg.update(bloch_counts=chart.counts,bloch_supercell_q=chart.total_q.tolist())
        if a.check_initial_samples:
            f=dest/'initial_target_energy.json'
            if not f.exists():
                oo=SimpleNamespace(**dict(vars(o),eval_samples=a.check_initial_samples))
                r.write_json(f,d.sampled_energy(t,theta,computed,a.target_v,oo,a.seed+1501))
        u_final,rep=d.stage(o,t,cfg,u,sec,dest/'state',a.steps,'cross_V_continuation',src,chart=chart)
        state=dest/'state'
    elif c['ansatz']=='pfaffian':
        # Reuse the production exact restricted-stage trainer, also valid for
        # full-space p=None. No new wavefunction representation or SR kernel.
        values={k:getattr(a,k) for k in ('threads','chains','samples','eval_samples','order_samples','micro','thin',
                  'eval_thin','burn','eval_burn','raw_burn','lr','shift','max_mib','sr_precondition_rank','correction_span')}
        if getattr(a,'sr_parameter_row_rank',0):values['sr_parameter_row_rank']=a.sr_parameter_row_rank
        values.update(sr_blas_threads=a.threads,balanced_probability=0.,probes=0,origins=2,batch=64,
                      basis='off',intermediate_basis='off')
        if getattr(a,'control_subset_samples',0):values.update(control_subset_samples=a.control_subset_samples,control_subset_sigma=a.control_subset_sigma)
        if getattr(a,'control_subset_progressive',False):values['control_subset_progressive']=True
        stageopts=dict(staged.resolved(values),sr_mixed_iterations=a.sr_mixed_iterations)
        if a.projected_overlap_fraction:stageopts['projected_overlap_fraction']=a.projected_overlap_fraction
        o=SimpleNamespace(opts=stageopts,projected_control=a.control,raw_order_samples=None,raw_competition_only=False)
        v=hybrid.namespace(o,'cross_V_continuation',a.steps,a.seed)
        if a.check_initial_samples:
            f=dest/'initial_target_energy.json'
            if not f.exists():
                vv=SimpleNamespace(**dict(vars(v),eval_samples=a.check_initial_samples))
                r.write_json(f,vap.energy_report(t,theta,computed,a.target_v,vv,1501))
        state=dest/'state'
        u_final,conf,rep=hybrid.restricted_stage(o,t,chart,u,cfg,state,src,sec,a.steps,'cross_V_continuation',a.seed)
        of=state/'observables.json'
        if not of.exists():
            phi=np.load(state/'final_params.npz')['theta']
            ch=vap.sampler(t,computed,v,1504)
            x,logs,_=ch.draw(phi,a.order_samples,a.eval_burn,a.eval_thin)
            ob=measure_correlations(t,phi,x,logs,computed,state,a.chains,0,a.seed+1504,competition_only=True)
            r.write_json(of,ob)
        else:ob=read(of)
        rep.update(ob,source_V=c['model']['V'],cross_V_continuation=True)
        r.write_json(state/'summary.json',rep)
    else:raise ValueError('Unsupported ansatz')
    result=dict(source_run=str(src),source_V=c['model']['V'],target_V=a.target_v,
                same_V_refinement=bool(getattr(a,'same_v',False)),
                source_parameter_sha256=c['parameter_sha256'],final_parameter_sha256=rep['final_parameter_sha256'],
                run_dir=str(state),projection=physical,source_ansatz=c['ansatz'],seed=c['seed'],model=dict(c['model'],V=a.target_v),
                E_per_site=rep['E_per_site'],chain_error_per_site=rep.get('chain_error_per_site'),
                competition_LC_opposite_intertriangle_qmax=rep.get('competition_LC_opposite_intertriangle_qmax'),
                competition_CO_full_intertriangle_qmax=rep.get('competition_CO_full_intertriangle_qmax'),
                released_chart=release)
    if (dest/'initial_target_energy.json').exists():
        init=read(dest/'initial_target_energy.json')
        frozen=keep_initial_candidate(dest,c,cfg,t,theta,physical,init,len(computed.coeff))
        result.update(initial_target_E_per_site=init['E_per_site'],initial_state_dir=frozen,
            initial_target_error_per_site=init.get('chain_error_per_site'),
            delta_E_per_site=result['E_per_site']-init['E_per_site'],
            delta_E_combined_error=float(np.hypot(result['chain_error_per_site'],init['chain_error_per_site'])) if result['chain_error_per_site'] is not None and init.get('chain_error_per_site') is not None else None,
            nominal_lower_candidate=frozen if init['E_per_site']<result['E_per_site'] else str(state),
            candidate_note='Both frozen parent and updated trial are retained; compare with independent or bridge remeasurement. Branch progression follows updated state.')
    r.write_json(dest/'result.json',result);print(json.dumps(result,indent=2),flush=True)
    return result

def training_seconds(state):
    for f in (Path(state)/'trace.csv',Path(state)/'restricted_checkpoint'/'trace.csv'):
        if f.is_file():
            with f.open() as stream:
                rows=list(csv.DictReader(stream))
            try:return float(sum(float(x['total_seconds']) for x in rows))
            except (KeyError,ValueError,TypeError):return None
    return None

def branch_scan(a,c,dest):
    """Track one physical projector through a user-supplied V sequence.
    This branch is complementary to (not a substitute for) all-sector
    raw-to-raw scans. Its last completed checkpoint is the next parent,
    irrespective of noisy energy ordering.
    """
    dest=Path(dest).resolve();src=Path(c['run_dir']).resolve()
    if dest==src or src in dest.parents or dest in src.parents:raise ValueError('Use an independent branch output directory')
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'.branch_scan.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        settings={k:v for k,v in vars(a).items() if k not in ('source','plan','index','output','target_v','V_values')}
        if not settings.get('sr_parameter_row_rank',0):settings.pop('sr_parameter_row_rank',None)
        if not settings.get('control_subset_samples'):
            settings.pop('control_subset_samples',None);settings.pop('control_subset_sigma',None)
        if not settings.get('control_subset_progressive',False):settings.pop('control_subset_progressive',None)
        if not settings.get('same_v',False):settings.pop('same_v',None)
        identity=dict(source=c,V_values=list(a.V_values),settings=settings)
        meta=dest/'branch_scan.json'
        if meta.exists() and read(meta)!=identity:raise ValueError('Existing branch scan source/grid/options differ')
        r.write_json(meta,identity)
        projection=c['projection']
        if not projection or projection['q'] is None:raise ValueError('Branch scan needs a projected final state')
        prior=read(src/'summary.json')
        rows=[dict(point_index=0,V=c['model']['V'],parent_V=None,ansatz=c['ansatz'],seed=c['seed'],
                   E_per_site=c['prior_E_per_site'],chain_error_per_site=c['prior_error_per_site'],
                   competition_LC_opposite_intertriangle_qmax=prior.get('competition_LC_opposite_intertriangle_qmax'),
                   competition_CO_full_intertriangle_qmax=prior.get('competition_CO_full_intertriangle_qmax'),
                   competition_LC_opposite_intertriangle_qmax_error=prior.get('competition_LC_opposite_intertriangle_qmax_error'),
                   competition_CO_full_intertriangle_qmax_error=prior.get('competition_CO_full_intertriangle_qmax_error'),
                   computed_images=prior.get('computed_images'),restricted_chart=bool(c['restricted_chart'] or c['restricted_periodic72']),
                   parameter_sha256=c['parameter_sha256'],parent_parameter_sha256=None,
                   run_dir=str(src),projection=projection,steps=0,status='original_source')]
        def save():
            tmp=dest/'branch_scan.tmp';r.write_csv(tmp,rows);tmp.replace(dest/'branch_scan.csv')
        save();current=c
        for i,V in enumerate(a.V_values,1):
            # Index in path allows arbitrary labelled V sequence without
            # ambiguous float rounding; identity preserves exact grid.
            folder=dest/f'point_{i:03d}_V_{V:g}'
            step=SimpleNamespace(**dict(vars(a),target_v=float(V),V_values=None,output=folder,
                                        seed=a.seed+(i-1)*104729,release_chart=bool(a.release_chart and i==1)))
            result=run(step,current,folder)
            report=read(Path(result['run_dir'])/'summary.json')
            new=source(dict(run_dir=result['run_dir'],V=V,E_per_site=report['E_per_site']))
            if new['parameter_sha256']!=result['final_parameter_sha256'] or result['source_parameter_sha256']!=current['parameter_sha256'] or new['projection']!=projection:
                raise ValueError('Branch ancestry or projector changed')
            if new['model']!=dict(current['model'],V=float(V)):raise ValueError('Branch physical model changed')
            rows.append(dict(point_index=i,V=float(V),parent_V=current['model']['V'],ansatz=new['ansatz'],seed=new['seed'],
               E_per_site=new['prior_E_per_site'],chain_error_per_site=new['prior_error_per_site'],
               competition_LC_opposite_intertriangle_qmax=result.get('competition_LC_opposite_intertriangle_qmax'),
               competition_CO_full_intertriangle_qmax=result.get('competition_CO_full_intertriangle_qmax'),
               competition_LC_opposite_intertriangle_qmax_error=report.get('competition_LC_opposite_intertriangle_qmax_error'),
               competition_CO_full_intertriangle_qmax_error=report.get('competition_CO_full_intertriangle_qmax_error'),
               initial_target_E_per_site=result.get('initial_target_E_per_site'),initial_target_error_per_site=result.get('initial_target_error_per_site'),
               initial_state_dir=result.get('initial_state_dir'),nominal_lower_candidate=result.get('nominal_lower_candidate'),
               delta_E_per_site=result.get('delta_E_per_site'),delta_E_combined_error=result.get('delta_E_combined_error'),
               training_seconds=training_seconds(new['run_dir']),computed_images=report.get('computed_images'),
               restricted_chart=bool(new['restricted_chart'] or new['restricted_periodic72']),
               parameter_sha256=new['parameter_sha256'],parent_parameter_sha256=current['parameter_sha256'],
               run_dir=new['run_dir'],projection=projection,steps=a.steps,status='continued'))
            save();current=new
        try:
            import matplotlib;matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,axes=plt.subplots(1,3,figsize=(11,3.8))
            for ax,key,label in zip(axes,('E_per_site','competition_LC_opposite_intertriangle_qmax','competition_CO_full_intertriangle_qmax'),
                                    ('E/N','LC opposite (intertriangle)','CO full (intertriangle)')):
                scale=c['model']['t'] or 1.
                err='chain_error_per_site' if key=='E_per_site' else key+'_error'
                pts=[(x['V']/scale,x[key],x.get(err)) for x in rows if x.get(key) is not None and np.isfinite(x[key])]
                if pts:
                    xx,yy,ee=zip(*pts);ax.errorbar(xx,yy,yerr=[e if e is not None and np.isfinite(e) else 0. for e in ee],fmt='o-',capsize=2,label='continued branch')
                if key=='E_per_site':
                    pre=[(x['V']/scale,x['initial_target_E_per_site'],x.get('initial_target_error_per_site')) for x in rows if x.get('initial_target_E_per_site') is not None]
                    if pre:
                        xx,yy,ee=zip(*pre);ax.errorbar(xx,yy,yerr=[e if e is not None and np.isfinite(e) else 0. for e in ee],fmt='o',mfc='none',capsize=2,label='parent at target V')
                    if pts:ax.legend(fontsize=7)
                ax.set(xlabel='V/t' if c['model']['t'] else 'V',ylabel=label);ax.grid(alpha=.2)
            fig.suptitle(f"{c['ansatz']} | {c['seed']} | fixed {projection['point']} Q={projection['q']}")
            fig.tight_layout();fig.savefig(dest/'branch_scan.png',dpi=160);plt.close(fig)
        except ImportError:pass
        return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--source',type=Path);group.add_argument('--plan',type=Path)
    p.add_argument('--index',type=int,default=0);p.add_argument('--output',type=Path,required=True)
    vgroup=p.add_mutually_exclusive_group(required=True)
    vgroup.add_argument('--target-v',type=float);vgroup.add_argument('--V-values','--v-values',type=float,nargs='+',help='Continue the same physical sector sequentially through each V')
    vgroup.add_argument('--same-v',action='store_true',help='Refine each frozen candidate at its own source V, including mixed-V plans')
    p.add_argument('--release-chart',action='store_true')
    for k,v in dict(steps=40,samples=8192,eval_samples=65536,order_samples=16384,chains=32,threads=3,
        micro=124,thin=1,eval_thin=2,burn=6,eval_burn=96,raw_burn=64,seed=93021,
        sr_mixed_iterations=0,sr_precondition_rank=64,sr_parameter_row_rank=0,max_mib=8192,correction_span=1,check_initial_samples=0).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--lr',type=float,default=.01);p.add_argument('--shift',type=float,default=.05)
    p.add_argument('--control',choices=('energy','overlap'),default='energy')
    p.add_argument('--projected-overlap-fraction',type=float,default=0.)
    p.add_argument('--control-subset-samples',type=int,default=0)
    p.add_argument('--control-subset-sigma',type=float,default=4.)
    p.add_argument('--control-subset-progressive',action='store_true')
    a=p.parse_args()
    if not 0<=a.projected_overlap_fraction<1 or (a.projected_overlap_fraction and a.control!='energy'):p.error('Projected overlap fraction needs 0<=fraction<1 and energy control')
    if a.control_subset_progressive and not a.control_subset_samples:p.error('Progressive subset requires --control-subset-samples')
    if a.control_subset_samples<0 or (a.control_subset_samples and (a.control!='energy' or a.control_subset_samples<4*a.chains or a.control_subset_samples%a.chains or a.control_subset_samples>=a.samples or not np.isfinite(a.control_subset_sigma) or a.control_subset_sigma<3)):p.error('Subset control requires energy control, 4 complete chain frames, fewer than training samples, sigma >=3')
    grid=a.V_values if a.V_values is not None else [] if a.same_v else [a.target_v]
    if (not np.isfinite(grid).all() or len(set(grid))!=len(grid) or a.steps<0 or min(a.threads,a.chains,a.micro,a.thin,a.eval_thin)<1
            or a.chains<4 or min(a.samples,a.order_samples)<a.chains or a.eval_samples<4*a.chains
            or any(n%a.chains for n in (a.samples,a.eval_samples,a.order_samples,a.check_initial_samples))
            or a.check_initial_samples<0 or (0<a.check_initial_samples<4*a.chains)
            or not 0<=a.sr_mixed_iterations<=300 or not 0<=a.sr_parameter_row_rank<=512):p.error('Invalid sample, optimizer or V settings')
    a.output=a.output.resolve()
    if a.source:
        report=read(a.source/'summary.json')
        c=source(dict(run_dir=str(a.source),V=report['V'],E_per_site=report['E_per_site']))
        dest=a.output
    else:
        plan=read(a.plan)
        if not 0<=a.index<len(plan['candidates']):p.error('Candidate index out of range')
        c=plan['candidates'][a.index];dest=a.output/f'candidate_{a.index:04d}'
    if a.same_v:a.target_v=float(c['model']['V'])
    if a.V_values is not None:
        if c['model']['V'] in a.V_values:p.error('Omit the original V from the branch V-values; it is included automatically')
        branch_scan(a,c,dest)
    else:run(a,c,dest)

if __name__=='__main__':main()
