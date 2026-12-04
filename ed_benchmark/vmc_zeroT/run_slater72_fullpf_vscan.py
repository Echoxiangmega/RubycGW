#!/usr/bin/env python3
"""72-site Bloch Slater anchor -> exact full-space Pf -> Pf V continuation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import run_unrestricted_vmc as runner
from hybrid_pf_schedule import DEFAULTS,SCHEDULE,point_schedule
from periodic72_ansatz import PRESET_SEEDS,seed_candidates
from slater72_pretrain import branch_seed,seed_slater72,convert_to_full_pf


def parser():
    p=runner.parser();p.description=__doc__
    p.set_defaults(**DEFAULTS,schedule=SCHEDULE,geometry='ring3',L1=2,L2=2,ansatz='pfaffian',
        optimizer='sr',seeds=PRESET_SEEDS,scan_mode='continuation',direction='down',
        default_v_range=[1.5,3.5,.2],measure_orders=True,eval_samples=16384,
        sr_dual_max_rows=4096,max_jacobian_mib=32768,bfgs_depth=10,output=None)
    for action in p._actions:
        if action.dest=='schedule':action.choices=[SCHEDULE]
        if action.dest=='geometry':action.choices=['ring3']
        if action.dest=='ansatz':action.choices=['pfaffian']
        if action.dest=='scan_mode':action.choices=['continuation']
        if action.dest=='optimizer':action.choices=['sr','bfgs']
        if action.dest in ('L1','L2'):action.help='72-site repeat count; physical Ns=72*L1*L2 in BOTH stages'
        if action.dest.startswith('anchor_'):
            alias='--anchor-pf-'+action.dest[len('anchor_'):].replace('_','-')
            action.option_strings.append(alias);p._option_string_actions[alias]=action
    for key,value in DEFAULTS.items():
        if key.startswith('slater_'):
            p.add_argument('--'+key.replace('_','-'),type=type(value),default=value)
    p.add_argument('--workflow',choices=['slater-pf','slater-only','pf-only'],default='slater-pf')
    p.add_argument('--anchor-source',type=Path,help='Read a saved Slater/Pf worker directory or a previous workflow root')
    p.add_argument('--anchor-source-kind',choices=['auto','slater','pfaffian'],default='auto')
    p.add_argument('--allow-source-V-mismatch',action='store_true',help='Explicitly allow a source from a different V')
    p.add_argument('--slater-optimizer',choices=['sr','bfgs'],default='sr')
    p.add_argument('--slater-backflow',choices=['none','bond'],default='none')
    p.add_argument('--slater-eval-samples',type=int,default=2048)
    p.add_argument('--slater-measure-orders',action='store_true',help='Measure Slater orders too; automatic for slater-only')
    p.add_argument('--lc-same-initialization',choices=['legacy18','bloch72'],default='legacy18',
        help='lc_same only: fold the exact old 18-site seed and occupations (default), or use independent 72-site initialization')
    p.add_argument('--pairing-jitter',type=float,default=0.,help='Optional virtual-pair norm / exact embedded F norm; default 0 preserves the Slater state exactly')
    p.add_argument('--random-seeds',type=int,default=20)
    p.add_argument('--random-amplitude',type=float,default=.5)
    p.add_argument('--random-k-mode',choices=['balanced','natural'],default='balanced')
    p.add_argument('--seed-index',type=int)
    p.add_argument('--list-seeds',action='store_true')
    p.add_argument('--lr-decay-parts',type=int,default=5)
    p.add_argument('--lr-decay-factor',type=float,default=.8409)
    p.add_argument('--refine-decay-parts',type=int,default=3)
    p.add_argument('--refine-decay-factor',type=float,default=None,help='Default: inherit lr-decay-factor; three segments mean two decays')
    return p


def plain(a):
    return json.loads(json.dumps(a,default=lambda x:str(x) if isinstance(x,Path) else x.tolist()))


def digest(theta):return hashlib.sha256(theta.tobytes()).hexdigest()


def save_params(path,theta):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp.npz');np.savez(temp,theta=theta);temp.replace(path)


def read_params(path):
    with np.load(path,allow_pickle=False) as z:return z['theta'].copy()


def resolve(argv=None, parser_factory=None):
    argv=sys.argv[1:] if argv is None else argv;p=(parser_factory or parser)();a=vars(p.parse_args(argv))
    options={flag:x.dest for x in p._actions for flag in x.option_strings}
    explicit={options[x.split('=',1)[0]] for x in argv if x.split('=',1)[0] in options}
    if explicit & {'steps','samples','learning_rate'}:
        raise ValueError('Use --slater-*, --anchor-pf-* and --cont-* stage controls, not constant-schedule flags')
    default_output=a['output'] is None
    if default_output:a['output']=Path(f'results/slater72_fullpf_exact_{a["L1"]}x{a["L2"]}')/a['direction']
    if a['resume']:
        path=a['output'].resolve()/'settings.json'
        if not path.exists():raise FileNotFoundError(f'Cannot resume: {path}')
        saved=json.loads(path.read_text())
        saved.setdefault('lc_same_initialization','bloch72')
        if saved.get('workflow_format')!=1:raise ValueError('This is not a Slater72/full-Pf workflow directory')
        a.update({k:v for k,v in saved.items() if k not in explicit})
        a['output']=Path(a['output']);a['resume']=True
        if explicit & {'V_min','V_max','V_step'} and 'V_values' not in explicit:a['V_values']=None
    if a.get('anchor_source'):
        a['anchor_source']=Path(a['anchor_source']).resolve()
        if 'workflow' not in explicit:a['workflow']='pf-only'
        if a['workflow']!='pf-only':raise ValueError('--anchor-source requires pf-only; omit --workflow or use --workflow pf-only')
        source_config=(a['anchor_source'].parent if a['anchor_source'].is_file() else a['anchor_source'])/'config.json'
        source_settings=a['anchor_source']/'settings.json' if a['anchor_source'].is_dir() else source_config
        metadata=(json.loads(source_config.read_text()) if source_config.exists() else
                  json.loads(source_settings.read_text()) if source_settings.exists() else None)
        if metadata is not None and not a['resume']:
            for key in ('t','t1','t2','nf','filling','jastrow_shells'):
                if key not in explicit and key in metadata:a[key]=metadata[key]
            for key in ('L1','L2'):
                if key in explicit:continue
                if metadata.get('workflow_format')==1:a[key]=metadata[key]
                elif 'slater_'+key in metadata:a[key]=metadata['slater_'+key]
                elif metadata.get('geometry')=='periodic72':a[key]=metadata[key]
                elif metadata.get('geometry')=='ring3' and metadata[key]%2==0:a[key]=metadata[key]//2
        if source_config.exists() and not a['resume'] and not explicit & {'seeds','random_seeds','seed_index'}:
            a['seeds']=[json.loads(source_config.read_text())['seed']];a['random_seeds']=0
    elif a['workflow']=='pf-only':raise ValueError('pf-only requires --anchor-source')
    if default_output and not a['resume']:
        a['output']=Path(f'results/slater72_fullpf_exact_{a["L1"]}x{a["L2"]}')/a['direction']
    presets=a.get('preset_seeds',a['seeds']) if a['resume'] and 'seeds' not in explicit else a['seeds']
    a['preset_seeds']=presets
    candidates=seed_candidates(presets,a['random_seeds']);a['seed_candidates']=candidates
    if a['seed_index'] is not None:
        if not 0<=a['seed_index']<len(candidates):raise ValueError('--seed-index is outside the seed list')
        a['seeds']=[candidates[a['seed_index']]]
    else:a['seeds']=candidates
    return a


def physical_config(a,seed,V,stage):
    result=dict(a,geometry='ring3',L1=2*a['L1'],L2=2*a['L2'],
        slater_L1=a['L1'],slater_L2=a['L2'],seed=seed,V=V,
        rng_seed=branch_seed(a['rng_seed'],seed),progress_bar=True,
        reference=None,trial_kind='slater72' if stage=='slater' else 'full',
        ansatz='slater' if stage=='slater' else 'pfaffian',
        optimizer=a['slater_optimizer'] if stage=='slater' else a['optimizer'],
        backflow=a['slater_backflow'] if stage=='slater' else a['backflow'],
        eval_samples=a['slater_eval_samples'] if stage=='slater' else a['eval_samples'],
        measure_orders=(a['slater_measure_orders'] or a['workflow']=='slater-only') if stage=='slater' else True,
        pair_samples=0 if stage=='slater' else a['pair_samples'])
    result.update(point_schedule(a,stage))
    result['samples']=result['phase_samples'][0]
    return plain(result)


def check_settings(saved,current):
    saved=dict(saved);saved.setdefault('lc_same_initialization','bloch72')
    mutable={'resume','output','worker_config','list_seeds','time_budget','log_level','progress_interval',
        'kernel_backend','derivative_kernel','cg_tol','cg_maxiter','sr_solver','sr_dual_max_rows',
        'sr_preconditioner','sr_precondition_rank','sr_regularization','sr_diagonal_floor','max_jacobian_mib'}
    changed=[k for k in set(saved)|set(current) if k not in mutable and saved.get(k)!=current.get(k)]
    if changed:raise ValueError('Resume changes workflow settings: '+', '.join(sorted(changed))+
        '; use a new --output with --anchor-source for a new experiment')


def run_worker(config,resume):
    run=Path(config['run_dir']);run.mkdir(parents=True,exist_ok=True)
    summary=run/'summary.json'
    if resume and summary.exists():
        row=json.loads(summary.read_text())
        if row['steps_completed']>=config['steps']:
            if digest(read_params(run/'final_params.npz'))!=row['final_parameter_sha256']:
                raise ValueError('Saved final parameters do not match their summary')
            if row['initial_parameter_sha256']!=config['warm_start_parameter_sha256']:
                raise ValueError('Saved point does not match its source; use a new output directory')
            print(f'[cached] {config["workflow_stage"]} V={config["V"]:g} seed={config["seed"]}',flush=True)
            return dict(row,run_dir=str(run))
    if not resume and (run/'checkpoint.npz').exists():raise FileExistsError('Use --resume or a new output directory')
    config=dict(config,resume=resume)
    runner.write_json(run/'config.json',config)
    print(f'[launch] {config["workflow_stage"]} V={config["V"]:g} seed={config["seed"]}, target={config["steps"]}',flush=True)
    with (run/'run.log').open('a' if resume else 'w') as log:
        proc=subprocess.Popen([sys.executable,'-u',runner.__file__,'--worker-config',str(run/'config.json')],
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
        if proc.wait():raise RuntimeError(f'Worker failed; see {run}/run.log')
    row=json.loads(summary.read_text())
    if row['initial_parameter_sha256']!=config['warm_start_parameter_sha256']:
        raise ValueError('Worker did not start from its declared source')
    return dict(row,run_dir=str(run))


def select_source(root,seed,V,kind):
    root=Path(root)
    if root.is_file():
        if root.name!='final_params.npz':raise ValueError('Source file must be final_params.npz')
        root=root.parent
    if (root/'config.json').exists() and (root/'final_params.npz').exists():candidates=[root]
    else:
        candidates=[p.parent for p in root.rglob('final_params.npz') if (p.parent/'config.json').exists()]
    matches=[]
    for path in candidates:
        config=json.loads((path/'config.json').read_text())
        if config.get('seed')!=seed or (kind!='auto' and config.get('ansatz')!=kind):continue
        matches.append((path,config))
    same=[x for x in matches if np.isclose(x[1]['V'],V,rtol=0,atol=1e-12)]
    if same:matches=same
    if kind=='auto' and any(c['ansatz']=='pfaffian' for _,c in matches):
        matches=[x for x in matches if x[1]['ansatz']=='pfaffian']
    if len(matches)!=1:raise ValueError(f'Need one source for seed={seed}, V={V:g}; found {len(matches)}. Point --anchor-source at its worker directory')
    return matches[0]


def prepare_pf_start(a,seed,V,target_config,source_dir):
    run=Path(target_config['run_dir']);run.mkdir(parents=True,exist_ok=True)
    initial=run/'pf_anchor_start.npz';audit_path=run/'conversion_audit.json'
    path,source_config=select_source(source_dir,seed,V,a['anchor_source_kind'])
    source_theta=read_params(path/'final_params.npz')
    source_summary={}
    if (path/'summary.json').exists():
        source_summary=json.loads((path/'summary.json').read_text())
        if source_summary.get('final_parameter_sha256',digest(source_theta))!=digest(source_theta):
            raise ValueError('Source parameters do not match their summary')
    provenance=dict(source_dir=str(path.resolve()),source_parameter_sha256=digest(source_theta),
                    pairing_rng_seed=branch_seed(a['rng_seed']+170003,seed),pairing_jitter_requested=a['pairing_jitter'])
    if initial.exists():
        old=json.loads(audit_path.read_text())
        if any(old.get(k)!=v for k,v in provenance.items()):raise ValueError('Anchor source or random-pair settings changed; use a new output directory')
        theta=read_params(initial)
        if digest(theta)!=old['initial_parameter_sha256']:raise ValueError('Saved Pf initialization is corrupt')
        return initial,old
    if not np.isclose(source_config['V'],V,rtol=0,atol=1e-12) and not a['allow_source_V_mismatch']:
        raise ValueError('Source V differs from first scan V; use --allow-source-V-mismatch explicitly')
    for key in ('t','t1','t2'):
        if not np.isclose(source_config[key],target_config[key],rtol=0,atol=1e-12):raise ValueError('Source Hamiltonian mismatch: '+key)
    sg,snf=runner.geometry(source_config);tg,tnf=runner.geometry(target_config)
    if snf!=tnf or not np.array_equal(sg.M,tg.M) or not np.allclose(sg.positions,tg.positions):
        raise ValueError('Source geometry/filling does not match the target')
    source=runner.make_trial(sg,snf,source_config);target=runner.make_trial(tg,tnf,target_config)
    exact,theta,audit=convert_to_full_pf(source,source_theta,target,a['pairing_jitter'],provenance['pairing_rng_seed'])
    checkpoint=path/'checkpoint.npz';states=None
    if checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as z:
            if 'sampler_occ' in z:states=z['sampler_occ'][:4].copy()
    if states is None:
        rng=np.random.default_rng(19973)
        states=np.array([np.sort(rng.choice(tg.Ns,tnf,False)) for _ in range(8)])
    left=source.logpsi(states,source_theta);right=target.logpsi(states,exact)
    valid=np.isfinite(left.real)&np.isfinite(right.real)
    if not np.any(valid):raise ValueError('No finite configurations available to verify Slater/Pf conversion')
    states=states[valid][:4];delta=(right-left)[valid][:4]
    amplitude_error=float(np.max(abs(np.exp(delta-delta[0])-1)))
    ls=source.local_energies(states,source_theta,V,chunk=4)
    lp=target.local_energies(states,exact,V,chunk=4)
    energy_error=float(np.max(abs(ls-lp)))
    if amplitude_error>1e-7 or energy_error>1e-6*max(1.,float(np.max(abs(ls)))):
        raise ValueError('Exact Slater/Pf conversion check failed')
    audit.update(provenance,source_V=source_config['V'],check_states=len(states),
        amplitude_ratio_error=amplitude_error,local_energy_error=energy_error,
        exact_state_preserved=bool(source.ansatz=='pfaffian' or a['pairing_jitter']==0),
        source_energy=source_summary.get('E'),source_energy_error=source_summary.get('E_error'),
        exact_embedded_parameter_sha256=digest(exact),initial_parameter_sha256=digest(theta))
    save_params(run/'exact_embedded_source.npz',exact)
    runner.write_json(audit_path,audit)
    save_params(initial,theta)
    source_status='' if audit['source_energy'] is None else f', source E={audit["source_energy"]:.9f}'
    if audit['source_energy_error'] is not None:source_status+=f' +/- {audit["source_energy_error"]:.3g}'
    print(f'[convert] {seed}: {source.ansatz} -> full Pf; exact check dE={energy_error:.3g}, pairing_jitter={audit["pairing_jitter"]:g}{source_status}',flush=True)
    return initial,audit


def main(argv=None):
    a=resolve(argv)
    if a['list_seeds']:
        for i,name in enumerate(a['seed_candidates']):print(f'{i}\t{name}')
        return
    if a['mode']!='mc' and a['mode']!='exact':raise ValueError('Unsupported mode')
    if a['ed']:raise ValueError('Use --mode exact for small-system checks; this workflow does not run a separate ED eigensolver')
    for key in ('L1','L2','chains','chunk_size','cg_maxiter','slater_eval_samples','eval_samples','sr_dual_max_rows'):
        if a[key]<1:raise ValueError(key+' must be positive')
    if not np.isfinite(a['pairing_jitter']) or a['pairing_jitter']<0:raise ValueError('pairing-jitter must be finite and nonnegative')
    if not np.isfinite(a['random_amplitude']) or a['random_amplitude']<=0:raise ValueError('random-amplitude must be finite and positive')
    if any(not np.isfinite(a[k]) or a[k]<=0 for k in ('cg_tol','sr_shift','max_step_norm','max_jacobian_mib')):
        raise ValueError('Solver tolerances, shifts, norm and memory limits must be finite and positive')
    if a['bfgs_depth'] is None:a['bfgs_depth']=10
    if a['bfgs_depth']<1 or a['max_backtracks']<0:raise ValueError('Invalid optimizer depth/backtracks')
    if not 0<a['min_ess_fraction']<=1:raise ValueError('min-ess-fraction must be in (0,1]')
    if a['pair_samples']<0 or a['pair_origins']<1:raise ValueError('Invalid pair measurement samples/origins')
    if not 0<a['sr_diagonal_floor']<=1:raise ValueError('sr-diagonal-floor must be in (0,1]')
    if min(a['burn'],a['eval_burn'])<0 or a['thin']<1:raise ValueError('Invalid sampler burn/thin')
    if a['sweep_size'] is not None and a['sweep_size']<1:raise ValueError('sweep-size must be positive')
    if a['eval_samples']%a['chains'] or a['slater_eval_samples']%a['chains']:raise ValueError('Evaluation samples must be multiples of chains')
    for stage in ('slater','anchor_pf','continuation'):point_schedule(a,stage)
    a['V_values']=runner.build_v_values(a)
    for key in ('V_min','V_max','V_step'):a[key]=None
    config=physical_config(a,a['seeds'][0],a['V_values'][0],'anchor_pf');g,nf=runner.geometry(config)
    if a['workflow']!='slater-only' and nf%2:raise ValueError('Pf requires even Nf')
    out=Path(a['output']).resolve();out.mkdir(parents=True,exist_ok=True);a['output']=str(out)
    settings=plain({k:v for k,v in a.items() if k not in ('resume','worker_config','list_seeds')})
    settings['workflow_format']=1
    if (out/'settings.json').exists():
        if not a['resume']:raise FileExistsError('Output already exists: use --resume or a new --output')
        check_settings(json.loads((out/'settings.json').read_text()),settings)
    runner.write_json(out/'settings.json',settings)
    runner.write_json(out/'runtime.json',dict(source_sha256=runner.source_hashes(config),python=sys.version))
    print(f'[geometry] {a["L1"]}x{a["L2"]} 72-site cells, Ns={g.Ns}, Nf={nf}; Slater periodic -> Pf unrestricted',flush=True)
    print(f'[scan] workflow={a["workflow"]}, direction={a["direction"]}, V={a["V_values"]}',flush=True)
    rows=[];slaters=[];completed=0
    total=len(a['seeds'])*(1 if a['workflow']=='slater-only' else len(a['V_values']))
    for seed in a['seeds']:
        anchor=a['V_values'][0];tag=f'V_{anchor:g}'.replace('.','p')
        source_dir=a.get('anchor_source')
        if a['workflow']!='pf-only':
            run=out/'anchor_slater'/tag/'slater'/seed/a['slater_optimizer']
            slater=physical_config(a,seed,anchor,'slater');slater['run_dir']=str(run)
            init=run/'slater_start.npz'
            if init.exists():
                diag=json.loads((run/'seed_diagnostics.json').read_text())
                counts=diag['occupations_per_k'];theta=read_params(init)
            else:
                run.mkdir(parents=True,exist_ok=True)
                q,counts,diag=seed_slater72(g,nf,a['L1'],a['L2'],seed,a['seed_amplitude'],a['jitter'],
                    a['random_amplitude'],slater['rng_seed'],a['random_k_mode'],a['lc_same_initialization'])
                slater['slater_occupations']=counts
                trial=runner.make_trial(g,nf,slater);theta=trial.pack(q)
                runner.write_json(run/'seed_diagnostics.json',diag);save_params(init,theta)
            slater.update(slater_occupations=counts,slater_total_k_indices=diag['total_k_indices'],
                warm_start=str(init),warm_start_V=anchor,warm_start_parameter_sha256=digest(theta),
                initialization_source='seeded 72-site Bloch Slater')
            row=run_worker(slater,a['resume']);slaters.append(row)
            runner.write_csv(out/'slater_anchors.csv',slaters)
            if row['steps_completed']<slater['steps']:
                print('[paused] finish this Slater anchor with --resume before starting Pf',flush=True);return
            if a['workflow']=='slater-only':
                completed+=1;continue
            source_dir=run
        previous=None
        for index,V in enumerate(a['V_values']):
            stage='anchor_pf' if index==0 else 'continuation'
            cfg=physical_config(a,seed,V,stage)
            run=out/f'V_{V:g}'.replace('.','p')/'pfaffian'/seed/a['optimizer'];cfg['run_dir']=str(run)
            if previous is None:
                initial,audit=prepare_pf_start(a,seed,V,cfg,source_dir)
                cfg.update(warm_start=str(initial),warm_start_V=V,
                    warm_start_parameter_sha256=audit['initial_parameter_sha256'],
                    initialization_source=audit['source_dir'])
            else:
                cfg.update(runner.continuation_source(previous),initialization_source=previous['run_dir'])
            row=run_worker(cfg,a['resume']);rows.append(row);previous=row
            runner.write_csv(out/'hybrid_scan.csv',[{k:v for k,v in r.items() if k!='notes'} for r in rows])
            if row['steps_completed']<cfg['steps']:
                print('[paused] resume this Pf point before advancing V',flush=True);return
            completed+=1;filled=int(24*completed/total)
            print('[scan progress] ['+'#'*filled+'-'*(24-filled)+f'] {100*completed/total:.1f}% ({completed}/{total})',flush=True)
    if rows:
        from unrestricted_observables import plot_scan
        plot_scan(out,rows)
    runner.write_json(out/'workflow.json',dict(workflow_format=1,status='complete',workflow=a['workflow'],
        slater_runs=[r['run_dir'] for r in slaters],pf_runs=[r['run_dir'] for r in rows]))
    print(f'[done] {out}/'+('slater_anchors.csv' if a['workflow']=='slater-only' else 'hybrid_scan.csv'),flush=True)


if __name__=='__main__':main()
