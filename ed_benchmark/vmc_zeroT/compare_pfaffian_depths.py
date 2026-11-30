#!/usr/bin/env python3
"""Compare Pfaffian finite-depth BFGS time, memory and final accuracy.

L1*L2 counts six-site primitive cells. ED is enabled automatically when the
fixed-N sector fits --max-exact-states. Each depth/RNG runs in a fresh process
from identical parameters; the ED reference is shared and built only once.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from math import comb, isfinite
import os
import platform
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def parser():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--depths',type=int,nargs='+',default=[2,5,10,20])
    p.add_argument('--rng-seeds',type=int,nargs='+',default=[2026])
    p.add_argument('--seed',default='random',help='Same physical initializer for every depth')
    p.add_argument('--L1',type=int,default=2); p.add_argument('--L2',type=int,default=2)
    p.add_argument('--filling',default='1/4'); p.add_argument('--nf',type=int)
    p.add_argument('--t',type=float,default=1.); p.add_argument('--t1',type=float,default=-.5)
    p.add_argument('--t2',type=float,default=.5)
    p.add_argument('--V-values',type=float,nargs='+',default=[3.5])
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--time-budget',type=float,help='TOTAL training seconds per depth/RNG, including resumed segments')
    p.add_argument('--samples',type=int,default=1024)
    p.add_argument('--eval-samples',type=int,default=4096)
    p.add_argument('--chains',type=int,default=16)
    p.add_argument('--burn',type=int,default=16); p.add_argument('--eval-burn',type=int,default=128)
    p.add_argument('--thin',type=int,default=2); p.add_argument('--chunk-size',type=int,default=128)
    p.add_argument('--learning-rate',type=float,default=.05)
    p.add_argument('--max-step-norm',type=float,default=.5)
    p.add_argument('--max-backtracks',type=int,default=6)
    p.add_argument('--min-ess-fraction',type=float,default=.3)
    p.add_argument('--backflow',choices=['none','bond'],default='bond')
    p.add_argument('--jastrow-shells',type=int,default=4)
    p.add_argument('--seed-amplitude',type=float,default=.09)
    p.add_argument('--jitter',type=float,default=.01)
    p.add_argument('--mode',choices=['mc','exact'],default='mc')
    p.add_argument('--ed',action=argparse.BooleanOptionalAction,default=None,
                   help='Default: auto-enable if the fixed-N basis fits the exact-state cap')
    p.add_argument('--max-exact-states',type=int,default=200000)
    p.add_argument('--ed-eigenpairs',type=int,default=4)
    p.add_argument('--blas-threads',type=int,default=1)
    p.add_argument('--output',type=Path,default=Path('results/pfaffian_depth_comparison'))
    p.add_argument('--resume',action='store_true',help='Inherit settings and continue unfinished checkpoints')
    return p


def resolve_arguments(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = parser(); a = vars(p.parse_args(argv))
    if a['resume']:
        path = a['output'].resolve()/'depth_settings.json'
        if not path.exists():
            raise FileNotFoundError(f'Cannot resume: {path} does not exist')
        saved = json.loads(path.read_text(encoding='utf-8'))
        options = {flag:action.dest for action in p._actions for flag in action.option_strings}
        explicit = {options[t.split('=',1)[0]] for t in argv if t.split('=',1)[0] in options}
        for key in a:
            if key not in explicit and key in saved:
                a[key] = saved[key]
        # Appending depths or RNG repeats keeps previous runs in the report.
        for key in ('depths','rng_seeds'):
            a[key] = list(dict.fromkeys(saved[key]+a[key]))
        a['output'] = Path(a['output'])
    for key in ('depths','rng_seeds','V_values'):
        a[key] = list(dict.fromkeys(a[key]))
    return a


def validate(a):
    for key in ('steps','samples','eval_samples','chains','thin','chunk_size','max_exact_states','ed_eigenpairs','blas_threads'):
        if a[key] < 1:
            raise ValueError(f'--{key.replace("_","-")} must be positive')
    if any(k<1 for k in a['depths']):
        raise ValueError('All --depths must be >=1')
    if min(a['burn'],a['eval_burn'],a['max_backtracks']) < 0:
        raise ValueError('Burn and backtrack counts must be nonnegative')
    if a['samples']%a['chains'] or a['eval_samples']%a['chains']:
        raise ValueError('Sample counts must be multiples of --chains')
    for key in ('learning_rate','max_step_norm'):
        if not isfinite(a[key]) or a[key] <= 0:
            raise ValueError(f'Invalid {key}')
    if a['time_budget'] is not None and (not isfinite(a['time_budget']) or a['time_budget']<=0):
        raise ValueError('--time-budget must be positive')
    if not 0 < a['min_ess_fraction'] <= 1 or a['jitter'] < 0 or not all(isfinite(v) for v in a['V_values']):
        raise ValueError('Invalid ESS fraction, jitter or V')


def check_settings(saved, current):
    mutable = {'output','depths','rng_seeds','steps','time_budget'}
    changed = [k for k,v in saved.items() if k not in mutable and current.get(k)!=v]
    if changed:
        raise ValueError(f'Resume changes incompatible settings: {", ".join(changed)}')
    if current['steps'] < saved['steps']:
        raise ValueError('Do not reduce --steps when resuming; use a new output directory')
    old,new = saved['time_budget'],current['time_budget']
    if (old is None)!=(new is None) or (old is not None and new<old):
        raise ValueError('Use a new output directory to switch budget mode or reduce the time budget')


def finished(row, steps, budget):
    return (row['steps_completed']>=steps or
            (budget is not None and row['training_seconds']>=budget))


def checkpoint_progress(path):
    """Read a checkpoint without pickle; legacy wall time comes from its CSV."""
    import numpy as np
    with np.load(path,allow_pickle=False) as z:
        step = int(z['step'])
        if 'elapsed_seconds' in z:
            return step,float(z['elapsed_seconds'])
    with (path.parent/'history.csv').open(newline='',encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if int(r['step'])<step]
    return step,float(rows[-1]['elapsed_seconds']) if rows else 0.


def verify_initial_states(rows):
    seen = {}
    for row in rows:
        key = (row['V'],row['rng_seed'])
        previous = seen.setdefault(key,row['initial_parameter_sha256'])
        if previous != row['initial_parameter_sha256']:
            raise AssertionError(f'Depths have different initial states at V={key[0]}, RNG={key[1]}')


def aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['V'],row['depth']),[]).append(row)
    metrics = ('E','E_per_site','E_minus_ED','E_minus_ED_per_site','variance','variance_per_site',
               'training_seconds','training_peak_rss_mib','training_peak_rss_increase_mib',
               'peak_bfgs_history_mib','peak_derivative_output_block_mib','steps_completed',
               'final_evaluation_seconds','total_process_seconds')
    result = []
    for (V,depth),runs in groups.items():
        row = dict(V=V,depth=depth,n_runs=len(runs),accuracy_source=runs[0]['final_evaluation'])
        for name in metrics:
            values = [float(r[name]) for r in runs if r.get(name) is not None and isfinite(float(r[name]))]
            row[name+'_mean'] = statistics.fmean(values) if values else None
            row[name+'_std_across_rng'] = statistics.stdev(values) if len(values)>1 else None
        row['E_best'] = min(r['E'] for r in runs)
        row['training_peak_rss_mib_max'] = max(r['training_peak_rss_mib'] for r in runs)
        result.append(row)
    return result


def make_figures(out, rows, grouped):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = []
    for V in dict.fromkeys(r['V'] for r in rows):
        selected = [r for r in rows if r['V']==V]
        stats = [r for r in grouped if r['V']==V]
        fig,axes = plt.subplots(1,4,figsize=(17,4.3))
        colors = {r['depth']:plt.get_cmap('tab10')(i%10) for i,r in enumerate(stats)}
        ed = all(r.get('E_ED') is not None for r in selected)
        labeled = set()
        for row in selected:
            with (Path(row['run_dir'])/'history.csv').open(newline='',encoding='utf-8') as f:
                trace = list(csv.DictReader(f))
            depth = row['depth']; reference = row.get('E_ED',0.)
            x = [float(t['elapsed_seconds']) for t in trace]
            y = [(float(t['E'])-reference)/row['Ns'] for t in trace]
            label = f'K={depth}' if depth not in labeled else None
            axes[0].plot(x,y,color=colors[depth],alpha=.75,label=label)
            axes[0].scatter([row['training_seconds']],[(row['E']-reference)/row['Ns']],
                            color=colors[depth],marker='x')
            labeled.add(depth)
        axes[0].set(xlabel='Cumulative training time (s)',ylabel='(E - ED) / site' if ed else 'E / site')
        axes[0].legend(fontsize=8)
        positions = list(range(len(stats))); depths = [str(s['depth']) for s in stats]
        metric = 'E_minus_ED_per_site' if ed else 'E_per_site'
        for ax,name,ylabel in ((axes[1],metric,'Final (E - ED) / site' if ed else 'Final E / site'),
                              (axes[2],'training_peak_rss_mib','Training peak RSS (MiB)'),
                              (axes[3],'training_seconds','Training time (s)')):
            mean = [s[name+'_mean'] for s in stats]
            error = [s[name+'_std_across_rng'] or 0. for s in stats]
            has_spread = any(s[name+'_std_across_rng'] is not None for s in stats)
            ax.bar(positions,mean,yerr=error if has_spread else None,
                   color=[colors[s['depth']] for s in stats],capsize=3 if has_spread else 0)
            ax.set(xlabel='BFGS restart depth K',ylabel=ylabel,xticks=positions,xticklabels=depths)
        for ax in axes:
            ax.grid(alpha=.2,axis='y')
        fig.suptitle(f'Pfaffian, V={V:g}; curves: training estimates; x: independent final evaluation')
        fig.tight_layout()
        name = f'depth_comparison_V_{V:.12g}'.replace('.','p')+'.png'
        fig.savefig(out/name,dpi=160); plt.close(fig); figures.append(name)
    return figures


def write_report(out, rows, grouped, figures, settings):
    lines = ['# Pfaffian BFGS depth comparison','',
        f"L1={settings['L1']}, L2={settings['L2']}; initializer={settings['seed']}; "
        f"depths={settings['depths']}; RNG seeds={settings['rng_seeds']}.",'',
        'Depth K is the number of accepted BFGS steps before a restart. '
        'All depths for the same V/RNG start from the same parameter array and sampling RNG.',
        'One shared ED reference is built per V. Each optimization runs in a fresh process.',
        'Final energies refer to the last iterate, evaluated independently of training.', '',
        '| V | K | RNG runs | training s (mean) | peak RSS MiB (mean) | BFGS history MiB (mean) | final E (mean) | E-ED (mean) | variance/site (mean) |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(value):
        return '-' if value is None else f'{value:.8g}'
    for r in grouped:
        lines.append('| '+' | '.join([fmt(r['V']),str(r['depth']),str(r['n_runs']),
            fmt(r['training_seconds_mean']),fmt(r['training_peak_rss_mib_mean']),
            fmt(r['peak_bfgs_history_mib_mean']),fmt(r['E_mean']),
            fmt(r['E_minus_ED_mean']),fmt(r['variance_per_site_mean'])])+' |')
    lines += ['', 'CSV files: `depth_runs.csv` (individual runs), `depth_summary.csv` (means and across-RNG standard deviations).','',
        'Across-RNG standard deviation measures optimization/initialization variability; '
        'it is distinct from the independent final MC error. With one RNG, this spread is unavailable.',
        'When ED is enabled, final energy/variance are exact fixed-N sums. '
        'Without ED, the final measurement uses a fresh MC chain; variance is a diagnostic, not a known error to the exact ground state.',
        'Training time includes sampling, gradients, BFGS, line search, and checkpoint IO. '
        'ED setup and final measurement are timed separately. Memory is whole-process RSS, not only BFGS vectors.',
        'A time budget is cumulative across resumes and checked between complete steps; '
        'one step can exceed the remaining budget. The step limit can also stop a run first.',
        'MC training curves can fluctuate below ED; the final x markers use independent/exact measurements. '
        'Compare multiple RNG seeds and sufficient optimization before interpreting an optimal depth.','']
    for name in figures:
        lines += [f'![Depth comparison]({name})','']
    (out/'depth_report.md').write_text('\n'.join(lines),encoding='utf-8')


def main(argv=None):
    a = resolve_arguments(argv); validate(a)
    # Set before importing NumPy/SciPy, including in fresh child processes.
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(a['blas_threads'])
    import time
    import numpy as np
    import run_unrestricted_vmc as runner
    defaults = vars(runner.parser().parse_args([]))
    shared = dict(defaults,**{k:v for k,v in a.items() if k in defaults})
    shared.update(ansatz='pfaffian',optimizer='bfgs',rng_seed=a['rng_seeds'][0],seed=a['seed'])
    g,nf = runner.geometry(shared)
    trial = runner.FullSpaceTrial(g,nf,'pfaffian',a['backflow']=='bond',a['jastrow_shells'])
    for seed in a['rng_seeds']:
        trial.initialize(a['seed'],a['seed_amplitude'],a['jitter'],seed)
    use_ed = a['ed'] if a['ed'] is not None else comb(g.Ns,nf)<=a['max_exact_states']
    if a['mode']=='exact':
        use_ed = True
    if use_ed and comb(g.Ns,nf)>a['max_exact_states']:
        raise ValueError('ED dimension exceeds --max-exact-states; use --no-ed or a smaller system')
    shared['ed'] = use_ed
    out = a['output'].resolve(); out.mkdir(parents=True,exist_ok=True)
    settings = {k:(str(v) if isinstance(v,Path) else v) for k,v in a.items() if k!='resume'}
    settings['ed_effective'] = use_ed
    settings_path = out/'depth_settings.json'
    if settings_path.exists():
        if not a['resume']:
            raise FileExistsError('Output exists; use --resume or choose a new --output')
        saved = json.loads(settings_path.read_text(encoding='utf-8')); check_settings(saved,settings)
        if saved != settings:
            audit_path = out/'depth_settings_history.json'
            audit = json.loads(audit_path.read_text()) if audit_path.exists() else []
            audit.append(dict(previous=saved,current=settings)); runner.write_json(audit_path,audit)
    runner.write_json(settings_path,settings)
    import scipy
    runtime_path = out/'depth_runtime.json'
    if a['resume'] and runtime_path.exists():
        audit_path = out/'depth_runtime_history.json'
        audit = json.loads(audit_path.read_text()) if audit_path.exists() else []
        audit.append(json.loads(runtime_path.read_text())); runner.write_json(audit_path,audit)
    runner.write_json(runtime_path,dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
        platform=platform.platform(),blas_threads=a['blas_threads'],
        source_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in
            ('compare_pfaffian_depths.py','run_unrestricted_vmc.py','unrestricted_ansatz.py')}))
    print(f'[depth comparison] Ns={g.Ns}, Nf={nf}, depths={a["depths"]}, '
          f'ED={use_ed}, BLAS threads={a["blas_threads"]}',flush=True)
    rows = []
    for V in a['V_values']:
        tag = f'V_{V:.12g}'.replace('.','p')
        reference = out/'references'/tag
        if use_ed and not (reference/'summary.json').exists():
            runner.prepare_reference(shared,V,reference)
        for seed in a['rng_seeds']:
            for depth in a['depths']:
                run = out/tag/f'depth_{depth}'/f'rng_{seed}'; run.mkdir(parents=True,exist_ok=True)
                row = json.loads((run/'summary.json').read_text()) if (run/'summary.json').exists() else None
                if not (a['resume'] and row is not None and finished(row,a['steps'],a['time_budget'])):
                    config = {k:(str(v) if isinstance(v,Path) else v) for k,v in shared.items()}
                    config.update(V=V,bfgs_depth=depth,rng_seed=seed,run_dir=str(run),resume=a['resume'],
                        reference=str(reference) if use_ed else None,steps=a['steps'],time_budget=a['time_budget'])
                    if a['resume'] and (run/'checkpoint.npz').exists() and a['time_budget'] is not None:
                        previous_step,elapsed = checkpoint_progress(run/'checkpoint.npz')
                        remaining = max(0.,a['time_budget']-elapsed)
                        if remaining == 0.:
                            # Finish measurement without granting a fresh budget.
                            config.update(steps=previous_step,time_budget=None)
                        else:
                            config['time_budget'] = remaining
                    runner.write_json(run/'config.json',config)
                    start = time.perf_counter()
                    with (run/'run.log').open('a' if a['resume'] else 'w',encoding='utf-8') as log:
                        proc = subprocess.Popen([sys.executable,str(HERE/'run_unrestricted_vmc.py'),
                            '--worker-config',str(run/'config.json')],stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,text=True)
                        for line in proc.stdout:
                            print(f'[K={depth}, RNG={seed}] {line}',end='',flush=True)
                            log.write(line); log.flush()
                        exit_code = proc.wait()
                    timing_path = run/'process_timing.json'
                    timing = json.loads(timing_path.read_text()) if a['resume'] and timing_path.exists() else {'total_process_seconds':0.,'invocations':0,'failed_invocations':0}
                    timing['total_process_seconds'] += time.perf_counter()-start; timing['invocations'] += 1
                    timing['failed_invocations'] = timing.get('failed_invocations',0)+int(exit_code!=0)
                    runner.write_json(timing_path,timing)
                    if exit_code:
                        raise RuntimeError(f'Depth {depth}, RNG {seed} failed; see {run}/run.log; use --resume')
                    row = json.loads((run/'summary.json').read_text())
                    if not finished(row,a['steps'],a['time_budget']):
                        raise RuntimeError('Worker stopped before either requested limit; inspect run.log')
                timing_path = run/'process_timing.json'
                timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
                row.update(depth=depth,rng_seed=seed,run_dir=str(run),variance_per_site=row['variance']/g.Ns,
                    total_process_seconds=timing.get('total_process_seconds'),requested_steps=a['steps'],
                    total_time_budget=a['time_budget'],budget_overrun_seconds=0. if a['time_budget'] is None
                        else max(0.,row['training_seconds']-a['time_budget']),
                    stop_reason='steps' if row['steps_completed']>=a['steps'] else 'time_budget')
                rows.append(row); verify_initial_states(rows)
                grouped = aggregate(rows)
                runner.write_csv(out/'depth_runs.csv',[{k:v for k,v in r.items() if k!='notes'} for r in rows])
                runner.write_csv(out/'depth_summary.csv',grouped)
                print(f'[result] K={depth}, RNG={seed}, E={row["E"]:.10f}, '
                      f'train={row["training_seconds"]:.2f}s, RSS={row["training_peak_rss_mib"]:.2f} MiB',flush=True)
    grouped = aggregate(rows)
    figures = make_figures(out,rows,grouped)
    write_report(out,rows,grouped,figures,settings)
    print(f'[done] {out}/depth_report.md',flush=True)


if __name__=='__main__':
    main()
