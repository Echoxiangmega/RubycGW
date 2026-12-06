#!/usr/bin/env python3
"""72-site Bloch Slater only: continue each seed through the requested V scan.

The orbital occupations in each supercell momentum block are fixed for a
seed throughout its scan. Jastrow/backflow can mix physical block occupations.
"""
import json
from pathlib import Path
import sys

import numpy as np

import run_slater72_fullpf_vscan as hybrid
import run_unrestricted_vmc as runner
from hybrid_pf_schedule import point_schedule
from slater72_pretrain import seed_slater72


CONTINUATION_DEFAULTS = dict(
    iter=100, switch1=30, switch2=65, switch3=85,
    samples_early=1024, samples_late=2048, samples_transition=4096,
    samples_refine=8192,
    lr=.020, lr_mid=.012, lr_transition=.007, lr_refine=.0035,
    shift=.10, shift_mid=.05, shift_transition=.05, shift_refine=.03)


def parser():
    p = hybrid.parser()
    for key, default in CONTINUATION_DEFAULTS.items():
        p.add_argument('--slater-cont-' + key.replace('_', '-'),
                       type=type(default), default=default)
    return p


def continuation_schedule(a):
    options = dict(a)
    for key in CONTINUATION_DEFAULTS:
        options['slater_' + key] = a['slater_cont_' + key]
    schedule = point_schedule(options, 'slater')
    schedule.update(point_role='continuation', workflow_stage='slater_continuation')
    return schedule


def check_scan_extension(saved, current):
    old_values = saved.get('V_values')
    new_values = current['V_values']
    if old_values != new_values:
        if (not isinstance(old_values, list) or
                len(new_values) <= len(old_values) or
                new_values[:len(old_values)] != old_values):
            raise ValueError('Resume may only append V points after the existing scan; '
                             'keep the old V list as an exact prefix')
    # Array listings can change between submissions. Only the selected seed
    # (``seeds``), rather than its index or the unused candidates, determines
    # the Slater branch. Keep checking all actual physics and schedule inputs.
    listing_keys = ('preset_seeds', 'seed_candidates', 'seed_index')
    comparable = dict(current, V_values=old_values)
    for key in listing_keys:
        if key in saved:
            comparable[key] = saved[key]
    hybrid.check_settings(saved, comparable)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not any(x == '--output' or x.startswith('--output=') for x in argv):
        # On resume, specify the same output explicitly (or preserve this default).
        preview = parser().parse_args(argv)
        argv += ['--output', str(Path(f'results/slater72_only_{preview.L1}x{preview.L2}') / preview.direction)]
    if not any(x == '--workflow' or x.startswith('--workflow=') for x in argv):
        argv += ['--workflow', 'slater-only']
    a = hybrid.resolve(argv, parser_factory=parser)
    if a['workflow'] != 'slater-only':
        raise ValueError('This script only supports --workflow slater-only')
    if a['list_seeds']:
        for index, seed in enumerate(a['seed_candidates']):
            print(f'{index}\t{seed}')
        return
    if a['scan_mode'] != 'continuation':
        raise ValueError('Only continuation scans are supported')
    if any(n % a['chains'] for n in (a['slater_eval_samples'], *(
            a['slater_samples_'+key] for key in ('early','late','transition','refine')),
            *(a['slater_cont_samples_'+key] for key in ('early','late','transition','refine')))):
        raise ValueError('Slater training/evaluation samples must be multiples of chains')
    point_schedule(a, 'slater')
    continuation_schedule(a)
    values = runner.build_v_values(a)
    a['V_values'] = values
    for key in ('V_min','V_max','V_step'):
        a[key] = None
    first = hybrid.physical_config(a, a['seeds'][0], values[0], 'slater')
    g, nf = runner.geometry(first)
    out = Path(a['output']).resolve()
    out.mkdir(parents=True, exist_ok=True)
    a['output'] = str(out)
    settings = hybrid.plain({k: v for k, v in a.items() if k not in
                             ('resume', 'worker_config', 'list_seeds')})
    settings['workflow_format'] = 1
    settings['slater_only_scan'] = True
    settings_file = out / 'settings.json'
    if settings_file.exists():
        if not a['resume']:
            raise FileExistsError(f'Output exists: use --resume or another --output: {out}')
        check_scan_extension(json.loads(settings_file.read_text()), settings)
    runner.write_json(settings_file, settings)
    print(f'[geometry] {a["L1"]}x{a["L2"]} 72-site cells, Ns={g.Ns}, Nf={nf}; Slater only', flush=True)
    print(f'[scan] direction={a["direction"]}, V={values}, chains={a["chains"]}', flush=True)
    print(f'[schedule] anchor={a["slater_iter"]} steps; continuation={a["slater_cont_iter"]} steps/V', flush=True)
    rows = []
    total = len(a['seeds']) * len(values)
    completed = 0
    for seed in a['seeds']:
        counts = None
        previous = None
        for v_index, V in enumerate(values):
            run = out / f'V_{V:g}'.replace('.', 'p') / 'slater' / seed / a['slater_optimizer']
            config = hybrid.physical_config(a, seed, V, 'slater')
            config['run_dir'] = str(run)
            if v_index:
                config.update(continuation_schedule(a))
                config['samples'] = config['phase_samples'][0]
            if v_index == 0:
                initial = run / 'slater_start.npz'
                diagnostics = run / 'seed_diagnostics.json'
                if initial.exists():
                    diag = json.loads(diagnostics.read_text())
                    counts = diag['occupations_per_k']
                    theta = hybrid.read_params(initial)
                else:
                    run.mkdir(parents=True, exist_ok=True)
                    q, counts, diag = seed_slater72(g, nf, a['L1'], a['L2'], seed,
                        a['seed_amplitude'], a['jitter'], a['random_amplitude'],
                        config['rng_seed'], a['random_k_mode'], a['lc_same_initialization'])
                    config['slater_occupations'] = counts
                    theta = runner.make_trial(g, nf, config).pack(q)
                    runner.write_json(diagnostics, diag)
                    hybrid.save_params(initial, theta)
                config.update(warm_start=str(initial), warm_start_V=V,
                    warm_start_parameter_sha256=hybrid.digest(theta),
                    initialization_source='seeded 72-site Bloch Slater')
                print(f'[blocks] seed={seed}, n(k)={counts}, total K={diag["total_k_indices"]}', flush=True)
            else:
                config.update(runner.continuation_source(previous),
                              initialization_source=previous['run_dir'])
            config.update(slater_occupations=counts,
                slater_total_k_indices=diag['total_k_indices'])
            row = hybrid.run_worker(config, a['resume'])
            rows.append(row)
            runner.write_csv(out / 'slater_scan.csv', rows)
            if row['steps_completed'] < config['steps']:
                print('[paused] resume this Slater point before advancing V', flush=True)
                return
            previous = row
            completed += 1
            filled = int(24 * completed / total)
            print('[scan progress] [' + '#' * filled + '-' * (24 - filled) +
                f'] {100 * completed / total:.1f}% ({completed}/{total})', flush=True)
    runner.write_json(out / 'workflow.json', dict(status='complete', workflow='slater-only-scan',
        slater_runs=[row['run_dir'] for row in rows]))
    print(f'[done] {out}/slater_scan.csv', flush=True)


if __name__ == '__main__':
    main()
