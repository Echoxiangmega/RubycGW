#!/usr/bin/env python3
"""Rank Pf or Slater states across seeds; optionally compare with Slater anchors.

Input: the directory containing seed_* directories from the Slater72/full-Pf
workflow, for example results/3slater72_fullpf_2x1/continuation/down.
Uses saved summary.json/config.json only; never resamples or retrains.
"""
import argparse
import csv
import json
import math
from pathlib import Path


def finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else math.nan
    except (ValueError, TypeError):
        return math.nan


def read_runs(root):
    rows = []
    paths = sorted(root.glob('seed_*/**/summary.json'))
    if not paths:
        paths = sorted(root.glob('V_*/**/summary.json'))  # Single-seed workflow root.
    for path in paths:
        config_path = path.with_name('config.json')
        if not config_path.exists():
            continue
        summary = json.loads(path.read_text())
        config = json.loads(config_path.read_text())
        if config.get('ansatz') not in ('pfaffian', 'slater'):
            continue
        if int(summary.get('steps_completed', -1)) < int(config['steps']):
            print(f'[skip incomplete] {path.parent}')
            continue
        e, err = finite(summary.get('E')), finite(summary.get('E_error'))
        if not math.isfinite(e) or not math.isfinite(err) or err < 0:
            print(f'[skip invalid independent energy] {path.parent}')
            continue
        row = dict(seed=str(config['seed']), ansatz=config['ansatz'], V=float(config['V']),
            E=e, E_error=err, E_per_site=e/int(summary['Ns']), Ns=int(summary['Ns']),
            Nf=int(summary['Nf']), samples=int(config['eval_samples']),
            run_dir=str(path.parent.resolve()))
        for key in ('J_same_mean', 'J_same_mean_error', 'J_opposite_mean',
                    'J_opposite_mean_error', 'S_LC_same', 'S_LC_opposite',
                    'CO_ps_xy_qmax', 'CO_ps_xy_q1', 'CO_ps_xy_q2',
                    'S_CO_E_over_Ntriangle', 'pair_s_far_real',
                    'pair_s_far_error', 'pair_dplus_far_real', 'pair_dplus_far_error'):
            row[key] = finite(summary.get(key))
        row['_config'] = config
        rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row if not key.startswith('_')))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows([{key: row.get(key, '') for key in keys} for row in rows])


def check_physics(rows):
    for V in sorted({r['V'] for r in rows}):
        group = [r for r in rows if r['V'] == V]
        def physical(r):
            c = r['_config']
            return (r['Ns'], r['Nf'], c.get('geometry'), c.get('L1'), c.get('L2'),
                    *(c.get(k) for k in ('t', 't1', 't2')))
        if len({physical(r) for r in group}) != 1:
            raise ValueError(f'Incompatible physical geometry, filling or hopping at V={V:g}')


def summarize(rows, tie_sigma, ansatz='pfaffian'):
    winners = []
    for V in sorted({r['V'] for r in rows}, reverse=True):
        group = sorted((r for r in rows if r['V'] == V and r['ansatz'] == ansatz),
                       key=lambda r: r['E'])
        if not group:
            print(f'[skip V={V:g}] no completed {ansatz} endpoint')
            continue
        slaters = (sorted((r for r in rows if r['V'] == V and r['ansatz'] == 'slater'),
                          key=lambda r: r['E']) if ansatz == 'pfaffian' else [])
        best = group[0]
        runner_up = group[1] if len(group) > 1 else None
        gap = runner_up['E'] - best['E'] if runner_up else math.nan
        combined = math.hypot(best['E_error'], runner_up['E_error']) if runner_up else math.nan
        slater = slaters[0] if slaters else None
        pf_minus_slater = best['E'] - slater['E'] if slater else math.nan
        baseline_error = math.hypot(best['E_error'], slater['E_error']) if slater else math.nan
        comparison = ('no_slater_reference' if not slater else
                      'Pf_lower' if pf_minus_slater < -tie_sigma*baseline_error else
                      'Pf_higher' if pf_minus_slater > tie_sigma*baseline_error else 'unresolved')
        w = dict(V=V, seed=best['seed'], ansatz=best['ansatz'], E=best['E'],
                 E_error=best['E_error'], E_per_site=best['E_per_site'],
                 number_of_candidates=len(group), runner_up_seed=runner_up['seed'] if runner_up else '',
                 runner_up_ansatz=runner_up['ansatz'] if runner_up else '',
                 energy_gap=gap, combined_error=combined,
                 gap_in_sigma=gap/combined if combined > 0 else math.nan,
                 energy_ranking='resolved' if runner_up and gap > tie_sigma*combined else 'unresolved',
                 best_slater_seed=slater['seed'] if slater else '',
                 best_slater_E=slater['E'] if slater else math.nan,
                 best_slater_E_error=slater['E_error'] if slater else math.nan,
                 pf_minus_best_slater=pf_minus_slater,
                 pf_slater_combined_error=baseline_error,
                 pf_vs_slater=comparison,
                 run_dir=best['run_dir'])
        for key in ('J_same_mean','J_same_mean_error','J_opposite_mean',
                    'J_opposite_mean_error','S_LC_same','S_LC_opposite',
                    'CO_ps_xy_qmax','CO_ps_xy_q1','CO_ps_xy_q2',
                    'S_CO_E_over_Ntriangle','pair_s_far_real','pair_s_far_error',
                    'pair_dplus_far_real','pair_dplus_far_error'):
            w[key] = best[key]
        winners.append(w)
    return winners


def plot(root, rows, winners):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = root / 'analysis'
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, constrained_layout=True)
    by_branch = sorted({(r['seed'], r['ansatz']) for r in rows})
    for seed, ansatz in by_branch:
        rr = sorted((r for r in rows if (r['seed'], r['ansatz']) == (seed, ansatz)),
                    key=lambda r: r['V'])
        ls = '--' if ansatz == 'slater' else '-'
        color = '0.5' if ansatz == 'slater' else None
        axes[0, 0].errorbar([r['V'] for r in rr], [r['E_per_site'] for r in rr],
                            yerr=[r['E_error']/r['Ns'] for r in rr],
                            fmt='o', ls=ls, ms=3, lw=.8, label=f'{seed}/{ansatz}', color=color,
                            alpha=.65)
    for ax, key, title in ((axes[0, 1], 'J_same_mean','LC same mean'),
                            (axes[1, 0], 'J_opposite_mean','LC opposite mean'),
                            (axes[1, 1], 'CO_ps_xy_qmax','In-plane pseudospin CO peak')):
        valid = [r for r in winners if math.isfinite(r[key])]
        if valid:
            ax.plot([r['V'] for r in valid], [r[key] for r in valid], 'ko-')
        ax.set_ylabel(title)
        ax.grid(alpha=.2)
    axes[0, 0].set_ylabel('Independent final E / site')
    axes[0, 0].grid(alpha=.2)
    if len(by_branch) <= 16:
        axes[0, 0].legend(fontsize=6, ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel('V')
    fig.savefig(output / 'candidate_energy_and_winner_orders.png', dpi=180)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True,
                   help='Directory holding seed_* subdirectories (continuation/down, for example)')
    p.add_argument('--tie-sigma', type=float, default=2.,
                   help='Energy gap must exceed this many combined error bars to resolve runner-up')
    p.add_argument('--expected-seeds', type=int, help='Warn if fewer seed directories have completed results')
    p.add_argument('--rank-ansatz', choices=('pfaffian', 'slater'), default='pfaffian',
                   help='Which trained ansatz to rank; Slater anchors stay a separate baseline for Pf')
    args = p.parse_args(argv)
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        p.error(f'No result directory: {root}')
    if args.tie_sigma <= 0:
        p.error('--tie-sigma must be positive')
    rows = read_runs(root)
    if not rows:
        raise FileNotFoundError(f'No completed worker summary.json under {root}/seed_*')
    check_physics(rows)
    seeds = {r['seed'] for r in rows if r['ansatz'] == args.rank_ansatz}
    if args.expected_seeds is not None and len(seeds) < args.expected_seeds:
        print(f'[incomplete {args.rank_ansatz} seeds] found {len(seeds)} of expected {args.expected_seeds}')
    output = root / 'analysis'
    output.mkdir(exist_ok=True)
    rows.sort(key=lambda r: (-r['V'], r['E']))
    write_csv(output / 'all_candidates.csv', rows)
    winners = summarize(rows, args.tie_sigma, args.rank_ansatz)
    if not winners:
        raise ValueError(f'No completed {args.rank_ansatz} endpoints')
    write_csv(output / 'lowest_energy_by_V.csv', winners)
    plot(root, rows, winners)
    for w in winners:
        comparison = f'; vs best Slater: {w["pf_vs_slater"]}' if args.rank_ansatz == 'pfaffian' else ''
        print(f'V={w["V"]:g}: lowest {args.rank_ansatz} E={w["E"]:.7g} +/- {w["E_error"]:.2g} '
              f'({w["seed"]}/{w["ansatz"]}); runner-up {w["runner_up_seed"]}/'
              f'{w["runner_up_ansatz"]}, {w["energy_ranking"]}{comparison}')
    print(f'[saved] {output}')
    print('[note] This ranks optimized candidates at each V; it does not prove the exact ground state or long-range order.')


if __name__ == '__main__':
    main()
