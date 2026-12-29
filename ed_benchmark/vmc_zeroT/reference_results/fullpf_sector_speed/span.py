"""Compare projected correction intervals on frozen raw inputs at fixed hop count."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import time

from fullpf_periodic_projection import lift, periodic_trial, quotient, restrict
from fullpf_projected_sampler import ProjectedSampler
from fullpf_stats import energy_diagnostics
import run_fullpf_vap as vap


def sample(t, th, sector, v, seed, span, count, burn):
    chains = 32
    sampler = ProjectedSampler(t, sector, seed, chains, micro=55, global_probability=.01,
                               balanced_probability=.4, raw_burn=64, correction_span=span)
    start = time.process_time()
    clock = time.perf_counter()
    occ, logs, stats = sampler.draw(th, count, burn, 2)
    draw_cpu = time.process_time() - start
    draw_wall = time.perf_counter() - clock
    local, info = vap.validation_values(t, th, sector, v, occ, logs, 64, 0, seed)
    cpu = time.process_time() - start
    wall = time.perf_counter() - clock
    diag = energy_diagnostics(local, chains)
    ess = diag.get('energy_ess_estimate')
    return dict(Ns=t.g.Ns, seed=seed, samples=count, images=len(sector.coeff),
                unique=info['unique'], draw_cpu_s=draw_cpu, draw_wall_s=draw_wall,
                total_cpu_s=cpu, total_wall_s=wall, E_per_site=local.real.mean()/t.g.Ns,
                chain_error_per_site=diag.get('energy_chain_error', 0.)/t.g.Ns,
                energy_ess_per_cpu_s=ess/cpu if ess is not None else None, **stats, **diag)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--samples', type=int, default=2048)
    parser.add_argument('--seeds', type=int, nargs='+', default=[111751, 256772, 421301])
    args = parser.parse_args()
    if args.samples < 128 or args.samples % 32:
        parser.error('Require at least four full frames of 32 chains')
    with args.output.open('x', newline='') as f:
        writer = None
        for n, q in [(144, '0,1/2'), (288, '5/6,1/3')]:
            raw = Path(__file__).resolve().parent / f'raw{n}'
            t, theta, cfg, sha = vap.read_start(raw, 3)
            t.global_probability = .01
            t.balanced_probability = .4
            t.global_filter = t.local_filter = False
            p = periodic_trial(t, cfg)
            th = lift(t, p, restrict(t, p, theta))
            sector = quotient(p, vap.projectors(t.g, q, 'lg_A1'))
            sample(t, th, sector, cfg['V'], 99, 1, 32, 2)
            for k, seed in enumerate(args.seeds):
                hops = None
                for span in ((1, 2) if k % 2 == 0 else (2, 1)):
                    r = sample(t, th, sector, cfg['V'], seed, span, args.samples, 48)
                    r.update(q=q, raw_sha=sha)
                    if hops is not None and r['raw_hops'] != hops:
                        raise AssertionError('Raw hop budgets differ')
                    hops = r['raw_hops']
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(r), lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(r)
                    f.flush()
                    print(n, seed, span, r['total_cpu_s'], r['energy_ess_per_cpu_s'],
                          r['energy_split_rhat'], flush=True)


if __name__ == '__main__':
    main()
