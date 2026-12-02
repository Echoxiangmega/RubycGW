#!/usr/bin/env python3
"""Independent periodic72 Pfaffian sweep with four-stage stepped LR decay."""
import sys
import run_unrestricted_vmc as runner
from run_periodic72_vscan import production_parser as base_production_parser
from periodic72_ansatz import seed_candidates
from periodic72_decay_schedule import DECAY_DEFAULTS, SCHEDULE

BASE_RESOLVE = runner.resolve_arguments


def production_parser():
    p = base_production_parser()
    p.description = __doc__
    p.add_argument('--lr-decay-parts', type=int, default=5,
                   help='Number of LR segments in each of stages 2 and 3')
    p.add_argument('--lr-decay-factor', type=float, default=.8409,
                   help='LR multiplier at each internal segment boundary')
    p.set_defaults(**DECAY_DEFAULTS, direction='down', default_v_range=[1.5, 3.5, .2],
                   eval_samples=16384)
    for action in p._actions:
        if action.dest == 'schedule':
            action.choices = [SCHEDULE]
    return p


def resolve_decay_arguments(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # The shared resolver infers legacy schedules from explicit stage flags.
    # Pin this entry's architecture before that inference and on resume.
    if not any(token.split('=', 1)[0] == '--schedule' for token in argv):
        argv.extend(['--schedule', SCHEDULE])
    return BASE_RESOLVE(argv)


def main():
    if '--list-seeds' in sys.argv:
        a = production_parser().parse_args()
        for i, name in enumerate(seed_candidates(a.seeds, a.random_seeds)):
            print(f'{i}\t{name}')
        return
    runner.parser = production_parser
    runner.resolve_arguments = resolve_decay_arguments
    runner.main(result_name='decay_branch_scan')


if __name__ == '__main__':
    main()
