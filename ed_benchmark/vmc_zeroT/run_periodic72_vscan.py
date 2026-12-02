#!/usr/bin/env python3
"""V sweep of L1 x L2 translation-encoded 72-site Ruby supercells.

Default: number-projected Pfaffian, SR with automatic Woodbury/CG selection,
three-stage or optional four-stage schedules and independent final observables.
L1=L2=2 gives 288 sites, equal to the historical ring3 4x4 physical torus.
"""
import sys
import run_unrestricted_vmc as runner
from periodic72_ansatz import PRESET_SEEDS,seed_candidates
BASE_PARSER = runner.parser


def production_parser():
    p = BASE_PARSER()
    p.description = __doc__
    p.set_defaults(geometry='periodic72',L1=2,L2=2,ansatz='pfaffian',optimizer='sr',
        seeds=PRESET_SEEDS,measure_orders=True,steps=100,samples=1024,
        schedule='three-stage',scan_mode='continuation',default_v_range=[.5,3.5,.2],
        eval_samples=8192,sr_solver='auto',sr_dual_max_rows=4096,output=None)
    for action in p._actions:
        if action.dest in ('L1','L2'):
            action.help = 'Repeat count of 72-site supercells; Ns=72*L1*L2'
        elif action.dest == 'ansatz':
            action.choices = ['pfaffian']
        elif action.dest == 'geometry':
            action.choices = ['periodic72']
    p.add_argument('--random-seeds',type=int,default=20,help='Number of EXTRA reproducible random branches; 0 keeps only presets')
    p.add_argument('--random-kind',choices=['mixed','normal','pair'],default='mixed',
        help='mixed alternates random Slater starts and starts with additional virtual pairing')
    p.add_argument('--random-amplitude',type=float,default=.5,
        help='Orbital/pairing randomization strength for extra random branches; presets use seed-amplitude')
    p.add_argument('--seed-index',type=int,help='Run only this zero-based index in presets + extra random seeds')
    p.add_argument('--list-seeds',action='store_true',help='Print seed indices and exit before building geometry')
    return p


def main():
    if '--list-seeds' in sys.argv:
        a = production_parser().parse_args()
        for i,name in enumerate(seed_candidates(a.seeds,a.random_seeds)):
            print(f'{i}\t{name}')
        return
    # Keep worker subprocesses on the shared driver; geometry selects the
    # periodic implementation from the serialized config without monkeypatches.
    runner.parser = production_parser
    runner.main(result_name='branch_scan')


if __name__ == '__main__':
    main()
