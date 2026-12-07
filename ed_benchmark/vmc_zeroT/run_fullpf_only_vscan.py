#!/usr/bin/env python3
"""Full real-space number-projected Pfaffian V scan (no supercell translations).

L1 and L2 count 72-site geometric cells; 2x2 gives the historical 288-site torus.
The 72-site geometry does not constrain the full physical-site pairing matrix.
Each branch starts directly as a Pfaffian, then continues its Pf parameters in V.
"""
import sys

import run_unrestricted_vmc as runner
from periodic72_ansatz import seed_candidates
from periodic72_decay_schedule import DECAY_DEFAULTS, SCHEDULE

BASE_PARSER = runner.parser
BASE_RESOLVE = runner.resolve_arguments

PRESETS = ['normal','sd','isd','ps_co_even','ps_co_odd','lc_same',
           'lc_opposite','sdw','pf_s','pf_dplus','pf_dxy','pf_dx2y2']


def production_parser():
    p = BASE_PARSER()
    p.description = __doc__
    p.add_argument('--random-seeds',type=int,default=20,
                   help='Additional numbered random initial Pfaffian states')
    p.add_argument('--random-kind',choices=['mixed','normal','pair'],default='mixed')
    p.add_argument('--random-amplitude',type=float,default=.5)
    p.add_argument('--seed-index',type=int,help='Zero-based index in --list-seeds')
    p.add_argument('--list-seeds',action='store_true',help='Print branch indices and exit')
    p.add_argument('--lr-decay-parts',type=int,default=5)
    p.add_argument('--lr-decay-factor',type=float,default=.8409)
    p.set_defaults(**{k:v for k,v in DECAY_DEFAULTS.items() if k!='output_label'},
                   trial_kind='fullpf_only',geometry='fullpf72',L1=2,L2=2,
                   ansatz='pfaffian',optimizer='sr',seeds=PRESETS,
                   measure_orders=True,scan_mode='continuation',direction='down',
                   default_v_range=[1.5,3.5,.2],eval_samples=16384,
                   sr_dual_max_rows=4096,output_label='fullpf72',progress_bar=True,output=None)
    for action in p._actions:
        if action.dest=='schedule':
            action.choices=[SCHEDULE]
        elif action.dest=='ansatz':
            action.choices=['pfaffian']
        elif action.dest=='geometry':
            action.choices=['fullpf72']
        elif action.dest in ('L1','L2'):
            action.help='Number of 72-site geometric cells; Ns=72*L1*L2'
    return p


def resolve_fullpf_arguments(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    if not any(arg.split('=',1)[0]=='--schedule' for arg in argv):
        argv.extend(['--schedule',SCHEDULE])
    return BASE_RESOLVE(argv)


def main():
    if '--list-seeds' in sys.argv:
        a=production_parser().parse_args()
        for i,name in enumerate(seed_candidates(a.seeds,a.random_seeds)):
            print(f'{i}\t{name}')
        return
    runner.parser=production_parser
    runner.resolve_arguments=resolve_fullpf_arguments
    runner.main(result_name='fullpf_branch_scan')


if __name__=='__main__':
    main()
