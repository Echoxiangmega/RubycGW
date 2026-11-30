#!/usr/bin/env python3
"""Unrestricted L1 x L2 historical ring3 torus, Ns=18*L1*L2.

Optimize full-system Pfaffian/Jastrow/backflow with restarted K-BFGS.
Seeds initialize branches; no supercell translation or phase constraint is
enforced in optimization. Use --help for shared sampling/solver controls.
"""
import run_unrestricted_vmc as runner

SEEDS = ['normal','sd','isd','ps_co_even','ps_co_odd','lc_same','lc_opposite',
         'sdw','pf_s','pf_dplus','random_normal','random_pair']


def main():
    base_parser = runner.parser
    def production_parser():
        p = base_parser()
        p.description = __doc__
        p.set_defaults(geometry='ring3',ansatz='pfaffian',optimizer='bfgs',
                       seeds=SEEDS,measure_orders=True,steps=100,samples=1024,
                       schedule='three-stage',
                       scan_mode='continuation',default_v_range=[.5,3.5,.2],
                       eval_samples=8192,output=None)
        for action in p._actions:
            if action.dest in ('L1','L2'):
                action.help = 'Repeat count of the historical 18-site ring3 cell (Ns=18*L1*L2)'
        return p
    runner.parser = production_parser
    runner.main(result_name='branch_scan')


if __name__ == '__main__':
    main()
