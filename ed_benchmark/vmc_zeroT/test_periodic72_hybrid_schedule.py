import argparse
import unittest
from periodic72_hybrid_schedule import add_arguments,plan,phase
from periodic72_decay_schedule import DECAY_DEFAULTS,decay_training_phase


def options(*args):
    p=argparse.ArgumentParser()
    p.add_argument('--raw-steps',type=int,default=120)
    p.add_argument('--continuation-steps',type=int,default=80)
    p.add_argument('--raw-samples',type=int,default=8192)
    p.add_argument('--raw-lr',type=float)
    p.add_argument('--raw-shift',type=float)
    add_arguments(p)
    return p.parse_args(args)


class HybridSchedule(unittest.TestCase):
    def test_default_roles_and_decay(self):
        a=options()
        for anchor,boundaries,learning_rates in (
            (True,[40,86,106],[.03,.02,.01,.005]),
            (False,[18,43,65],[.015,.0075,.00375,.001875])):
            p=plan(a,anchor,32)
            self.assertEqual(p['phase_switches'],boundaries)
            self.assertEqual(p['phase_samples'],[1024,2048,4096,8192])
            self.assertEqual(p['phase_learning_rates'],learning_rates)
            self.assertEqual(p['phase_sr_shifts'],[.1,.05,.05,.05])
            for i in range(p['steps']):
                self.assertEqual(phase(p,i),decay_training_phase(p,i))
            self.assertEqual(phase(p,p['steps']-1)['stage'],'refine')

    def test_explicit_precedence_and_short_smoke(self):
        a=options('--raw-steps','4','--raw-samples','32','--raw-lr','.06',
                  '--anchor-lr-mid','.017','--raw-shift','.07','--anchor-shift-refine','.03',
                  '--anchor-switch1','1','--anchor-switch2','2','--anchor-switch3','3')
        p=plan(a,True,4)
        self.assertEqual(p['phase_samples'],[4,8,16,32])
        self.assertEqual(p['phase_learning_rates'],[.06,.017,.02,.01])
        self.assertEqual(p['phase_sr_shifts'],[.07,.07,.07,.03])
        self.assertEqual([phase(p,i)['stage'] for i in range(4)],p['phase_names'])
        for n in (0,1,2,3):
            p=plan(options('--raw-steps',str(n)),True,32)
            for i in range(n):
                self.assertGreater(phase(p,i)['learning_rate'],0)
            if n:self.assertEqual(phase(p,n-1)['stage'],'refine')

    def test_constant_compatibility_and_invalid_inputs(self):
        p=plan(options('--raw-schedule','constant'),True,32)
        self.assertEqual(phase(p,0)['learning_rate'],.02)
        self.assertEqual(phase(p,0)['train_samples'],8192)
        for args in (('--raw-samples','31'),('--train-samples-refine','17'),
                     ('--anchor-switch1','100'),('--lr-decay-factor','0'),
                     ('--anchor-lr','-1')):
            with self.assertRaises(ValueError):plan(options(*args),True,32)


if __name__=='__main__':
    unittest.main()


def test_raw_memory_upper_bound_warns_on_full_large_seed():
    from periodic72_hybrid_schedule import raw_design_upper_bound
    plan=dict(steps=200,phase_switches=[20,80,150],phase_samples=[2048,4096,8192,16384])
    assert raw_design_upper_bound(plan,288*287//2,4,7,3)>8*2**30
    assert raw_design_upper_bound(plan,10224,4,7,3)<8*2**30
    # In a tiny schedule, skipped phases never enter the budget.
    plan=dict(steps=1,phase_switches=[0,0,0],phase_samples=[65536,65536,65536,1024])
    assert raw_design_upper_bound(plan,100,2,4,3)==16*106*1027
    plan=dict(steps=0,phase_switches=[0,0,0],phase_samples=[65536]*4)
    assert raw_design_upper_bound(plan,100,2,4,3)==0
