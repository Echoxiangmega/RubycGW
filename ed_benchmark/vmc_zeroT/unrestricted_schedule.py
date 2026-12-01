"""Anchor/continuation three-stage samples, learning rates and SR shifts."""
import numpy as np

SCHEDULE_DEFAULTS = dict(schedule='constant',anchor_iter=230,anchor_switch1=80,
    anchor_switch2=180,anchor_lr=.03,anchor_lr_mid=.015,anchor_lr_refine=.005,
    cont_iter=160,cont_switch1=50,cont_switch2=120,cont_lr=.015,
    cont_lr_mid=.0075,cont_lr_refine=.003,train_samples_early=1024,
    train_samples_late=2048,train_samples_refine=4096,
    anchor_shift=None,anchor_shift_mid=None,anchor_shift_refine=None,
    cont_shift=None,cont_shift_mid=None,cont_shift_refine=None)


def add_schedule_arguments(p):
    p.add_argument('--schedule',choices=['constant','three-stage'],default='constant')
    for key,value in SCHEDULE_DEFAULTS.items():
        if key == 'schedule':
            continue
        flags = ['--'+key.replace('_','-')]
        if key in ('anchor_iter','cont_iter'):
            flags.append('--'+key.replace('_iter','-steps'))
        p.add_argument(*flags,dest=key,type=float if value is None else type(value),default=value,
            **({'help':'Stage SR absolute shift; omitted values inherit --sr-shift'} if value is None else {}))


def point_schedule(a, anchor=True):
    role = 'anchor' if anchor else 'continuation'
    if a.get('schedule','constant') == 'constant':
        return dict(point_role=role,steps=a['steps'],phase_switches=[],
                    phase_samples=[a['samples']],phase_learning_rates=[a['learning_rate']],
                    phase_sr_shifts=[a.get('sr_shift',.05)])
    prefix = 'anchor' if anchor else 'cont'
    value = lambda k:a.get(k,SCHEDULE_DEFAULTS[k])
    shifts = [value(prefix+'_shift'+s) for s in ('','_mid','_refine')]
    return dict(point_role=role,steps=value(prefix+'_iter'),
        phase_switches=[value(prefix+'_switch1'),value(prefix+'_switch2')],
        phase_samples=[value('train_samples_'+s) for s in ('early','late','refine')],
        phase_learning_rates=[value(prefix+'_lr'+s) for s in ('','_mid','_refine')],
        phase_sr_shifts=[a.get('sr_shift',.05) if s is None else s for s in shifts])


def validate_schedule(a):
    for anchor in (True,False):
        p = point_schedule(a,anchor)
        switches = p['phase_switches']
        if p['steps'] < 1 or switches != sorted(switches) or any(s < 0 or s > p['steps'] for s in switches):
            raise ValueError(f'{p["point_role"]}: require 0 <= switch1 <= switch2 <= total iterations, total >= 1')
        if any(n < 1 or n % a['chains'] for n in p['phase_samples']):
            raise ValueError('All stage training sample counts must be positive multiples of chains')
        if any(not np.isfinite(lr) or lr <= 0 for lr in p['phase_learning_rates']):
            raise ValueError('All stage learning rates must be finite and positive')
        if any(not np.isfinite(s) or s <= 0 for s in p['phase_sr_shifts']):
            raise ValueError('All stage SR shifts must be finite and positive')


def training_phase(a, step):
    p = a if 'phase_samples' in a else dict(a,**point_schedule(a,not a.get('warm_start')))
    index = sum(step >= switch for switch in p['phase_switches'])
    name = ('early','late','refine')[index] if len(p['phase_samples']) == 3 else 'constant'
    return dict(stage=name,stage_index=index+1,train_samples=p['phase_samples'][index],
                learning_rate=p['phase_learning_rates'][index],
                sr_shift=p.get('phase_sr_shifts',[a.get('sr_shift',.05)]*len(p['phase_samples']))[index],
                stage_bfgs_reset=bool(step > 0 and step in p['phase_switches']))


def training_budgets(a):
    if a.get('schedule','constant') == 'constant':
        return (a['steps'],)
    return tuple(a.get(k,SCHEDULE_DEFAULTS[k]) for k in ('anchor_iter','cont_iter'))
