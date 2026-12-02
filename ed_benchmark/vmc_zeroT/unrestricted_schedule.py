"""Anchor/continuation constant, three- and four-stage training schedules."""
import numpy as np

SCHEDULE_DEFAULTS = dict(schedule='constant',anchor_iter=230,anchor_switch1=80,
    anchor_switch2=180,anchor_lr=.03,anchor_lr_mid=.015,anchor_lr_refine=.005,
    cont_iter=160,cont_switch1=50,cont_switch2=120,cont_lr=.015,
    cont_lr_mid=.0075,cont_lr_refine=.003,train_samples_early=1024,
    train_samples_late=2048,train_samples_refine=4096,
    anchor_shift=None,anchor_shift_mid=None,anchor_shift_refine=None,
    cont_shift=None,cont_shift_mid=None,cont_shift_refine=None,
    anchor_switch3=None,cont_switch3=None,train_samples_transition=4096,
    anchor_lr_transition=.01,cont_lr_transition=.005,
    anchor_shift_transition=None,cont_shift_transition=None)

FOUR_STAGE_KEYS = {key for key in SCHEDULE_DEFAULTS if key.endswith('switch3') or 'transition' in key}


def add_schedule_arguments(p):
    p.add_argument('--schedule',choices=['constant','three-stage','four-stage'],default='constant')
    for key,value in SCHEDULE_DEFAULTS.items():
        if key == 'schedule':
            continue
        flags = ['--'+key.replace('_','-')]
        if key in ('anchor_iter','cont_iter'):
            flags.append('--'+key.replace('_iter','-steps'))
        optional_switch = key.endswith('switch3')
        help_text = ('Four-stage transition/refine boundary; default midpoint of switch2 and total steps'
                     if optional_switch else 'Stage SR absolute shift; omitted values inherit --sr-shift')
        p.add_argument(*flags,dest=key,type=int if optional_switch else float if value is None else type(value),
            default=value,**({'help':help_text} if value is None else {}))


def point_schedule(a, anchor=True):
    role = 'anchor' if anchor else 'continuation'
    schedule = a.get('schedule','constant')
    if schedule == 'slater-pf-decay':
        from hybrid_pf_schedule import point_schedule as hybrid_point
        return hybrid_point(a,'anchor_pf' if anchor else 'continuation')
    if schedule == 'four-stage-decay':
        from periodic72_decay_schedule import decay_point_schedule
        return decay_point_schedule(a,anchor)
    if schedule == 'constant':
        return dict(point_role=role,steps=a['steps'],phase_switches=[],
                    phase_samples=[a['samples']],phase_learning_rates=[a['learning_rate']],
                    phase_sr_shifts=[a.get('sr_shift',.05)],phase_names=['constant'])
    if schedule not in ('three-stage','four-stage'):
        raise ValueError('Unknown training schedule')
    prefix = 'anchor' if anchor else 'cont'
    value = lambda k:a.get(k,SCHEDULE_DEFAULTS[k])
    names = ['early','late','refine']
    suffixes = ['','_mid','_refine']
    switches = [value(prefix+'_switch1'),value(prefix+'_switch2')]
    if schedule == 'four-stage':
        names.insert(2,'transition');suffixes.insert(2,'_transition')
        third = value(prefix+'_switch3')
        switches.append((switches[-1]+value(prefix+'_iter'))//2 if third is None else third)
    shifts = [value(prefix+'_shift'+s) for s in suffixes]
    return dict(point_role=role,steps=value(prefix+'_iter'),
        phase_switches=switches,phase_names=names,
        phase_samples=[value('train_samples_'+s) for s in names],
        phase_learning_rates=[value(prefix+'_lr'+s) for s in suffixes],
        phase_sr_shifts=[a.get('sr_shift',.05) if s is None else s for s in shifts])


def validate_schedule(a):
    for anchor in (True,False):
        p = point_schedule(a,anchor)
        switches = p['phase_switches']
        if p['steps'] < 1 or switches != sorted(switches) or any(s < 0 or s > p['steps'] for s in switches):
            raise ValueError(f'{p["point_role"]}: require ordered stage switches between 0 and total iterations, total >= 1')
        if any(n < 1 or n % a['chains'] for n in p['phase_samples']):
            raise ValueError('All stage training sample counts must be positive multiples of chains')
        if any(not np.isfinite(lr) or lr <= 0 for lr in p['phase_learning_rates']):
            raise ValueError('All stage learning rates must be finite and positive')
        if any(not np.isfinite(s) or s <= 0 for s in p['phase_sr_shifts']):
            raise ValueError('All stage SR shifts must be finite and positive')


def training_phase(a, step):
    if a.get('schedule') == 'slater-pf-decay':
        from hybrid_pf_schedule import training_phase as hybrid_phase
        return hybrid_phase(a,step)
    if a.get('schedule') == 'four-stage-decay':
        from periodic72_decay_schedule import decay_training_phase
        return decay_training_phase(a,step)
    p = a if 'phase_samples' in a else dict(a,**point_schedule(a,not a.get('warm_start')))
    index = sum(step >= switch for switch in p['phase_switches'])
    names = p.get('phase_names',{1:['constant'],3:['early','late','refine'],
                               4:['early','late','transition','refine']}[len(p['phase_samples'])])
    name = names[index]
    return dict(stage=name,stage_index=index+1,train_samples=p['phase_samples'][index],
                learning_rate=p['phase_learning_rates'][index],
                sr_shift=p.get('phase_sr_shifts',[a.get('sr_shift',.05)]*len(p['phase_samples']))[index],
                stage_bfgs_reset=bool(step > 0 and step in p['phase_switches']))


def training_budgets(a):
    if a.get('schedule','constant') == 'constant':
        return (a['steps'],)
    return tuple(a.get(k,SCHEDULE_DEFAULTS[k]) for k in ('anchor_iter','cont_iter'))
