"""Four major phases; geometric LR steps only inside phases two and three."""
import math
from numbers import Integral

SCHEDULE = 'four-stage-decay'
DECAY_DEFAULTS = dict(
    schedule=SCHEDULE, output_label='periodic72_decay',
    anchor_iter=360, anchor_switch1=120, anchor_switch2=260, anchor_switch3=320,
    cont_iter=220, cont_switch1=50, cont_switch2=120, cont_switch3=180,
    train_samples_early=1024, train_samples_late=2048,
    train_samples_transition=4096, train_samples_refine=8192,
    anchor_lr=.03, anchor_lr_mid=.02, anchor_lr_transition=.01, anchor_lr_refine=.005,
    cont_lr=.015, cont_lr_mid=.0075, cont_lr_transition=.00375, cont_lr_refine=.001875,
    anchor_shift=.1, anchor_shift_mid=.05, anchor_shift_transition=.05, anchor_shift_refine=.05,
    cont_shift=.1, cont_shift_mid=.05, cont_shift_transition=.05, cont_shift_refine=.05,
    lr_decay_parts=5, lr_decay_factor=.8409)


def decay_point_schedule(a, anchor=True):
    from unrestricted_schedule import point_schedule
    p = point_schedule(dict(a, schedule='four-stage'), anchor)
    parts = a.get('lr_decay_parts', 5)
    factor = a.get('lr_decay_factor', .8409)
    if isinstance(parts, bool) or not isinstance(parts, Integral) or parts < 1:
        raise ValueError('--lr-decay-parts must be a positive integer')
    if not math.isfinite(factor) or not 0 < factor <= 1:
        raise ValueError('--lr-decay-factor must be finite and in (0, 1]')
    boundaries = [0, *p['phase_switches'], p['steps']]
    if any(right <= left for left, right in zip(boundaries, boundaries[1:])):
        raise ValueError(f'{p["point_role"]}: four-stage-decay requires four nonempty ordered phases')
    for index in (1, 2):
        if boundaries[index+1]-boundaries[index] < parts:
            raise ValueError(f'{p["point_role"]}: stages 2 and 3 each need at least {parts} iterations')
        last_lr = p['phase_learning_rates'][index]*factor**(parts-1)
        if not math.isfinite(last_lr) or last_lr <= 0:
            raise ValueError('Decayed learning rates must remain finite and positive')
    return p


def decay_training_phase(a, step):
    from unrestricted_schedule import training_phase
    p = a if 'phase_samples' in a else dict(a, **decay_point_schedule(a, not a.get('warm_start')))
    phase = training_phase(dict(p, schedule='four-stage'), step)
    index = phase['stage_index']-1
    parts = a.get('lr_decay_parts', 5) if index in (1, 2) else 1
    bucket = 0
    if index in (1, 2):
        start, end = p['phase_switches'][index-1:index+1]
        bucket = min(parts-1, (step-start)*parts//(end-start))
    multiplier = a.get('lr_decay_factor', .8409)**bucket
    phase.update(lr_stage_initial=phase['learning_rate'], lr_decay_index=bucket,
                 lr_decay_multiplier=multiplier, lr_segment=bucket+1, lr_segments=parts)
    phase['learning_rate'] *= multiplier
    return phase
