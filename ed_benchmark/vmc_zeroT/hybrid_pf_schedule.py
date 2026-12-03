"""Independent Slater anchor, full-Pf anchor and Pf-continuation schedules."""
import math
import numpy as np

SCHEDULE='slater-pf-decay'
DEFAULTS=dict(
    slater_iter=160,slater_switch1=60,slater_switch2=110,slater_switch3=140,
    slater_lr=.03,slater_lr_mid=.02,slater_lr_transition=.01,slater_lr_refine=.005,
    slater_shift=.1,slater_shift_mid=.05,slater_shift_transition=.05,slater_shift_refine=.05,
    slater_samples_early=1024,slater_samples_late=1024,slater_samples_transition=2048,slater_samples_refine=2048,
    anchor_iter=240,anchor_switch1=60,anchor_switch2=140,anchor_switch3=200,
    anchor_lr=.005,anchor_lr_mid=.003,anchor_lr_transition=.0015,anchor_lr_refine=.00075,
    anchor_shift=.05,anchor_shift_mid=.05,anchor_shift_transition=.05,anchor_shift_refine=.05,
    cont_iter=220,cont_switch1=50,cont_switch2=120,cont_switch3=180,
    cont_lr=.015,cont_lr_mid=.0075,cont_lr_transition=.00375,cont_lr_refine=.001875,
    cont_shift=.1,cont_shift_mid=.05,cont_shift_transition=.05,cont_shift_refine=.05,
    train_samples_early=1024,train_samples_late=2048,train_samples_transition=4096,train_samples_refine=8192,
    lr_decay_parts=5,lr_decay_factor=.8409,refine_decay_parts=3,refine_decay_factor=None)


def point_schedule(a,stage):
    prefix={'slater':'slater','anchor_pf':'anchor','continuation':'cont'}[stage]
    value=lambda key:a.get(key,DEFAULTS[key])
    names=['early','late','transition','refine'];suffixes=['','_mid','_transition','_refine']
    samples=[value(('slater_samples_' if stage=='slater' else 'train_samples_')+name) for name in names]
    result=dict(schedule=SCHEDULE,workflow_stage=stage,point_role='continuation' if stage=='continuation' else 'anchor',
        steps=value(prefix+'_iter'),phase_switches=[value(prefix+'_switch'+str(i)) for i in (1,2,3)],
        phase_names=names,phase_samples=samples,
        phase_learning_rates=[value(prefix+'_lr'+s) for s in suffixes],
        phase_sr_shifts=[value(prefix+'_shift'+s) for s in suffixes])
    bounds=[0,*result['phase_switches'],result['steps']]
    if any(r<=l for l,r in zip(bounds,bounds[1:])):raise ValueError(f'{stage}: require four nonempty ordered phases')
    parts=value('lr_decay_parts');refine=value('refine_decay_parts')
    if any(isinstance(n,bool) or not isinstance(n,int) or n<1 for n in (parts,refine)):
        raise ValueError('Decay segment counts must be positive integers')
    factor=value('lr_decay_factor');rf=value('refine_decay_factor')
    rf=factor if rf is None else rf
    if any(not math.isfinite(f) or not 0<f<=1 for f in (factor,rf)):
        raise ValueError('Decay factors must be finite and in (0,1]')
    for index,n in ((1,parts),(2,parts),(3,refine)):
        if bounds[index+1]-bounds[index]<n:raise ValueError(f'{stage}: phase {index+1} needs at least {n} iterations')
        end_lr=result['phase_learning_rates'][index]*(rf if index==3 else factor)**(n-1)
        if not np.isfinite(end_lr) or end_lr<=0:raise ValueError('Decayed learning rates must be finite and positive')
    if any(n<1 or n%a['chains'] for n in samples):raise ValueError('Stage samples must be positive multiples of chains')
    if any(not np.isfinite(v) or v<=0 for v in result['phase_learning_rates']+result['phase_sr_shifts']):
        raise ValueError('Stage learning rates and shifts must be finite and positive')
    return result


def training_phase(a,step):
    from unrestricted_schedule import training_phase as base_phase
    phase=base_phase(dict(a,schedule='four-stage'),step)
    index=phase['stage_index']-1
    parts=a['refine_decay_parts'] if index==3 else a['lr_decay_parts'] if index in (1,2) else 1
    factor=a.get('refine_decay_factor') if index==3 else a['lr_decay_factor']
    if factor is None:factor=a['lr_decay_factor']
    bounds=[0,*a['phase_switches'],a['steps']]
    bucket=min(parts-1,(step-bounds[index])*parts//(bounds[index+1]-bounds[index]))
    phase.update(lr_stage_initial=phase['learning_rate'],lr_decay_index=bucket,
        lr_decay_multiplier=factor**bucket,lr_segment=bucket+1,lr_segments=parts)
    phase['learning_rate']*=phase['lr_decay_multiplier']
    return phase
