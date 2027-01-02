"""Raw-only four-stage schedule, scaled to the hybrid route's shorter budgets."""
from numbers import Integral
import math

from periodic72_decay_schedule import DECAY_DEFAULTS, decay_training_phase


def add_arguments(p):
    p.add_argument('--raw-schedule',choices=('four-stage-decay','constant'),default='four-stage-decay')
    p.add_argument('--lr-decay-parts',type=int,default=DECAY_DEFAULTS['lr_decay_parts'])
    p.add_argument('--lr-decay-factor',type=float,default=DECAY_DEFAULTS['lr_decay_factor'])
    for prefix in ('anchor','cont'):
        for i in range(1,4):
            p.add_argument(f'--{prefix}-switch{i}',type=int)
        for stem in ('lr','shift'):
            for suffix in ('','_mid','_transition','_refine'):
                key=f'{prefix}_{stem}{suffix}'
                p.add_argument('--'+key.replace('_','-'),type=float)
    for name in ('early','late','transition','refine'):
        p.add_argument('--train-samples-'+name,type=int)


def plan(a,anchor,chains):
    prefix='anchor' if anchor else 'cont'
    steps=a.raw_steps if anchor else a.continuation_steps
    if steps<0:
        raise ValueError('Raw iteration budgets must be nonnegative')
    if a.raw_samples<chains or a.raw_samples%chains:
        raise ValueError('RAW_SAMPLES must be a positive multiple of chains')
    if a.raw_schedule=='constant':
        lr=.02 if a.raw_lr is None else a.raw_lr
        shift=.05 if a.raw_shift is None else a.raw_shift
        if not all(math.isfinite(x) and x>0 for x in (lr,shift)):
            raise ValueError('Raw LR/shift must be finite and positive')
        return dict(schedule='constant',point_role='anchor' if anchor else 'continuation',
                    steps=steps,phase_switches=[],phase_names=['constant'],
                    phase_samples=[a.raw_samples],phase_learning_rates=[lr],phase_sr_shifts=[shift])
    names=['early','late','transition','refine']
    samples=[]
    for name,divisor in zip(names,(8,4,2,1)):
        x=getattr(a,'train_samples_'+name)
        samples.append(max(chains,(a.raw_samples//divisor//chains)*chains) if x is None else x)
    switches=[]
    for i in range(1,4):
        key=f'{prefix}_switch{i}'
        x=getattr(a,key)
        # Reserve a final refinement update for every nonzero budget. A
        # deliberately tiny smoke-test budget can skip earlier stages.
        switches.append(min(max(0,steps-1),steps*DECAY_DEFAULTS[key]//DECAY_DEFAULTS[prefix+'_iter'])
                        if x is None else x)
    if (switches!=sorted(switches) or any(x<0 or x>steps for x in switches)
            or (steps and switches[-1]>=steps)):
        raise ValueError('Ordered raw switches must precede the last iteration')
    lrs=[]; shifts=[]
    for suffix in ('','_mid','_transition','_refine'):
        key=f'{prefix}_lr{suffix}'
        val=getattr(a,key)
        rate=DECAY_DEFAULTS[key] if a.raw_lr is None else DECAY_DEFAULTS[key]*a.raw_lr/DECAY_DEFAULTS['anchor_lr']
        lrs.append(rate if val is None else val)
        key=f'{prefix}_shift{suffix}'
        val=getattr(a,key)
        shifts.append((DECAY_DEFAULTS[key] if a.raw_shift is None else a.raw_shift) if val is None else val)
    if any(n<chains or n%chains for n in samples):
        raise ValueError('Raw stage samples must be positive multiples of chains')
    if any(not math.isfinite(x) or x<=0 for x in lrs+shifts):
        raise ValueError('Raw stage learning rates and shifts must be finite and positive')
    if (not isinstance(a.lr_decay_parts,Integral) or a.lr_decay_parts<1
            or not math.isfinite(a.lr_decay_factor) or not 0<a.lr_decay_factor<=1):
        raise ValueError('Invalid raw geometric decay')
    return dict(schedule='four-stage-decay',point_role='anchor' if anchor else 'continuation',
                steps=steps,phase_switches=switches,phase_names=names,phase_samples=samples,
                phase_learning_rates=lrs,phase_sr_shifts=shifts,
                lr_decay_parts=a.lr_decay_parts,lr_decay_factor=a.lr_decay_factor)


def phase(p,i):
    from unrestricted_schedule import training_phase
    if not 0<=i<p['steps']:
        raise ValueError('Raw step outside schedule')
    if p['schedule']=='constant':
        return training_phase(p,i)
    index=sum(i>=s for s in p['phase_switches'])
    edges=[0,*p['phase_switches'],p['steps']]
    # Exactly the old geometric decay for ordinary budgets. If a short stage
    # contains <5 steps, use one subdivision per step rather than skip rates.
    return decay_training_phase(dict(p,lr_decay_parts=min(p['lr_decay_parts'],edges[index+1]-edges[index])),i)


def raw_design_upper_bound(plan,norb,nb,nj,workers=1):
    """Upper bound for raw compact complex derivative workspace, in bytes.

    Raw identity sampling can have fewer unique configurations than the
    requested draws. This is a conservative warning, not a rejection
    or a change to the requested sample counts.
    """
    if not plan['steps']:
        return 0
    switches=[0,*plan['phase_switches'],plan['steps']]
    used=[n for i,n in enumerate(plan['phase_samples']) if switches[i+1]>switches[i]]
    m=max(used,default=0)
    return 16*(norb+nb+nj)*(m+workers) if m else 0
