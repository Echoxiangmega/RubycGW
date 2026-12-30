"""Stratify determinant starts over ordinary TR-distinct (q, irrep) pairs."""
import copy
import numpy as np
from fullpf_sector_search import enumerate_sectors,conjugate_sector_pairs
from momentum_stratified_seeds import target_plan,BACKGROUNDS
from periodic72_ansatz import RANDOM_PATTERN

def _roster(g,gauge=False,nf=None):
    keyname='_vmc_gauge_tr_sector_roster' if gauge else '_vmc_tr_sector_roster'
    cached=getattr(g,keyname,None)
    if cached is not None:return cached
    rows=enumerate_sectors(g,gauge,nf);partners=conjugate_sector_pairs(rows)
    groups={}
    for r in rows:
        q=tuple(np.round(r['q'],10))
        qkey=min(q,tuple(np.round(np.mod(-np.asarray(q),1),10)%1))
        if r['id']<=partners[r['id']]:
            groups.setdefault(qkey,[]).append(r)
    # Every allowed TR-distinct momentum is covered before cycling over extra
    # little-group irreps. Within each momentum, rotate backgrounds on repeats.
    priorities=[(0.,0.),(0.,.5),(.5,0.),(.5,.5),(round(1/3,10),)*2]
    keys=list(dict.fromkeys([k for k in priorities if k in groups]+sorted(groups)))
    value=tuple(groups[k][i] for i in range(max(map(len,groups.values()))) for k in keys if i<len(groups[k]))
    setattr(g,keyname,value)
    return value

def roster(g,gauge=False,nf=None):
    # Callers are free to decorate rows; never expose the cached dictionaries.
    return copy.deepcopy(list(_roster(g,gauge,nf)))

def plan(g,seed,gauge=False,nf=None):
    m=RANDOM_PATTERN.fullmatch(seed)
    if not m:return None
    i=int(m[1]);rows=_roster(g,gauge,nf);r=rows[i%len(rows)]
    original=target_plan(g,seed)
    supercell=np.array([[2,2],[-2,4]])
    v=supercell.T@np.asarray(r['q'])
    return dict(original,compatible_periodic72=bool(np.allclose(v,np.rint(v),atol=1e-10)),target_momentum=r['momentum'],target_q=r['q'].copy(),
                target_point=r['point'],target_sector_id=r['id'],
                tr_distinct_sectors=len(rows),background=BACKGROUNDS[(i+i//len(rows))%len(BACKGROUNDS)],
                **({'gauge_sectors':True} if gauge else {}))

def pf_plan(g,seed,gauge=False,nf=None):
    """Same q/irrep roster, with the actual invariant-pair-chart test.

    Keep the original Slater plan metadata/restart signature unchanged.
    A full determinant can carry nonzero 72-cell character, whereas an
    invariant Pf pair matrix cannot. Recompute for the roster's actual q.
    """
    p=plan(g,seed,gauge,nf)
    if p is None:return None
    supercell=np.array([[2,2],[-2,4]])
    v=supercell.T@np.asarray(p['target_q'])
    return dict(p,compatible_periodic72=bool(np.allclose(v,np.rint(v),atol=1e-10)))


def preserve_legacy_chart_diagnostic(saved,proposed):
    """Older Slater metadata copied a momentum-only invariant-PF flag.

    The flag never constrained determinant initialization/chart. Reuse the
    saved flag solely for old stage identity, provided ALL other seed
    diagnostics are exactly unchanged. New runs report the actual target.
    """
    if saved is None or proposed is None:return proposed
    key='compatible_periodic72'
    if key in saved and key in proposed and {k:v for k,v in saved.items() if k!=key}=={k:v for k,v in proposed.items() if k!=key}:
        return dict(proposed,compatible_periodic72=saved[key])
    return proposed

def shortlist(rows,budget,target):
    from fullpf_sector_search import select_shortlist,conjugate_sector_pairs
    if budget==0 or target is None:return select_shortlist(rows,budget)
    byid={r['id']:r for r in rows}
    partner=conjugate_sector_pairs(rows)
    sid=target['target_sector_id']
    r=max((byid[sid],byid[partner[sid]]),key=lambda x:x.get('weight') or 0.)
    p=byid[partner[r['id']]]
    first=dict(r,selection_reason='targeted_random_q_irrep',tr_partner=p['id'],
               tr_partner_point=p['point'],tr_partner_momentum=p['momentum'])
    if budget==1:return [first]
    others=select_shortlist(rows,budget+1)
    return [first]+[x for x in others if x['id'] not in (sid,partner[sid])][:budget-1]
