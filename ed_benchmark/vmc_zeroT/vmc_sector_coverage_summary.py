"""Small read-only overview of actual optimization coverage across all seeds.

Physical momentum/irrep labels are grouped by model and projector family.
An exact TR partner counts as coverage, not a separate optimization or MC
measurement. A low PAV weight does not exclude a missing sector.
"""
import csv,json,math
from collections import defaultdict
from pathlib import Path

MODEL_KEYS=('geometry','L1','L2','Ns','Nf','t','t1','t2','backflow','jastrow_shells','ansatz')

def coverage_model(raw):
    try:
        r=Path(raw);c=json.loads((r/'config.json').read_text())
        try:s=json.loads((r/'summary.json').read_text())
        except (OSError,ValueError):s={}
        return {k:c.get(k,s.get(k)) for k in MODEL_KEYS}
    except (OSError,ValueError,TypeError):return {k:None for k in MODEL_KEYS}

def num(x):
    try:
        y=float(x);return y if math.isfinite(y) else None
    except (TypeError,ValueError):return None

def yes(x):return x is True or str(x).lower() in ('true','1','yes')

def _write(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(path)

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        V=num(r.get('V'))
        if V is None or not r.get('momentum') or not r.get('point'):continue
        raw=r.get('raw') or ''
        model=tuple(r.get(k) for k in MODEL_KEYS)
        family=r.get('projector_family') or ('signed' if str(r.get('point','')).startswith('sg_') else 'ordinary_or_unknown')
        groups[(model,family,V,r['momentum'],r['point'])].append(r)
    result=[]
    for (model,family,V,q,irrep),rr in groups.items():
        # Count actual raw sources, not duplicate rows from repeated reads.
        unique={}
        for r in rr:
            rid=r.get('raw') or r.get('seed')
            if rid is not None:unique[rid]=r
        rr=list(unique.values())
        scheduled=[r for r in rr if yes(r.get('scheduled'))]
        done=[r for r in rr if r.get('optimization_status')=='complete']
        partner=[r for r in rr if r.get('optimization_status')=='TR_equivalent_not_independently_optimized']
        strict=[(num(r.get('best_full_symmetry_E_per_site')),r.get('best_full_symmetry_state'),r) for r in done
                if r.get('full_symmetry_status') in ('real_TR','complex_TR_pair')]
        strict.extend((num(r.get('best_E_per_site')),r.get('best_state'),r) for r in partner)
        strict=[r for r in strict if r[0] is not None and r[1]]
        best=min(strict,key=lambda x:x[0]) if strict else (None,None,{})
        w=lambda r:num(r.get('raw_weight',r.get('weight')))
        pav=lambda r:num(r.get('raw_PAV_E_per_site',r.get('pav_E_per_site')))
        usable=[r for r in rr if w(r) is not None]
        support=max(usable,key=w) if usable else {}
        valid=[r for r in rr if pav(r) is not None]
        candidate=min(valid,key=pav) if valid else {}
        pending=sum(r.get('optimization_status') in ('pending','TR_partner_pending','TR_partner_pending_or_legacy') for r in rr if yes(r.get('scheduled')) or r.get('tr_equivalent_to'))
        status=('strict_covered' if strict else 'pending' if pending else 'not_strictly_resolved' if done or scheduled else 'not_selected')
        result.append(dict(zip(MODEL_KEYS,model),projector_family=family,V=V,momentum=q,point=irrep,
             screened_raws=len(rr),scheduled_raws=len(scheduled),independently_optimized=len(done),exact_TR_partners=len(partner),
             strict_covered=bool(strict),strict_candidates=len(strict),pending=pending,status=status,
             best_strict_E_per_site=best[0],best_strict_state=best[1],best_strict_seed=best[2].get('seed'),
             strongest_raw_weight=w(support),strongest_raw_seed=support.get('seed'),strongest_raw=support.get('raw'),
             lowest_resolved_PAV_E_per_site=pav(candidate),lowest_resolved_PAV_seed=candidate.get('seed'),lowest_resolved_PAV_raw=candidate.get('raw')))
    result.sort(key=lambda r:(str(tuple(r[k] for k in MODEL_KEYS)),r['projector_family'],r['V'],r['momentum'],r['point']))
    totals=[]
    grouped=defaultdict(list)
    for r in result:grouped[(tuple(r[k] for k in MODEL_KEYS),r['projector_family'],r['V'])].append(r)
    for (model,family,V),items in grouped.items():
        n=len(items);covered=sum(r['strict_covered'] for r in items)
        totals.append(dict(zip(MODEL_KEYS,model),projector_family=family,V=V,screened_physical_labels=n,
             strict_covered_labels=covered,missing_strict_labels=n-covered,independently_optimized_labels=sum(r['independently_optimized']>0 for r in items),
             pending_labels=sum(r['status']=='pending' for r in items),coverage_fraction=covered/n,
             caveat='Coverage of physical labels from screened raw states; not proof of global variational or exact ground state.'))
    return result,totals

def write_summary(dest,rows):
    dest=Path(dest);a,b=summarize(rows)
    _write(dest/'sector_coverage_by_V.csv',a);_write(dest/'sector_coverage_totals.csv',b)
    # Keep a header even when no labels remain missing (avoids stale reports).
    missing=[r for r in a if not r['strict_covered']]
    if missing:_write(dest/'sector_missing_by_V.csv',missing)
    elif a:
        path=dest/'sector_missing_by_V.csv';tmp=path.with_suffix('.tmp')
        with tmp.open('w',newline='') as f:csv.DictWriter(f,fieldnames=list(a[0])).writeheader()
        tmp.replace(path)
    return a,b
