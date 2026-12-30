"""Observed energy winners versus fully resolved spatial/TR representatives."""
from pathlib import Path
import json
import numpy as np

def read_config(state):
    try:return json.loads((Path(state)/'config.json').read_text())
    except (OSError,ValueError):return {}

def full_symmetry_selection(sector,results):
    """Return actual best state that realizes all applicable symmetries.

    For a self-conjugate space-group sector, require a real TR projection.
    For a nonself-conjugate sector, a complex eigenstate plus its distinct
    exact TR-conjugate partner is the fully labeled representation.
    Keep ordinary observed winners separate; never claim an unoptimized
    missing real phase is higher in energy.
    """
    if not sector or 'real_sector' not in sector:return None,'unknown_sector'
    candidates=[]
    for item in results:
        try:e=float(item['E_per_site'])
        except (ValueError,TypeError,KeyError):continue
        if not np.isfinite(e) or not item.get('state'):continue
        p=read_config(item['state']).get('projection')
        if not p or p.get('q') is None or p.get('point')!=sector.get('point'):continue
        if not np.allclose(p['q'],sector['q'],atol=1e-12,rtol=0):continue
        if sector['real_sector']:
            if not p.get('time_reversal',False):continue
        elif p.get('time_reversal',False):continue
        candidates.append(item)
    if not candidates:return None,('unresolved_real_TR' if sector['real_sector'] else 'unresolved_complex_sector')
    return min(candidates,key=lambda r:float(r['E_per_site'])),('real_TR' if sector['real_sector'] else 'complex_TR_pair')

def completed_selection(result):
    """Derive strict status also for results written before this field."""
    if not result.get('complete'):return None,'pending_or_unresolved'
    sector=result.get('sector') or result.get('spec',{}).get('sector')
    return full_symmetry_selection(sector,result.get('results',[]))
