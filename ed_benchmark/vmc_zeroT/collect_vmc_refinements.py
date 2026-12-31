#!/usr/bin/env python3
"""Collect independently refined frozen same-V candidates and retain parents.

This selects no new ground state. The output candidate CSV is directly
compatible with the high-precision remeasurement planner; source/final
hashes, actual physical projector and source coupling are verified.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import read,source
import run_unrestricted_vmc as runner

def inspect(path,prior=None):
    rep=read(path/'summary.json')
    c=source(dict(run_dir=str(path),V=rep['V'],E_per_site=rep['E_per_site']))
    if prior is not None and (c['model']!=prior['model'] or c['projection']!=prior['projection']):
        raise ValueError(f'Refinement changed physical model or projector: {path}')
    if prior is not None and c['ansatz']!=prior['ansatz']:raise ValueError(f'Refinement changed ansatz: {path}')
    return c,rep

def row(c,rep,idx,role,pair_id):
    return dict(**c['model'],run_dir=c['run_dir'],ansatz=c['ansatz'],seed=c['seed'],candidate_index=idx,
        level='cross_V_continuation',refinement_role=role,refinement_pair_id=pair_id,final_parameter_sha256=c['parameter_sha256'],
        E_per_site=rep['E_per_site'],chain_error_per_site=rep.get('chain_error_per_site'),
        competition_LC_opposite_intertriangle_qmax=rep.get('competition_LC_opposite_intertriangle_qmax',c.get('LC')),
        competition_CO_full_intertriangle_qmax=rep.get('competition_CO_full_intertriangle_qmax',c.get('CO')),
        projection=json.dumps(c['projection'],sort_keys=True))

def plot_results(root,rows):
    """Compare actual parent→refined states at equal V and physical model."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups={}
    for r in rows:
        k=tuple(r[x] for x in ('Ns','Nf','t','t1','t2','V'))
        groups.setdefault(k,[]).append(r)
    if not groups:return
    fig,axes=plt.subplots(len(groups),2,squeeze=False,figsize=(11,3.5*len(groups)))
    for row_index,(model,rr) in enumerate(sorted(groups.items())):
        best=min(x['E_per_site'] for x in rr);unit=abs(model[2]) or 1.
        for col,name in enumerate(('LC_opposite','CO_full')):
            key='competition_'+name+'_intertriangle_qmax';ax=axes[row_index,col]
            for n in sorted({r['candidate_index'] for r in rr}):
                pair=sorted([r for r in rr if r['candidate_index']==n],key=lambda r:r['refinement_role']=='refined')
                points=[]
                for r in pair:
                    x=r.get(key)
                    if x is None or not np.isfinite(x):continue
                    y=1e3*(r['E_per_site']-best)/unit;err=r.get('chain_error_per_site')
                    updated=r['refinement_role']=='refined'
                    color='tab:blue' if r['ansatz']=='slater' else 'tab:orange'
                    ax.errorbar(x,y,yerr=None if err is None else 1e3*err/unit,marker='o' if updated else 's',
                                mfc=color if updated else 'none',color=color,alpha=.8,capsize=2,linestyle='none')
                    points.append((x,y))
                if len(points)==2:
                    ax.annotate('',xy=points[1],xytext=points[0],arrowprops=dict(arrowstyle='->',color='0.4',alpha=.5))
            ax.axhline(0,color='0.6',linewidth=.8);ax.grid(alpha=.2);ax.set(xlabel=name.replace('_',' ')+' (intertriangle)',
                ylabel='(E−E_min)/N [10⁻³ t]',title=f'{model[0]} sites, V/t={model[-1]/unit:.3g}')
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0],[0],marker='s',mfc='none',color='0.4',linestyle='none',label='Frozen parent'),
        Line2D([0],[0],marker='o',color='0.4',linestyle='none',label='Refined trial'),
        Line2D([0],[0],color='tab:blue',label='Slater'),Line2D([0],[0],color='tab:orange',label='PF')],
        loc='upper center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(root/'refinement_energy_order.png',dpi=160);plt.close(fig)

def collect(root,plan,require_complete=False,plot=True):
    candidates=[];comparisons=[];missing=[]
    for i,prior in enumerate(plan['candidates']):
        dest=root/f'candidate_{i:04d}'
        pair_id=hashlib.sha256(f'{root.resolve()}:{i}:{prior["parameter_sha256"]}'.encode()).hexdigest()
        parent,pr=inspect(Path(prior['run_dir']))
        if parent['parameter_sha256']!=prior['parameter_sha256'] or parent['model']!=prior['model'] or parent['projection']!=prior['projection']:
            raise ValueError(f'Frozen refinement source changed: {i}')
        f=dest/'result.json'
        if not f.is_file():
            missing.append(i);candidates.append(row(parent,pr,i,'original_parent_pending',pair_id));continue
        result=read(f)
        if (result['source_parameter_sha256']!=prior['parameter_sha256'] or result['source_V']!=result['target_V'] or result['target_V']!=prior['model']['V']):
            raise ValueError(f'Refinement result does not match same-V plan: {i}')
        updated,up=inspect(Path(result['run_dir']),prior)
        if result['final_parameter_sha256']!=updated['parameter_sha256']:raise ValueError(f'Stale refinement result {i}')
        if result.get('initial_state_dir'):
            original_orders=pr
            parent,pr=inspect(Path(result['initial_state_dir']),prior)
            if parent['parameter_sha256']!=prior['parameter_sha256']:raise ValueError(f'Frozen initial state changed {i}')
            # Same parameters/projector: preserve existing measured order
            # observables while using the independent remeasured parent E.
            for key,alias in [('competition_LC_opposite_intertriangle_qmax','LC'),('competition_CO_full_intertriangle_qmax','CO')]:
                if pr.get(key) is None:pr[key]=original_orders.get(key,prior.get(alias))
        candidates.extend([row(parent,pr,i,'frozen_parent',pair_id),row(updated,up,i,'refined',pair_id)])
        a,b=pr['E_per_site'],up['E_per_site'];ea,eb=pr.get('chain_error_per_site'),up.get('chain_error_per_site')
        err=float(np.hypot(ea,eb)) if ea is not None and eb is not None else None
        comparisons.append(dict(index=i,V=prior['model']['V'],seed=prior['seed'],ansatz=prior['ansatz'],
            parent=parent['run_dir'],refined=updated['run_dir'],E_parent=a,E_refined=b,delta=b-a,independent_error=err,
            gap_in_SE=(b-a)/err if err else None,
            nominal_lower='refined' if b<a else 'parent',note='Both states retained, use paired or independent high-precision comparison'))
    if missing and require_complete:raise ValueError(f'Missing complete refinement indices: {missing}')
    if candidates:runner.write_csv(root/'refinement_candidates.csv',candidates)
    if comparisons:runner.write_csv(root/'refinement_comparison.csv',comparisons)
    status=dict(complete=not missing,expected=len(plan['candidates']),completed=len(comparisons),missing=missing)
    runner.write_json(root/'refinement_status.json',status)
    if plot:
        try:plot_results(root,candidates)
        except ImportError:pass
    return status

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--require-complete',action='store_true');p.add_argument('--no-plot',action='store_true')
    a=p.parse_args();print(json.dumps(collect(a.output,read(a.plan),a.require_complete,not a.no_plot),indent=2),flush=True)
if __name__=='__main__':main()
