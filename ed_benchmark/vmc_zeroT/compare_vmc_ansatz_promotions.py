#!/usr/bin/env python3
"""Compare exact saved Slater and PF variational candidates in the same
physical model/sector; create an immutable Slater→PF warm-start plan.

Observed finite-sample minima are not bounds on unseen phases/sectors.
An exact Slater embedding supplies a variational starting state, not a
proof that an optimized PF run has converged to its global minimum.
"""
import argparse,csv,json,shlex
from collections import defaultdict
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,read,number

def needs_real_tr(g,nf,p):
    """TR eligibility uses the actual character, not q alone: a complex
    cyclic little-group irrep at a self-inverse momentum has a distinct
    conjugate point sector."""
    from fullpf_sector_search import momentum_label
    from fullpf_symmetry import projectors
    g._vmc_particle_number=nf
    sec=projectors(g,momentum_label(g,p['q']),p['point'])
    return bool(np.max(abs(sec.coeff.imag))<1.e-12)

def candidates(paths):
    by={};geometry_cache={}
    from run_unrestricted_vmc import geometry
    for path in paths:
        if path.is_dir():path=path/'scan'/'strict_full_symmetry_candidates.csv'
        if path.suffix=='.json':
            doc=read(path)
            if doc.get('format')!='frozen_vmc_remeasurement_v1':raise ValueError('Need a frozen VMC candidate plan')
            rows=[]
            for c in doc['candidates']:
                rep=read(Path(c['run_dir'])/'summary.json')
                row=dict(run_dir=c['run_dir'],V=c['model']['V'],E_per_site=rep['E_per_site'],parameter_sha256=c['parameter_sha256'],
                    competition_LC_opposite_intertriangle_qmax=c.get('LC'),competition_CO_full_intertriangle_qmax=c.get('CO'))
                rows.append((row,c))
        else:
            with path.open() as f:rows=[(r,None) for r in csv.DictReader(f)]
        for row,expected in rows:
            c=source(row);cfg=read(Path(c['run_dir'])/'config.json')
            if expected and any(c[k]!=expected[k] for k in ('ansatz','seed','model','projection','parameter_sha256','restricted_chart','restricted_periodic72')):
                raise ValueError('Frozen comparison source changed')
            p=c['projection']
            if not p or p.get('q') is None:continue
            q=np.mod(np.asarray(p['q'],float),1.)
            q=tuple(float(v) for v in np.round(q,10)%1)
            geom=tuple(cfg.get(k) for k in ('geometry','L1','L2'))
            model=geom+tuple(c['model'][k] for k in ('Ns','Nf','t','t1','t2','V','backflow','jastrow_shells'))
            if None in model:raise ValueError('Missing exact torus/model metadata')
            gkey=model[:8] # precise geometry, Nf and real hopping model
            if gkey not in geometry_cache:geometry_cache[gkey]=geometry(cfg)
            g,nf=geometry_cache[gkey]
            # Only genuine real-character sectors require real TR
            # restoration. Complex irreps, including complex cyclic
            # characters at self-inverse q, have exact conjugate partners.
            self_tr=needs_real_tr(g,nf,p)
            if self_tr and not p.get('time_reversal'):continue
            item=dict(c,geometry=geom,sector=(q,p['point']),group=model,self_conjugate=bool(self_tr),
                      exact_embedding_source_hash=cfg.get('source_slater_hash') if cfg.get('exact_slater_promotion') and cfg.get('steps')==0 else None)
            by[(c['run_dir'],c['parameter_sha256'])]=item
    return list(by.values())

def error(c):
    v=number(c.get('prior_error_per_site'))
    return v if v is not None and v>0 else None

def compare(items,z,window,order_window,all_missing):
    grouped=defaultdict(list)
    for c in items:grouped[c['group']].append(c)
    result=[];selected={}
    def pick(c,why):
        # Current number-conserving spinless PF chart requires even Nf.
        if int(c['group'][4])%2:return
        if c['run_dir'] not in selected:
            selected[c['run_dir']]=[c,set()]
        selected[c['run_dir']][1].add(why)
    for model,rows in grouped.items():
        E0=min(c['prior_E_per_site'] for c in rows)
        per=defaultdict(list)
        for c in rows:per[(c['sector'],c['ansatz'])].append(c)
        sectors={c['sector'] for c in rows}
        for sec in sorted(sectors,key=repr):
            s=min(per.get((sec,'slater'),[]),key=lambda c:c['prior_E_per_site'],default=None)
            p=min(per.get((sec,'pfaffian'),[]),key=lambda c:c['prior_E_per_site'],default=None)
            if s and p:
                diff=p['prior_E_per_site']-s['prior_E_per_site'];a,b=error(s),error(p)
                se=float(np.hypot(a,b)) if a is not None and b is not None else None
                status='uncertain_or_unmeasured_SE' if se is None or abs(diff)<=z*se else ('pf_observed_higher' if diff>0 else 'pf_observed_lower')
                if p.get('exact_embedding_source_hash')==s['parameter_sha256']:
                    diff=0.;se=None;status='exact_embedded_same_wavefunction'
            else:diff=se=None;status='pf_sector_missing' if s else 'slater_sector_missing'
            # Near the best observed state, an exact Slater warm start is
            # cheap insurance. Farther candidates remain visible, not ruled
            # out: PF pairing could in principle lower them substantially.
            competitive=s is not None and s['prior_E_per_site']<=E0+window
            if s and (competitive or (all_missing and not p)):
                if not p:pick(s,'PF_sector_missing')
                elif se is None or diff>=-z*se:pick(s,'PF_not_resolved_lower')
            if s and s['prior_E_per_site']==min(c['prior_E_per_site'] for c in rows if c['ansatz']=='slater'):
                pick(s,'best_observed_Slater')
            result.append(dict(geometry=model[0],L1=model[1],L2=model[2],Ns=model[3],Nf=model[4],t=model[5],t1=model[6],t2=model[7],V=model[8],backflow=model[9],jastrow_shells=model[10],
                Q1=sec[0][0],Q2=sec[0][1],point=sec[1],slater_state=s['run_dir'] if s else None,pf_state=p['run_dir'] if p else None,
                slater_seed=s['seed'] if s else None,pf_seed=p['seed'] if p else None,slater_E_per_site=s['prior_E_per_site'] if s else None,
                pf_E_per_site=p['prior_E_per_site'] if p else None,slater_SE=error(s) if s else None,pf_SE=error(p) if p else None,delta_pf_minus_slater=diff,combined_SE=se,
                gap_in_combined_SE=diff/se if se else None,status=status,competitive_slater=competitive,promotion_eligible_even_Nf=bool(int(model[4])%2==0)))
        # Preserve strong competing order branches even when a different
        # best Slater seed is weak-order; restrict to the supplied window.
        sl=[c for c in rows if c['ansatz']=='slater' and c['prior_E_per_site']<=E0+window]
        for order in ('LC','CO'):
            available=[c for c in sl if number(c.get(order)) is not None]
            if not available:continue
            peak=max(float(c[order]) for c in available)
            if peak<=0:continue
            near=[c for c in available if c[order]>=order_window*peak]
            pick(min(near,key=lambda c:c['prior_E_per_site']),'competitive_high_'+order)
    plan=[]
    for i,(key,(c,reasons)) in enumerate(sorted(selected.items(),key=lambda x:(repr(x[1][0]['group']),x[1][0]['prior_E_per_site'],x[0]))):
        # Preserve fields in the standard frozen-plan contract.
        row={k:v for k,v in c.items() if k not in ('geometry','sector','group','self_conjugate','exact_embedding_source_hash')}
        row.update(index=i,reason='ansatz_comparison:'+','.join(sorted(reasons)))
        plan.append(row)
    for row in result:row['slater_selected_for_promotion']=row['slater_state'] in selected
    return result,plan

def plots(items,root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    group=defaultdict(list)
    for c in items:group[c['group']].append(c)
    for i,(key,rows) in enumerate(sorted(group.items(),key=lambda x:repr(x[0]))):
        if not any(c.get('LC') is not None or c.get('CO') is not None for c in rows):continue
        emin=min(c['prior_E_per_site'] for c in rows)
        fig,ax=plt.subplots(1,2,figsize=(10,4.4),sharey=True)
        for axis,order in zip(ax,('LC','CO')):
            for ans,marker,col in [('slater','o','#2166ac'),('pfaffian','s','#b2182b')]:
                rr=[c for c in rows if c['ansatz']==ans and c.get(order) is not None]
                if not rr:continue
                axis.errorbar([c[order] for c in rr],[1e3*(c['prior_E_per_site']-emin)/abs(key[5]) for c in rr],
                    yerr=[1e3*(error(c) or 0.)/abs(key[5]) for c in rr],fmt=marker,c=col,alpha=.7,label=ans,linestyle='none')
            best=min(rows,key=lambda c:c['prior_E_per_site'])
            if best.get(order) is not None:axis.scatter(best[order],0,marker='*',s=160,c='#ffc32b',edgecolor='black',zorder=10,label='Observed lowest')
            axis.grid(alpha=.2);axis.set_xlabel(order+' intertriangle')
            if axis.get_legend_handles_labels()[0]:axis.legend(fontsize=8)
        ax[0].set_ylabel(r'$(E-E_{min})/N\;(10^{-3}t)$')
        fig.suptitle(f'{key[3]} sites, Nf={key[4]}, V/t={key[8]/key[5]:g} | strict observed candidates')
        fig.tight_layout();fig.savefig(root/f'ansatz_energy_vs_order_model_{i:03d}.png',dpi=150);plt.close(fig)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('sources',type=Path,nargs='+',help='Strict candidates CSV/directory or immutable frozen plans')
 p.add_argument('--output',type=Path,required=True);p.add_argument('--within-sigma',type=float,default=3.)
 p.add_argument('--energy-window',type=float,default=.002,help='Observed per-site energy window in Hamiltonian units, not a bound')
 p.add_argument('--order-window',type=float,default=.8);p.add_argument('--all-missing',action='store_true');p.add_argument('--no-plots',action='store_true')
 a=p.parse_args()
 if not np.isfinite([a.within_sigma,a.energy_window,a.order_window]).all() or min(a.within_sigma,a.energy_window)<0 or not 0<a.order_window<=1:p.error('Invalid selection controls')
 rr=candidates(a.sources);table,plan=compare(rr,a.within_sigma,a.energy_window,a.order_window,a.all_missing);a.output.mkdir(parents=True,exist_ok=True)
 if table:
    with (a.output/'ansatz_sector_comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
 frozen=a.output/'slater_to_pf_promotion_plan.json'
 doc=dict(format='frozen_vmc_remeasurement_v1',candidates=plan)
 if frozen.exists() and read(frozen)!=doc:raise ValueError('Frozen promotion plan already exists and differs; choose a new output directory')
 frozen.write_text(json.dumps(doc,indent=2)+'\n')
 if not a.no_plots:plots(rr,a.output)
 print(f'{len(rr)} immutable projected candidates; {len(table)} physical model/sector comparisons; {len(plan)} exact Slater→PF warm starts')
 if plan:
    destination=shlex.quote(str(a.output/'pf_promoted'))
    print(f'PROMOTION_PLAN={shlex.quote(str(frozen))} OUT_ROOT={destination} sbatch --array=0-{len(plan)-1} ed_benchmark/vmc_zeroT/slurm_promote_slater_to_pf_cpu.sh')
 print('Observed estimates only; retain independent final energy/ESS checks and PF-only branches.')
if __name__=='__main__':main()
