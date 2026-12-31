#!/usr/bin/env python3
"""Read completed Slater summaries while Slurm jobs continue; no sampling."""
import argparse,csv,fcntl,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from run_unrestricted_vmc import write_csv

def strict_lineage(rows,chosen):
    """Trace the actual parent checkpoints of the strict VMC winner.
    Stop at raw (a previous V raw continuation is not a symmetry step).
    Never replace a missing parent by a different phase or seed.
    """
    lookup={str(Path(r['run_dir']).resolve()):r for r in rows}
    if chosen is None:return [],False
    path=str(Path(chosen['run_dir']).resolve());seen=set();out=[];missing=False
    while path not in seen:
        seen.add(path);r=lookup.get(path)
        if r is None:
            missing=True;break
        out.append(r)
        if r.get('level')=='raw':break
        try:conf=json.loads((Path(path)/'config.json').read_text())
        except (OSError,ValueError):missing=True;break
        parent=conf.get('source_run')
        if not parent:missing=True;break
        parent_path=str(Path(parent).resolve())
        if parent_path in seen:missing=True;break
        path=parent_path
    return list(reversed(out)),missing

def collect(root):
    root=Path(root).resolve();dest=root/'scan';dest.mkdir(parents=True,exist_ok=True)
    with (dest/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        by={}
        for p in sorted(root.rglob('slater_scan_*.csv')):
            if dest in p.parents:continue
            with p.open() as f:
                for r in csv.DictReader(f):
                    try:
                        r['V']=float(r['V']);r['E_per_site']=float(r['E_per_site'])
                        if not np.isfinite(r['E_per_site']):continue
                    except (ValueError,KeyError):continue
                    by[(r['run_dir'],r['final_parameter_sha256'])]=r
        rows=list(by.values())
        if not rows:return []
        models={tuple(r.get(k) for k in ('geometry','L1','L2','Ns','Nf','t','t1','t2','backflow','jastrow_shells')) for r in rows}
        if len(models)!=1:raise ValueError('Mixed physical Slater models under this root; analyze separate OUT_ROOT directories')
        tmp=dest/'correlation_scan.tmp';write_csv(tmp,rows);tmp.replace(dest/'correlation_scan.csv')
        groups=defaultdict(list)
        for r in rows:groups[(r['V'],r['seed'])].append(r)
        best=[]
        for (V,seed),rr in groups.items():
            raw=[r for r in rr if r['level']=='raw']
            vap=[r for r in rr if r['level']!='raw']
            for name,cc in [('raw',raw),('best_vap',vap)]:
                if cc:best.append(dict(min(cc,key=lambda r:r['E_per_site']),selection=name))
        write_csv(dest/'best_per_seed.csv',best)
        from vmc_symmetry_selection import completed_selection
        from vmc_sector_coverage_summary import coverage_model,write_summary
        coverage=[];final_paths=set();strict_paths=set()
        for p in sorted(root.rglob('raw_sector_screen.json')):
            try:
                d=json.loads(p.read_text());c=json.loads((p.parent/'sector_coverage.json').read_text())
            except (OSError,ValueError):continue
            model_metadata=coverage_model(d.get("raw"));family="signed" if d.get("identity",{}).get("gauge_sectors") or any(str(x.get("id","")).startswith("g") for x in d.get("sectors",[])) else "ordinary"
            scheduled=set(c.get('scheduled',[]))
            partners={x['tr_partner']:x['id'] for x in c.get('shortlist',[]) if x.get('tr_partner') not in (None,x['id']) and x['tr_partner'] not in scheduled}
            for r in d.get('sectors',[]):
                result=p.parent/r['id']/'sector_result.json'
                try:finished=json.loads(result.read_text())
                except (OSError,ValueError):finished={}
                if finished.get('complete') and (finished.get('best') or {}).get('state'):
                    final_paths.add(str(Path(finished['best']['state']).resolve()))
                strict,status=completed_selection(finished)
                if strict:strict_paths.add(str(Path(strict['state']).resolve()))
                partner=partners.get(r['id']);sector_best=(finished.get('best') or {})
                optim_status='complete' if finished.get('complete') else ('unresolved' if finished else 'pending')
                if r['id'] not in scheduled:
                    optim_status='not_selected'
                    if partner:
                        info=p.parent/partner/'TR_partner'/'partner.json'
                        try:tr=json.loads(info.read_text())
                        except (OSError,ValueError):tr={}
                        if tr.get('exact_conjugation'):
                            optim_status='TR_equivalent_not_independently_optimized'
                            sector_best=dict(E_per_site=tr.get('E_per_site'),state=str(info.parent));status='complex_TR_pair'
                        else:optim_status='TR_partner_pending_or_legacy'
                coverage.append(dict(**model_metadata,projector_family=family,raw=d.get("raw"),full_symmetry_status=status,best_full_symmetry_E_per_site=(strict or {}).get('E_per_site'),best_full_symmetry_state=(strict or {}).get("state"),
                    V=d['V'],seed=d['seed'],scheduled=r['id'] in scheduled,optimization_status=optim_status,tr_equivalent_to=partner,
                    complete=finished.get('complete',False),best_E_per_site=sector_best.get('E_per_site'),best_state=sector_best.get('state'),**r))
        if coverage:
            write_csv(dest/'sector_search_coverage.csv',coverage)
            write_summary(dest,coverage)
        final=[r for r in rows if str(Path(r['run_dir']).resolve()) in final_paths]
        final_byseed=[]
        for v,s in groups:
            cc=[r for r in final if r['V']==v and r['seed']==s]
            if cc:final_byseed.append(min(cc,key=lambda r:r['E_per_site']))
        if final_byseed:
            write_csv(dest/'best_completed_per_seed.csv',final_byseed)
            wins=[min([r for r in final_byseed if r['V']==v],key=lambda r:r['E_per_site']) for v in sorted({r['V'] for r in final_byseed})]
            write_csv(dest/'final_winners.csv',wins)
        strict=[r for r in rows if str(Path(r['run_dir']).resolve()) in strict_paths]
        strict_byseed=[]
        for v,s in groups:
            cc=[r for r in strict if r['V']==v and r['seed']==s]
            if cc:strict_byseed.append(min(cc,key=lambda r:r['E_per_site']))
        strict_wins=[min([r for r in strict_byseed if r['V']==v],key=lambda r:r['E_per_site']) for v in sorted({r['V'] for r in strict_byseed})]
        if strict_byseed:
            write_csv(dest/'strict_full_symmetry_candidates.csv',strict)
            write_csv(dest/'strict_full_symmetry_per_seed.csv',strict_byseed)
            write_csv(dest/'strict_full_symmetry_winners.csv',strict_wins)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        vs=sorted({r['V'] for r in rows})
        fields=[('competition_LC_opposite_intertriangle_qmax','LC opposite'),('competition_CO_full_intertriangle_qmax','CO full'),
                ('competition_CDW_full_intertriangle_qmax','CDW full')]
        fig,ax=plt.subplots(1,3,figsize=(12,4))
        for axis,(k,label) in zip(ax,fields):
            for name in ('raw','best_vap'):
                pts=[]
                for v in vs:
                    c=[r for r in best if r['V']==v and r['selection']==name]
                    if c:
                        win=min(c,key=lambda r:r['E_per_site'])
                        try:pts.append((v,float(win[k])))
                        except (KeyError,ValueError):pass
                if pts:axis.plot(*zip(*pts),'o-',label=name)
            axis.set(xlabel='V/t',ylabel=label+' (intertriangle)');axis.grid(alpha=.2);axis.legend()
        fig.tight_layout();fig.savefig(dest/'correlation_vs_V.png',dpi=170);plt.close(fig)
        if strict_wins:
            fig,ax=plt.subplots(1,3,figsize=(12,4))
            for axis,(k,label) in zip(ax,fields):
                pts=[]
                for win in strict_wins:
                    try:pts.append((win['V'],float(win[k])))
                    except (KeyError,ValueError):pass
                if pts:axis.plot(*zip(*pts),'o-',label='fully symmetry-resolved winner')
                axis.set(xlabel='V/t',ylabel=label+' (intertriangle)');axis.grid(alpha=.2);axis.legend()
            fig.tight_layout();fig.savefig(dest/'strict_full_symmetry_vs_V.png',dpi=170);plt.close(fig)
        for V in vs:
            rr=[r for r in best if r['V']==V]
            if not rr:continue
            emin=min(r['E_per_site'] for r in rr)
            fig,axes=plt.subplots(1,2,figsize=(10,4.5))
            for ax,(k,label) in zip(axes,fields[:2]):
                for name,color,marker in [('raw','.55','o'),('best_vap','C0','o')]:
                    for r in rr:
                        if r['selection']!=name:continue
                        try:x=float(r[k]);err=float(r['chain_error_per_site'])*1e3
                        except (ValueError,KeyError):continue
                        ax.errorbar(x,(r['E_per_site']-emin)*1e3,yerr=err,fmt=marker,color=color,
                                    mfc='none' if name=='raw' else color,alpha=.75)
                for seed,col in [('lc_opposite','C3'),('ps_co_even','C2')]:
                    a=[r for r in rr if r['seed']==seed and r['selection']=='raw']
                    b=[r for r in rr if r['seed']==seed and r['selection']=='best_vap']
                    try:
                        if a and b:
                            x1,y1=float(a[0][k]),1e3*(a[0]['E_per_site']-emin)
                            x2,y2=float(b[0][k]),1e3*(b[0]['E_per_site']-emin)
                            ax.annotate('',(x2,y2),(x1,y1),arrowprops={'arrowstyle':'->','color':col})
                            ax.scatter(x2,y2,c=col,marker='D',label=seed)
                    except (KeyError,ValueError):pass
                win=min(rr,key=lambda r:r['E_per_site'])
                try:ax.scatter(float(win[k]),0,c='gold',edgecolors='k',marker='*',s=130,label='lowest measured')
                except (KeyError,ValueError):pass
                ax.set(xlabel=label+' (intertriangle)',ylabel='(E-Emin)/N [1e-3 t]');ax.grid(alpha=.2)
                ax.legend(fontsize=8)
            fig.suptitle(f'Slater, V/t={V:g} | raw vs best sector');fig.tight_layout()
            fig.savefig(dest/f'energy_vs_order_V{V:g}.png',dpi=180);plt.close(fig)
            # The original user's stage-wise and fixed-final-seed LC–CO paths.
            levs=['raw','sector_vap','time_reversal','release'];vrows=[r for r in rows if r['V']==V]
            chosen=next((r for r in strict_wins if r['V']==V),None)
            fixed,missing_parent=strict_lineage(vrows,chosen)
            stage_best=[]
            for lev in levs:
                subset=[r for r in vrows if r['level']==lev]
                if subset:stage_best.append(min(subset,key=lambda r:r['E_per_site']))
            if fixed:
                write_csv(dest/f'fixed_strict_lineage_V{V:g}.csv',fixed)
            else:
                path=dest/f'fixed_strict_lineage_V{V:g}.csv'
                if path.exists():path.unlink()  # never leave a stale winner path
            for label,data in [('stage_winners',stage_best),('fixed_final',fixed)]:
                fig,ax=plt.subplots(figsize=(6,5));pts=[]
                for r in data:
                    try:x,y=(float(r[k]) for k,_ in fields[:2])
                    except (ValueError,KeyError):continue
                    pts.append((x,y))
                    def error(key):
                        try:
                            v=float(r.get(key+'_error'));return v if np.isfinite(v) and v>=0 else None
                        except (TypeError,ValueError):return None
                    ax.errorbar(x,y,xerr=error(fields[0][0]),yerr=error(fields[1][0]),fmt='o',
                                capsize=2,label=r['level']+' '+r['seed'])
                for xy1,xy2 in zip(pts,pts[1:]):
                    if xy1!=xy2:
                        ax.annotate('',xy=xy2,xytext=xy1,arrowprops={'arrowstyle':'->','color':'.5','shrinkA':5,'shrinkB':5})
                if label=='fixed_final':
                    if not pts:ax.text(.5,.5,'No fully symmetry-resolved winner yet',transform=ax.transAxes,ha='center')
                    elif missing_parent:ax.text(.02,.02,'Earlier parent not measured',transform=ax.transAxes,ha='left',fontsize=8)
                title=f'V/t={V:g} '+('actual strict winner lineage' if label=='fixed_final' else 'lowest energy at each stage')
                ax.set(xlabel='LC opposite (intertriangle)',ylabel='CO full (intertriangle)',title=title)
                if pts:ax.legend()
                fig.tight_layout();fig.savefig(dest/f'{label}_V{V:g}.png',dpi=170);plt.close(fig)
        return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();collect(a.root)
