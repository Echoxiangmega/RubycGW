#!/usr/bin/env python3
"""Per-V LC–CO trajectories: stage-wise winners versus one final winning seed.

Read only exact staged manifests; choose by energy, and follow actual parameter
ancestry, not a seed name (shells and stochastic replicas can share a name).
"""
import argparse
import csv
import fcntl
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from collect_fullpf_vap_scan import read, finite, model, model_key, same_model, digest, projection_label

ORDER_ALIASES={'lc_opposite':'S_LC_opposite','lc_same':'S_LC_same',
               'co':'CO_ps_xy_qmax','co_even':'CO_ps_even_xy_qmax','co_odd':'CO_ps_odd_xy_qmax',
               'co_e':'S_CO_E_over_Ntriangle','cdw':'S_CO_N_over_Ntriangle'}

def order_key(value):
    return ORDER_ALIASES.get(value.lower(),value)


def level_signature(plan):
    # Distinguish C3 vs C3v projection and omitted symmetry operations.
    def group(s):
        point=s.get('point','none')
        if point.startswith('sg_') or (s.get('projection') or {}).get('gauge_compensated'):return 'gauge-compensated little group'
        if s.get('level')=='sector_vap':return 'actual little group'
        return ('none' if point=='none' else 'C3' if point.startswith('c3') else 'actual little group' if point.startswith('lg_') else 'C3v')
    return tuple((s['level'],s['momentum'].lower()!='off',group(s),bool(s['tr'])) for s in plan)


def load_manifest(path,cache=None):
    m=read(path)
    if not m.get('plan') or not m.get('records'):
        return None
    raw=Path(m['raw_dir'])
    rc=read(raw/'config.json'); rs=read(raw/'summary.json')
    md=model(rc,rs)
    if not rc or not rs or digest(raw,rs,verify=True,cache=cache)!=m.get('raw_parameter_sha256'):
        raise ValueError('Raw ancestor missing or hash invalid')
    stage_plan=m['plan']
    levels=['raw']+[s['level'] for s in stage_plan]
    rows=[]
    prev=None
    for i,r in enumerate(m['records']):
        if i>=len(levels) or r['index']!=i or r['level']!=levels[i] or r['parent_parameter_sha256']!=prev:
            raise ValueError('Broken staged parameter ancestry')
        run=Path(r['run_dir']); report=read(run/'summary.json'); cfg=read(run/'config.json')
        sha=r['parameter_sha256']
        if digest(run,report,verify=True,cache=cache)!=sha or not same_model(md,model(cfg,report)):
            raise ValueError('Saved staged parameters or model differ from manifest')
        if i:
            spec=stage_plan[i-1]
            if (cfg.get('source_theta_sha256')!=prev or cfg.get('projection')!=spec['projection']
                    or r.get('projection')!=spec['projection'] or report.get('steps_completed')!=spec['steps']):
                raise ValueError('Staged projector, source or training budget mismatch')
        else:
            if run.resolve()!=raw.resolve() or sha!=m['raw_parameter_sha256']:
                raise ValueError('Raw record is not the actual ancestor')
        measurement=Path(r['measurement_dir'])
        obs=read(measurement/'observables.json')
        meas=read(measurement/'summary.json')
        if measurement.resolve()!=run.resolve():
            if meas.get('source_theta_sha256')!=sha:
                raise ValueError('Association measurement has unexpected parameter hash')
        vals={**meas,**obs}
        error=report.get('chain_error_per_site',report.get('E_per_site_chain_error'))
        if error is None and finite(report.get('E_error')) and md['Ns']:
            error=report['E_error']/md['Ns']
        rows.append({**vals,**md,'level':r['level'],'index':i,'seed':str(rc.get('seed',rs.get('seed','?'))),
            'ansatz':rc.get('ansatz','pfaffian'),'shell_sector':rc.get('shell_sector'),
            'shell_index':rc.get('shell_index'),'rng_seed':rc.get('rng_seed'),
            'sector':projection_label(r.get('projection')),'E_per_site':report.get('E_per_site'),
            'E_per_site_error':error,'parameter_sha256':sha,'parent_parameter_sha256':prev,
            'raw_dir':str(raw),'run_dir':str(run),'measurement_dir':str(measurement),
            'workflow':str(path.parent),'is_final':bool(r.get('is_final'))})
        prev=sha
    return dict(path=str(path),kind=m.get('workflow_kind'),signature=level_signature(stage_plan),levels=levels,
                rows=rows,blocked=m.get('blocked_stage'),complete=bool(m.get('complete') and len(rows)==len(levels) and rows[-1]['is_final']))


def select(workflows):
    levels=workflows[0]['levels']
    winners=[]; counts=[]; gaps=[]
    for i,level in enumerate(levels):
        # Repeat workflows can use the same raw ancestor. Deduplicate identical
        # physical training outputs without conflating distinct replicas.
        candidates={}
        for w in workflows:
            if len(w['rows'])<=i: continue
            r=w['rows'][i]
            if not finite(r.get('E_per_site')): continue
            candidates[(r['run_dir'],r['parameter_sha256'])]=r
        ranked=sorted(candidates.values(),key=lambda r:(r['E_per_site'],r['run_dir']))
        counts.append(len(ranked))
        winners.append(ranked[0] if ranked else None)
        if len(ranked)>1:
            gap=ranked[1]['E_per_site']-ranked[0]['E_per_site']
            errors=[ranked[j].get('E_per_site_error') for j in (0,1)]
            sigma=float(np.hypot(*errors)) if all(finite(e) for e in errors) else None
            gaps.append((gap,sigma))
        else:
            gaps.append((None,None))
    complete=[w for w in workflows if w['complete'] and finite(w['rows'][-1].get('E_per_site'))]
    chosen=min(complete,key=lambda w:(w['rows'][-1]['E_per_site'],w['path'])) if complete else None
    fixed=chosen['rows'] if chosen else [None]*len(levels)
    return winners,fixed,counts,gaps,chosen


# Combined-sector training can have different real-component/release paths.
# A lower measured restricted checkpoint is eligible even when a later
# unrestricted update increased the energy. Follow the official selected
# checkpoint, not simply the longest path or last record.
GLOBAL_LEVELS=['raw','sector_vap','time_reversal','release','final_best']


def sector_candidates(workflows,warnings,strict=False):
    by_candidate=defaultdict(list)
    for w in workflows:
        if w.get('kind')!='all_sector_vap' or not w['complete']:
            continue
        folder=Path(w['path']).parent
        if folder.name.startswith('tr_trajectory_'):
            folder=folder.parent
        by_candidate[folder].append(w)
    accepted=[]
    for folder,paths in sorted(by_candidate.items()):
        result=read(folder/'sector_result.json')
        if not result.get('complete'):
            warnings.append(f'Pending sector result: {folder}')
            continue
        coverage=read(folder.parent/'sector_coverage.json')
        if coverage and folder.name not in coverage.get('scheduled',[]):
            warnings.append(f'Excluded non-shortlisted sector: {folder}')
            continue
        if strict:
            from vmc_symmetry_selection import completed_selection
            best,status=completed_selection(result)
            if best is None:continue
        else:best=result.get('best') or {}
        spec=result.get('spec') or {}
        if not best.get('state') or not finite(best.get('E_per_site')):
            warnings.append(f'Missing best checkpoint: {folder}')
            continue
        matching=[]
        for w in paths:
            rows=w['rows']
            if (Path(rows[0]['raw_dir']).resolve()!=Path(spec.get('raw','')).resolve()
                    or rows[0]['parameter_sha256']!=spec.get('raw_sha')):
                continue
            for i,r in enumerate(rows[1:],1):
                if (Path(r['run_dir']).resolve()==Path(best['state']).resolve()
                        and finite(r.get('E_per_site'))
                        and abs(r['E_per_site']-best['E_per_site'])<=1e-10
                        and best.get('measurement')
                        and Path(r['measurement_dir']).resolve()==Path(best['measurement']).resolve()):
                    matching.append((w,i))
        if not matching:
            warnings.append(f'{'Strict' if strict else 'Best'} checkpoint has no verified ancestry: {folder}')
            continue
        # The same complex ancestor appears in both real-component paths.
        # Keep a single actual prefix for the winning checkpoint.
        w,i=min(matching,key=lambda item:(len(item[0]['rows']),item[0]['path']))
        accepted.append(dict(folder=str(folder),paths=paths,prefix=w['rows'][:i+1],best=w['rows'][i]))
    return accepted


def select_global(candidates):
    stage_rows=defaultdict(dict)
    for c in candidates:
        for w in c['paths']:
            for r in w['rows']:
                if r['level'] in GLOBAL_LEVELS and finite(r.get('E_per_site')):
                    stage_rows[r['level']][(r['run_dir'],r['parameter_sha256'])]=r
        r=c['best']
        stage_rows['final_best'][(r['run_dir'],r['parameter_sha256'])]=r
    winners=[];counts=[];gaps=[]
    for level in GLOBAL_LEVELS:
        ranked=sorted(stage_rows[level].values(),key=lambda r:(r['E_per_site'],r['run_dir']))
        counts.append(len(ranked));winners.append(ranked[0] if ranked else None)
        if len(ranked)>1:
            errors=[ranked[j].get('E_per_site_error') for j in (0,1)]
            gaps.append((ranked[1]['E_per_site']-ranked[0]['E_per_site'],
                         float(np.hypot(*errors)) if all(finite(e) for e in errors) else None))
        else:
            gaps.append((None,None))
    chosen=min(candidates,key=lambda c:(c['best']['E_per_site'],c['folder'])) if candidates else None
    prefix={r['level']:r for r in chosen['prefix']} if chosen else {}
    fixed=[prefix.get(level) for level in GLOBAL_LEVELS[:-1]]+[chosen['best'] if chosen else None]
    return winners,fixed,counts,gaps,chosen


def label(r):
    if not r: return 'missing'
    s=r['seed']
    if r.get('shell_sector') is not None:
        s+=f" [{r['shell_sector']}:{r.get('shell_index','?')}]"
    return s


def plot(path,points,levels,counts,xkey,ykey,title,subtitle):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7.1,6.1))
    coords=[];seen={}
    for i,r in enumerate(points):
        if r is None or not finite(r.get(xkey)) or not finite(r.get(ykey)):
            coords.append(None); continue
        x,y=r[xkey],r[ykey]; coords.append((x,y))
        key=(r.get('run_dir'),r.get('parameter_sha256'),r.get('measurement_dir'))
        repeated=seen.get(key) if key[0] else None
        if repeated is not None:
            # final_best can be the identical measured checkpoint as an
            # earlier milestone; show a star rather than overlapping labels
            # and superposing the same error bars.
            ax.scatter(x,y,marker='*',s=170,facecolors='none',edgecolors=f'C{i}',linewidths=1.5,zorder=4,
                       label=f"{i}: {levels[i]} = {repeated} | {label(r)}")
            ax.annotate(f'{i}={repeated}',(x,y),xytext=(8,-16),textcoords='offset points',color=f'C{i}',fontsize=9)
        else:
            seen[key]=i
            xe=r.get(xkey+'_error'); ye=r.get(ykey+'_error')
            ax.errorbar(x,y,xerr=xe if finite(xe) else None,yerr=ye if finite(ye) else None,
                        fmt='o',color=f'C{i}',ms=8,capsize=2,zorder=3,
                        label=f"{i}: {levels[i]} | {label(r)} (n={counts[i]})")
            ax.annotate(str(i),(x,y),xytext=(7,7),textcoords='offset points',color=f'C{i}',fontsize=10)
    for prev,now in zip(coords,coords[1:]):
        if prev is not None and now is not None and prev!=now:
            ax.annotate('',xy=now,xytext=prev,arrowprops=dict(arrowstyle='->',lw=1.5,color='.4',
                        shrinkA=7,shrinkB=7),zorder=2)
    missing=[str(i)+':'+levels[i] for i,x in enumerate(coords) if x is None]
    if missing:
        ax.text(.02,.02,'Not available: '+', '.join(missing),transform=ax.transAxes,
                ha='left',va='bottom',fontsize=8,color='.4',wrap=True)
    names={"competition_LC_opposite_intertriangle_qmax":"LC opposite (intertriangle)",
           "competition_LC_same_intertriangle_qmax":"LC same (intertriangle)",
           "competition_CO_full_intertriangle_qmax":"CO full (intertriangle)",
           "competition_CDW_full_intertriangle_qmax":"CDW full (intertriangle)"}
    ax.set(xlabel=names.get(xkey,xkey),ylabel=names.get(ykey,ykey),title=title)
    ax.grid(alpha=.22)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8,loc='best')
    fig.text(.5,.01,subtitle,ha='center',va='bottom',fontsize=8,wrap=True)
    fig.tight_layout(rect=(0,.04,1,1))
    tmp=path.with_name(path.stem+'.tmp'+path.suffix)
    fig.savefig(tmp,dpi=190);plt.close(fig);tmp.replace(path)


def table(path,levels,winners,fixed,counts,gaps,xkey,ykey,total):
    fields=['selection','level','index','seed','sector','E_per_site','E_per_site_error',
            'energy_gap_to_next','gap_combined_error','n_candidates','n_workflows',xkey,ykey,
            xkey+'_error',ykey+'_error','raw_dir','run_dir','measurement_dir','parameter_sha256',
            'parent_parameter_sha256']
    rows=[]
    for name,points in [('lowest_each_level',winners),('fixed_final_winner',fixed)]:
        for i,(level,r) in enumerate(zip(levels,points)):
            row={k:(r or {}).get(k) for k in fields}
            row.update(selection=name,level=level,index=i,n_candidates=counts[i],n_workflows=total)
            if name=='lowest_each_level':
                row.update(energy_gap_to_next=gaps[i][0],gap_combined_error=gaps[i][1])
            rows.append(row)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--output',type=Path,help='Default ROOT/scan/symmetry_paths')
    p.add_argument('--x-order',default='S_LC_opposite')
    p.add_argument('--y-order',default='CO_ps_xy_qmax')
    p.add_argument('--plot-workers',type=int,default=1,help='Independent PNG workers; CSV/selection remain serial')
    a=p.parse_args(argv)
    a.x_order=order_key(a.x_order);a.y_order=order_key(a.y_order)
    if a.plot_workers<1:p.error('plot-workers must be positive')
    if a.x_order==a.y_order:
        p.error('Choose two distinct observables')
    root=a.root.resolve()
    dest=(a.output or root/'scan'/'symmetry_paths').resolve()
    dest.mkdir(parents=True,exist_ok=True)
    from contextlib import ExitStack
    # Plot processes receive only already validated/selected rows; they
    # never inspect or modify training states. Wait for failures before
    # reporting the analysis as complete, while the parent holds the
    # same collector lock.
    with ExitStack() as stack:
        lock=stack.enter_context((dest/'.collect.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs=[]
        pool=None
        if a.plot_workers>1:
            from concurrent.futures import ProcessPoolExecutor
            from multiprocessing import get_context
            pool=stack.enter_context(ProcessPoolExecutor(a.plot_workers,mp_context=get_context('spawn')))
        def queue_plot(*args):
            if pool is None:plot(*args)
            else:jobs.append(pool.submit(plot,*args))
        groups=defaultdict(list);warnings=[];digest_cache={}
        for file in sorted(root.rglob('symmetry_stages.json')):
            try:
                w=load_manifest(file,digest_cache)
                if w:
                    r=w['rows'][0]
                    groups[(model_key(r),w['signature'],float(r['V']))].append(w)
                    if not w['complete']:
                        warnings.append(f'Incomplete workflow: {file}; {w.get("blocked") or "pending"}')
            except (ValueError,KeyError,OSError) as e:
                warnings.append(f'{file}: {e}')
        # Stable grouping by physical model and degree of symmetry, separate V.
        families={(m,s) for m,s,v in groups}
        for (m,s,v),workflows in sorted(groups.items(),key=lambda x:str(x[0])):
            family=hashlib.sha256(json.dumps([m,s]).encode()).hexdigest()[:10]
            out=dest/(f'model_{family}' if len(families)>1 else '')/('V_'+f'{v:g}')
            out.mkdir(parents=True,exist_ok=True)
            levels=workflows[0]['levels']
            winners,fixed,counts,gaps,chosen=select(workflows)
            near=[str(i) for i,(d,e) in enumerate(gaps) if d is not None and e is not None and d<=e]
            info=f'{len(workflows)} workflows; available counts {counts}'
            if near: info+='; energy gaps <= combined SE at levels '+','.join(near)
            queue_plot(out/'lowest_each_symmetry_LC_CO.png',winners,levels,counts,a.x_order,a.y_order,
                 f'V={v:g}: lowest energy at each symmetry level',info+'; seed may change')
            queue_plot(out/'final_winner_seed_LC_CO.png',fixed,levels,counts,a.x_order,a.y_order,
                 f'V={v:g}: lowest last-stage energy within this layout' if any(w.get('kind')=='all_sector_vap' for w in workflows) else f'V={v:g}: trajectory of final winning seed',
                 info+(' | last-stage winner: '+label(fixed[-1]) if chosen else ' | no completed final stage'))
            table(out/'symmetry_trajectory.csv',levels,winners,fixed,counts,gaps,a.x_order,a.y_order,len(workflows))
        # Independent of layout, compare only verified active sector results.
        # Legacy fixed-irrep paths cannot silently compete with this shortlist.
        global_groups=defaultdict(list)
        for (m,s,v),workflows in groups.items():
            global_groups[(m,v)].extend(w for w in workflows if w.get('kind')=='all_sector_vap')
        for (m,v),workflows in sorted(global_groups.items(),key=lambda item:str(item[0])):
            if not workflows:
                continue
            candidates=sector_candidates(workflows,warnings)
            family=hashlib.sha256(json.dumps(m).encode()).hexdigest()[:10]
            out=dest/'global_sector_winners'/f'model_{family}'/('V_'+f'{v:g}')
            out.mkdir(parents=True,exist_ok=True)
            winners,fixed,counts,gaps,chosen=select_global(candidates)
            info=f'{len(candidates)} completed verified sector candidates; other sectors may be pending or unscheduled'
            queue_plot(out/'lowest_each_symmetry_LC_CO.png',winners,GLOBAL_LEVELS,counts,a.x_order,a.y_order,
                 f'V={v:g}: lowest measured energy at each milestone',
                 info+'; combined-sector stages may be tied or unrestricted')
            queue_plot(out/'final_winner_seed_LC_CO.png',fixed,GLOBAL_LEVELS,counts,a.x_order,a.y_order,
                 f'V={v:g}: best measured sector checkpoint ancestry',
                 info+(' | winner: '+label(chosen['best']) if chosen else ' | no completed candidate')
                 +'; absent/later stages are NA; final_best repeats the selected checkpoint')
            table(out/'symmetry_trajectory.csv',GLOBAL_LEVELS,winners,fixed,counts,gaps,a.x_order,a.y_order,len(candidates))
            # Separate strict real-TR/nonself-TR-pair winner; an observed
            # lower complex sibling is not silently substituted for it.
            strict_candidates=sector_candidates(workflows,warnings,strict=True)
            out_strict=dest/'strict_sector_winners'/f'model_{family}'/('V_'+f'{v:g}')
            out_strict.mkdir(parents=True,exist_ok=True)
            sw,sf,sc,sg,chosen_strict=select_global(strict_candidates)
            info=f'{len(strict_candidates)} completed verified strict candidates; missing sectors are not excluded'
            queue_plot(out_strict/'lowest_each_symmetry_LC_CO.png',sw,GLOBAL_LEVELS,sc,a.x_order,a.y_order,
                 f'V={v:g}: lowest energy at each milestone among resolved candidates',info+'; seed may change')
            queue_plot(out_strict/'final_winner_seed_LC_CO.png',sf,GLOBAL_LEVELS,sc,a.x_order,a.y_order,
                 f'V={v:g}: fully symmetry-resolved winner ancestry',
                 info+(' | strict winner: '+label(chosen_strict['best']) if chosen_strict else ' | no fully resolved candidate')
                 +'; missing milestones are NA')
            table(out_strict/'symmetry_trajectory.csv',GLOBAL_LEVELS,sw,sf,sc,sg,a.x_order,a.y_order,len(strict_candidates))
        for job in jobs:job.result()
        (dest/'warnings.txt').write_text('\n'.join(warnings)+'\n' if warnings else 'No incomplete or invalid workflow manifests.\n')
        print(f'[symmetry scan] {len(groups)} V/model groups; {len(warnings)} warnings; {dest}',flush=True)
    return groups


if __name__=='__main__':
    main()
