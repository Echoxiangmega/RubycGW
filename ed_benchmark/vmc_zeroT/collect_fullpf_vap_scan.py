#!/usr/bin/env python3
"""Collect completed PAV/VAP order measurements and their unrestricted parents.

The primary curves use the original VMC summary fields, WITHOUT rescaling LC,
CO, or CDW. A separate optional figure uses the new dimensionless competition
normalization, only where both runs actually measured it. Selection is by energy,
never by the largest order parameter.
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

# The fields deliberately match unrestricted_observables.py exactly.
PANELS = (
    ('LC (original current units)', [('S_LC_same','LC same'),('S_LC_opposite','LC opposite')]),
    ('In-plane CO (original)', [('CO_ps_even_xy_qmax','CO even'),('CO_ps_odd_xy_qmax','CO odd'),
                               ('CO_ps_xy_qmax','CO full')]),
    ('Charge structure (original)', [('S_CO_N_over_Ntriangle','triangle-total CDW'),
                                    ('S_CO_over_Ntriangle','full site charge')]),
    ('LC: intertriangle', [('S_LC_same_intertriangle','LC same'),
                          ('S_LC_opposite_intertriangle','LC opposite')]),
    ('CO E-mode (original)', [('S_CO_E_over_Ntriangle','CO E full'),
                              ('S_CO_E_intertriangle','CO E intertriangle'),
                              ('S_CO_E_intertriangle_qmax','CO E intertriangle optimized')]),
    ('CDW: intertriangle', [('S_CO_N_intertriangle','triangle-total'),
                           ('S_CO_N_intertriangle_qmax','triangle-total optimized')]),
)
COMPETITION = (
    ('Dimensionless LC', [('competition_LC_same_qmax','same'),
                         ('competition_LC_opposite_qmax','opposite')]),
    ('Dimensionless CO', [('competition_CO_even_qmax','even'),('competition_CO_odd_qmax','odd')]),
    ('Dimensionless CDW', [('competition_CDW_even_qmax','even'),('competition_CDW_odd_qmax','odd')]),
    ('LC without local terms', [('competition_LC_same_intertriangle_qmax','same'),
                                ('competition_LC_opposite_intertriangle_qmax','opposite')]),
    ('CO without local terms', [('competition_CO_even_intertriangle_qmax','even'),
                                ('competition_CO_odd_intertriangle_qmax','odd')]),
    ('CDW without local terms', [('competition_CDW_even_intertriangle_qmax','even'),
                                 ('competition_CDW_odd_intertriangle_qmax','odd')]),
)
MODEL_KEYS = ('geometry','L1','L2','Ns','Nf','t','t1','t2','backflow','jastrow_shells')


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}


def finite(x):
    return isinstance(x,(float,int)) and np.isfinite(x)


def _file_identity(path):
    stat=path.stat()
    return (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)


def digest(root, summary, verify=False, cache=None):
    """Read the saved digest or verify against the actual theta file.

    A cache, when supplied, belongs to one collector invocation only.
    Store the actual hash, not the verdict against a particular summary.
    Recheck the file identity and expected hash on each use, refuse a
    file that changed during the read, and never cache failed reads.
    """
    expected=summary.get('final_parameter_sha256')
    if expected and not verify:
        return expected
    try:
        path=(root/'final_params.npz').resolve()
        before=_file_identity(path) if cache is not None else None
        entry=cache.get(path) if cache is not None else None
        if entry is not None and entry[0]==before:
            actual=entry[1]
        else:
            with np.load(path,allow_pickle=False) as data:
                actual=hashlib.sha256(data['theta'].tobytes()).hexdigest()
            if cache is not None:
                if _file_identity(path)!=before:
                    cache.pop(path,None)
                    return None
                cache[path]=(before,actual)
        return actual if expected is None or actual==expected else None
    except (OSError, KeyError, ValueError):
        return None


def same_model(a,b,with_v=True):
    keys = MODEL_KEYS+('V',) if with_v else MODEL_KEYS
    return all(a.get(k) is not None and a.get(k)==b.get(k) for k in keys)


def model(config,summary):
    m = {k:summary.get(k,config.get(k)) for k in MODEL_KEYS+('V',)}
    m['Nf'] = summary.get('Nf', config.get('nf',m['Nf']))
    return m


def projection_label(p):
    if not p:
        return 'none'
    q = p.get('q')
    qtext = 'off' if q is None else ','.join(f'{float(x):.6g}' for x in q)
    return f"q={qtext}; {p.get('point','none')}; TR={int(bool(p.get('time_reversal')))}"


def find_by_hash(candidates, wanted, predicate=lambda p: True, cache=None):
    if not wanted:
        return None
    visited = set()
    for candidate in candidates:
        if not candidate:
            continue
        p = Path(candidate).expanduser().resolve()
        if p in visited:
            continue
        visited.add(p)
        if (p/'config.json').exists() and (p/'final_params.npz').exists() and predicate(p):
            report=read(p/'summary.json')
            if digest(p,report,cache=cache)==wanted and digest(p,report,verify=True,cache=cache)==wanted:
                return p
    return None


def raw_ancestor(target, index, cache=None):
    visited = set()
    while target not in visited:
        visited.add(target)
        c = read(target/'config.json')
        if c.get('trial_kind')!='fullpf_vap':
            return target
        sha = c.get('source_theta_sha256')
        # Paths can move between the cluster and local analysis. A hash match,
        # not a seed-name guess, identifies the actual parent.
        options = [c.get('source_run'), target.parent/'translation', target.parent/'raw']
        options.extend(index.get(sha,()))
        expected = c.get('source_projection')
        tm=model(c,read(target/'summary.json'))
        def valid_parent(p):
            pc=read(p/'config.json')
            if not same_model(tm,model(pc,read(p/'summary.json'))):
                return False
            if p in visited:
                return False
            if expected is None:
                return pc.get('trial_kind')!='fullpf_vap'
            return pc.get('trial_kind')=='fullpf_vap' and pc.get('projection')==expected
        parent = find_by_hash(options,sha,valid_parent,cache)
        if parent is None:
            return None
        target = parent
    return None


def raw_row(root,cache=None):
    summary = read(root/'summary.json')
    cfg = read(root/'config.json')
    if not summary or not cfg or cfg.get('trial_kind') in ('fullpf_vap','fullpf_vap_measurement'):
        return None
    obs = read(root/'observables.json')
    return {**summary,**obs,**model(cfg,summary),
            'E_per_site_error':summary.get('chain_error_per_site',summary.get('E_per_site_chain_error')),
            'stage':'raw','sector':'unrestricted','branch':str(cfg.get('seed',summary.get('seed','unknown'))),
            'direction':cfg.get('direction',summary.get('direction','up')),
            'optimizer':cfg.get('optimizer',summary.get('optimizer','unknown')),
            'parameter_sha256':digest(root,summary,cache=cache),'run_dir':str(root),'measurement_dir':str(root)}


def collect(root,raw_roots=(),digest_cache=True):
    warnings,projected,raws = [],[],{}
    cache={} if digest_cache else None
    index=defaultdict(list)
    # Index complete training states by parameter hash. Raw roots are optional:
    # the original source path recorded by run_fullpf_vap works by default.
    root_summaries=list(root.rglob('summary.json'))
    for r in (root,*raw_roots):
        for p in (root_summaries if r==root else r.rglob('summary.json')):
            d=p.parent
            c=read(d/'config.json')
            if c.get('trial_kind')=='fullpf_vap_measurement':
                continue
            h=read(p).get('final_parameter_sha256')
            if h:
                index[h].append(d)
    for f in sorted(root_summaries):
        d=f.parent
        c=read(d/'config.json')
        if c.get('trial_kind')!='fullpf_vap_measurement':
            continue
        z=read(f)
        if not z or not any(k in z for k in ('S_LC_same','CO_ps_xy_qmax','S_CO_N_over_Ntriangle')):
            warnings.append(f'No LC/CO/CDW measurement: {d}')
            continue
        sha=z.get('source_theta_sha256',c.get('source_theta_sha256'))
        def valid_target(p):
            tc=read(p/'config.json')
            return (tc.get('trial_kind')=='fullpf_vap' and tc.get('projection')==c.get('projection')
                    and same_model(model(c,z),model(tc,read(p/'summary.json'))))
        target=find_by_hash([c.get('source_run'),d.parent/'target',*index.get(sha,())],sha,valid_target,cache)
        if target is None:
            warnings.append(f'Unverified target, skipping: {d}')
            continue
        tc=read(target/'config.json'); ts=read(target/'summary.json')
        meta=read(target/'symmetry_stage_meta.json')
        if meta and not meta.get('is_final',False):
            continue  # Staged workflow intermediate points have their own plots.
        if tc.get('trial_kind')!='fullpf_vap' or not ts:
            warnings.append(f'Not a complete projected training run: {target}')
            continue
        m=model(c,z); tm=model(tc,ts)
        if not same_model(m,tm) or c.get('projection')!=tc.get('projection'):
            warnings.append(f'Incompatible measurement and training state: {d}')
            continue
        sec=projection_label(tc['projection'])
        stage='VAP' if (meta.get('workflow_kind')=='all_sector_vap' or ts.get('steps_completed',tc.get('steps',0))>0) else 'PAV'
        parent=raw_ancestor(target,index,cache)
        raw=None if parent is None else raw_row(parent,cache)
        if raw is None or not same_model(raw,m):
            warnings.append(f'Matching original unrestricted summary unavailable: {d}')
            raw=None
        else:
            raws[str(parent)]=raw
        projected.append({**z,**tm,'E_per_site':ts.get('E_per_site'),
            'E_per_site_error':ts.get('chain_error_per_site',ts.get('E_per_site_chain_error')),
            'stage':stage,'sector':sec,'branch':str((raw or {}).get('branch',c.get('seed','unknown'))),
            'direction':(raw or {}).get('direction','unknown'),
            'optimizer':(raw or {}).get('optimizer','unknown'),
            'parameter_sha256':sha,'raw_run_dir':str(parent) if raw else None,
            'run_dir':str(target),'measurement_dir':str(d)})
    # Optional raw roots may include completed branches not used as a projection
    # start. Retain these for an honest lowest-energy unrestricted comparison.
    for r in raw_roots:
        for f in r.rglob('summary.json'):
            item=raw_row(f.parent,cache)
            if item is not None and any(same_model(item,p) for p in projected):
                raws[str(f.parent.resolve())]=item
    best={}
    for r in projected:
        key=(r['run_dir'],r['parameter_sha256'])
        old=best.get(key)
        if old is None or (r.get('observable_samples',0),r['measurement_dir'])>(old.get('observable_samples',0),old['measurement_dir']):
            best[key]=r
    if len(best)<len(projected):
        warnings.append('Repeated measurements: kept the largest observable_samples per target state.')
    return list(raws.values())+list(best.values()),warnings


def model_key(row):
    return tuple(row.get(k) for k in MODEL_KEYS)


def curve_points(rows):
    """Lowest independently evaluated energy at each V per stage."""
    chosen={}
    for r in rows:
        if not finite(r.get('E_per_site')):
            continue
        key=(r['stage'],float(r['V']))
        old=chosen.get(key)
        if old is None or (r['E_per_site'],r['run_dir'])<(old['E_per_site'],old['run_dir']):
            chosen[key]=r
    return sorted(chosen.values(),key=lambda x:(x['stage'],x['V']))


def compact(row):
    # Keep all numeric observations, sector, and provenance; avoid hundreds of
    # nested training-history fields in the scan table.
    keys=('stage','sector','branch','direction','optimizer','run_dir','measurement_dir','raw_run_dir',
          'parameter_sha256','observable_samples','E_per_site','E_per_site_error',*MODEL_KEYS,'V')
    return {**{k:row.get(k) for k in keys},
            **({'full_symmetry_status':row['full_symmetry_status']} if 'full_symmetry_status' in row else {}),
            **{k:v for k,v in row.items() if k.startswith(('S_LC_','S_CO_','CO_','S_ps_',
                'competition_','sc_')) and (finite(v) or v is None or isinstance(v,str) or (k.endswith('_q') and isinstance(v,list)))}}


def write_table(path,rows):
    import csv
    compacted=[compact(r) for r in rows]
    if not compacted:
        return
    fields=list(dict.fromkeys(k for r in compacted for k in r))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader();w.writerows(compacted)
    tmp.replace(path)


def plot(path, rows, panels, all_branches=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    stages={'raw':('o','--'),'PAV':('s',':'),'VAP':('^','-')}
    fig, axes=plt.subplots(2,3,figsize=(15,8),sharex=True)
    for ax,(title,fields) in zip(axes.ravel(),panels):
        for j,(key,name) in enumerate(fields):
            color=f'C{j}'
            groups=defaultdict(list)
            for r in rows:
                if all_branches:
                    kind=(r['stage'],r['branch'],r['sector'],r.get('optimizer'),r.get('direction'))
                else:
                    kind=(r['stage'],)
                groups[kind].append(r)
            seen=set()
            for kind,rr in sorted(groups.items(),key=lambda x:str(x[0])):
                rr=sorted(rr,key=lambda r:r['V'])
                xx=[r['V'] for r in rr]
                yy=[float(r[key]) if finite(r.get(key)) else np.nan for r in rr]
                if not np.isfinite(yy).any():
                    continue
                err=[float(r[key+'_error']) if finite(r.get(key+'_error')) else np.nan for r in rr]
                marker,ls=stages[kind[0]]
                label=f'{name} | {kind[0]}'
                label=label if label not in seen else '_nolegend_'
                seen.add(f'{name} | {kind[0]}')
                ax.plot(xx,yy,color=color,marker=marker,linestyle=ls,ms=3 if all_branches else 5,
                        alpha=.32 if all_branches else .94,label=label)
                if not all_branches and np.isfinite(err).any():
                    ax.errorbar(xx,yy,yerr=err,fmt='none',ecolor=color,alpha=.55,capsize=2)
        ax.axhline(0,lw=.6,color='.6')
        ax.set(title=title,xlabel='V',ylabel='structure factor')
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7,ncol=2)
        else:
            ax.text(.5,.5,'not measured',transform=ax.transAxes,ha='center',color='.5')
    fig.suptitle('All measured branches (not averaged)' if all_branches else
                 'Lowest measured energy per V and stage; identical observable definitions',fontsize=12)
    fig.tight_layout()
    tmp=path.with_name(path.stem+'.tmp'+path.suffix)
    fig.savefig(tmp,dpi=180); plt.close(fig); tmp.replace(path)


def write_sector_coverage(root,dest):
    import csv
    from vmc_symmetry_selection import completed_selection
    from vmc_sector_coverage_summary import coverage_model,write_summary
    rows=[];strict_rows=[]
    for screen in sorted(root.rglob('raw_sector_screen.json')):
        data=read(screen)
        raw=Path(data.get('raw',''))
        cfg=read(raw/'config.json')
        model_metadata=coverage_model(raw);family='signed' if data.get('identity',{}).get('gauge_sectors') or any(str(x.get('id','')).startswith('g') for x in data.get('sectors',[])) else 'ordinary'
        coverage=read(screen.parent/'sector_coverage.json')
        scheduled=set(coverage.get('scheduled',[]))
        selected={r['id']:r for r in coverage.get('selection',[])}
        partners={r['tr_partner']:r['id'] for r in selected.values()
                  if r.get('tr_partner') not in (None,r['id']) and r['tr_partner'] not in scheduled}
        for sector in data.get('sectors',[]):
            sid=sector['id'];result=read(screen.parent/sid/'sector_result.json')
            best=result.get('best') or {}
            status='complete' if result.get('complete') else ('unresolved' if result else 'pending')
            partner=partners.get(sid)
            if not result and coverage and sid not in scheduled:
                status='not_selected'
                if partner:
                    partner_path=screen.parent/partner/'TR_partner'/'partner.json'
                    tr_info=read(partner_path)
                    if tr_info.get('exact_conjugation'):
                        status='TR_equivalent_not_independently_optimized'
                        best=dict(E_per_site=tr_info.get('E_per_site'),E_per_site_error=tr_info.get('E_per_site_error'),
                            state=str(partner_path.parent),kind='exact_TR_partner')
                    else:status='TR_partner_pending'
            strict,strict_status=completed_selection(result)
            if strict:
                state=Path(strict['state']);measurement=Path(strict.get('measurement',strict['state']))
                sc=read(state/'config.json');ss=read(state/'summary.json');mc=read(measurement/'config.json');ms=read(measurement/'summary.json')
                h=digest(state,ss)
                if (h and ss and ms and (measurement.resolve()==state.resolve() or
                    (ms.get('source_theta_sha256',mc.get('source_theta_sha256'))==h and
                     same_model(model(sc,ss),model(mc,ms))))):
                    strict_rows.append({**ms,**model(sc,ss),'stage':'VAP','sector':projection_label(sc.get('projection')),
                        'branch':str(sc.get('seed',cfg.get('seed',data.get('seed','unknown')))),
                        'direction':cfg.get('direction','unknown'),'optimizer':cfg.get('optimizer','unknown'),
                        'parameter_sha256':h,'raw_run_dir':str(raw),'run_dir':str(state),'measurement_dir':str(measurement),
                        'E_per_site':ss.get('E_per_site'),'E_per_site_error':ss.get('chain_error_per_site'),
                        'full_symmetry_status':strict_status})
            rows.append(dict(**model_metadata,projector_family=family,scheduled=sid in scheduled,V=cfg.get('V',data.get('V')),seed=cfg.get('seed',data.get('seed')),raw=str(raw),
                       full_symmetry_status=strict_status,best_full_symmetry_E_per_site=(strict or {}).get('E_per_site'),
                       best_full_symmetry_state=(strict or {}).get('state'),
                       momentum=sector['momentum'],point=sector['point'],
                       raw_weight=sector['weight'],raw_weight_error=sector['weight_error'],
                       raw_PAV_E_per_site=sector.get('pav_E_per_site'),
                       raw_PAV_E_per_site_error=sector.get('pav_E_per_site_error'),
                       screen_status=sector['status'],optimization_status=status,
                       selection_reason=selected.get(sid,{}).get('selection_reason'),tr_equivalent_to=partner,
                       best_E_per_site=best.get('E_per_site'),best_E_per_site_error=best.get('E_per_site_error'),
                       best_state=best.get('state'),best_kind=best.get('kind')))
    if strict_rows:
        write_table(dest/'strict_full_symmetry_candidates.csv',strict_rows)
        groups=defaultdict(list)
        for row in strict_rows:groups[model_key(row)].append(row)
        for key,group in groups.items():
            out=dest if len(groups)==1 else dest/f'model_{hashlib.sha256(json.dumps(key).encode()).hexdigest()[:10]}'
            out.mkdir(parents=True,exist_ok=True)
            byseed={}
            for row in group:
                if not finite(row.get('E_per_site')):continue
                k=(row['V'],row['branch'])
                if k not in byseed or row['E_per_site']<byseed[k]['E_per_site']:byseed[k]=row
            write_table(out/'strict_full_symmetry_per_seed.csv',list(byseed.values()))
            wins=curve_points(list(byseed.values()))
            write_table(out/'strict_full_symmetry_winners.csv',wins)
            if wins:plot(out/'strict_full_symmetry_vs_V.png',wins,COMPETITION)
    if rows:
        path=dest/'sector_search_coverage.csv';tmp=path.with_suffix('.tmp')
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        tmp.replace(path)
        write_summary(dest,rows)
        print('Sector coverage:',sum(r['optimization_status']=='complete' for r in rows),'independently optimized,',sum(r['optimization_status']=='TR_equivalent_not_independently_optimized' for r in rows),'exact TR partners /',len(rows),'screened; shortlist is NOT an exhaustive ground-state proof',flush=True)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='OUT_ROOT containing run_*/order/summary.json')
    p.add_argument('--raw-root',type=Path,action='append',default=[],help='Optional moved unrestricted results (repeatable)')
    p.add_argument('--output',type=Path,help='Default: ROOT/scan')
    args=p.parse_args(argv)
    root=args.root.resolve()
    if not root.is_dir():
        p.error('Scan root does not exist')
    dest=(args.output or root/'scan').resolve(); dest.mkdir(parents=True,exist_ok=True)
    with (dest/'.collect.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        write_sector_coverage(root,dest)
        rows,warnings=collect(root,[x.resolve() for x in args.raw_root])
        if not rows:
            print('No complete order measurements yet.')
            if warnings:
                print('\n'.join(warnings))
            return
        groups=defaultdict(list)
        for row in rows:
            groups[model_key(row)].append(row)
        summary_files=('correlation_scan.csv','lowest_energy_scan.csv','correlation_vs_V.png',
                       'correlation_branches_vs_V.png','dimensionless_competition_vs_V.png','scan_model.json')
        if len(groups)>1:
            # A directory may gain another model as array jobs finish. Avoid
            # leaving a stale single-model top-level plot alongside split results.
            for name in summary_files:
                (dest/name).unlink(missing_ok=True)
        for m,group in sorted(groups.items(),key=lambda x:str(x[0])):
            model_id=hashlib.sha256(json.dumps(m).encode()).hexdigest()[:10]
            out=dest if len(groups)==1 else dest/f'model_{model_id}'
            out.mkdir(parents=True,exist_ok=True)
            selected=curve_points(group)
            write_table(out/'correlation_scan.csv',group)
            write_table(out/'lowest_energy_scan.csv',selected)
            plot(out/'correlation_vs_V.png',selected,PANELS)
            plot(out/'correlation_branches_vs_V.png',group,PANELS,all_branches=True)
            if any(any(k.startswith('competition_') for k in r) for r in group):
                plot(out/'dimensionless_competition_vs_V.png',selected,COMPETITION)
            (out/'scan_model.json').write_text(json.dumps(dict(zip(MODEL_KEYS,m)),indent=2))
        (dest/'scan_warnings.txt').write_text('\n'.join(warnings)+'\n' if warnings else 'No missing parent/measurement detected.\n')
        print(f'Collected {len(rows)} measured states in {len(groups)} model group(s): {dest}')
        if warnings:
            print(f'{len(warnings)} incomplete or unmatched measurements; see scan_warnings.txt')
    return rows


if __name__=='__main__':
    main()
