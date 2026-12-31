#!/usr/bin/env python3
"""Screen *frozen* independent energy checkpoints and print a Slurm resume array.

This is a conservative scheduling heuristic, not a sequential confidence
certificate or proof of the ground state. Never delete or edit checkpoints.
An unmeasured, undersampled, poorly mixed or invalid competitor blocks
energy-based pruning of its whole physical Hamiltonian group.
"""
import argparse,csv,hashlib,json
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
import numpy as np
from fullpf_stats import energy_diagnostics

HAMILTONIAN=('Ns','Nf','t','t1','t2','V')
def load(p):return json.loads(Path(p).read_text())

def interval_rows(plan,root,a):
    rows=[]
    for i,c in enumerate(plan['candidates']):
        ns=c['model']['Ns'];d=root/f'candidate_{i:04d}'
        row=dict(index=i,ansatz=c['ansatz'],seed=c['seed'],**c['model'],projection=json.dumps(c['projection'],sort_keys=True),
                 samples=0,requested=None,energy=None,se=None,ess=None,rhat=None,ready=False,complete=False,
                 reliable=False,repair_required=False,reason='not_started',source=c['run_dir'])
        try:
            if (d/'config.json').exists() and (d/'checkpoint.npz').exists():
                cfg=load(d/'config.json');identity=cfg.pop('identity')
                if hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()!=identity:
                    raise ValueError('configuration identity mismatch')
                if cfg['candidate']!=c or cfg.get('method')!='independent_exact_energy':
                    raise ValueError('not the same frozen exact candidate')
                with np.load(d/'checkpoint.npz',allow_pickle=False) as z:
                    if z['identity'].item()!=identity:raise ValueError('checkpoint identity mismatch')
                    v=z['values']
                m=int(cfg['chains']);target=int(cfg['samples'])
                if v.ndim!=1 or len(v)>target or len(v)%m or not np.isfinite(v).all():raise ValueError('invalid saved pool')
                row.update(samples=len(v),requested=target,complete=len(v)==target)
                if len(v)>=4*m:
                    stat=energy_diagnostics(v,m)
                    se=stat['energy_chain_error']/ns;ess=stat['energy_ess_estimate'];rh=stat['energy_split_rhat']
                    # A constant sample pool may indicate a stuck chain; do
                    # not use an undefined ESS or zero-width interval.
                    ready=len(v)>=min(a.min_samples,target)
                    reliable=(ready and se>0 and np.isfinite(se) and ess is not None and np.isfinite(ess)
                              and ess>=a.min_ess and rh is not None and np.isfinite(rh) and rh<=a.max_rhat)
                    row.update(energy=float(v.real.mean()/ns),se=float(se),ess=ess,rhat=rh,ready=ready,
                        reliable=reliable,reason='eligible' if reliable else ('below_min_samples' if not ready else 'check_mixing'))
                else:row['reason']='too_few_chain_frames'
        except (ValueError,KeyError,TypeError,OSError) as ex:
            # Keep this entry visible and never silently discard it.
            row.update(reason=f'invalid_checkpoint: {ex}',reliable=False,ready=False,repair_required=True)
        rows.append(row)
    return rows

def select(rows,a):
    groups=defaultdict(list)
    for r in rows:
        key=tuple(r[k] for k in HAMILTONIAN)
        if a.separate_ansatz:key+=r['ansatz'],
        groups[key].append(r)
    for rr in groups.values():
        # Approximate Bonferroni marginal bands, with an optional extra
        # multiplier, used only for candidate scheduling; repeated looks,
        # non-Gaussian autocorrelations and finite chain count are not covered.
        zz=max(a.z,NormalDist().inv_cdf(1-a.alpha/(2*len(rr))))
        all_reliable=all(r['reliable'] for r in rr)
        for r in rr:
            r['z']=zz;r['group_all_reliable']=all_reliable
            r['lower']=r['energy']-zz*r['se'] if r['reliable'] else None
            r['upper']=r['energy']+zz*r['se'] if r['reliable'] else None
        good=sorted([r for r in rr if r['reliable']],key=lambda r:r['energy'])
        best_upper=min((r['upper'] for r in good),default=None)
        keep={r['index'] for r in good[:a.keep_per_group]}
        if a.sector_winners:
            sectors=set()
            for r in good:
                p=json.loads(r['projection'])
                q=None if not p or p.get('q') is None else tuple(round(x%1,10)%1 for x in p['q'])
                key=(r['ansatz'],q,p['point'] if p else None)
                if key not in sectors:
                    keep.add(r['index']);sectors.add(key)
        for r in rr:
            r['best_upper']=best_upper
            if not all_reliable:
                retained=True;why='group_incomplete_or_unreliable'
            elif r['seed'] in a.protect_seed:
                retained=True;why='protected_seed'
            elif r['index'] in keep:
                retained=True;why='retained_rank_or_sector'
            elif r['lower']<=best_upper+a.margin:
                retained=True;why='overlapping_energy_bands'
            else:retained=False;why='outside_energy_band_screen'
            r.update(retain=retained,decision=why,resume=retained and not r['complete'] and not r.get('repair_required',False))
    return rows

def compact(indices):
    if not indices:return ''
    spans=[];lo=hi=indices[0]
    for i in indices[1:]:
        if i==hi+1:hi=i
        else:
            spans.append(str(lo) if lo==hi else f'{lo}-{hi}');lo=hi=i
    spans.append(str(lo) if lo==hi else f'{lo}-{hi}')
    return ','.join(spans)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--min-samples',type=int,default=16384);p.add_argument('--min-ess',type=float,default=512)
    p.add_argument('--max-rhat',type=float,default=1.05);p.add_argument('--z',type=float,default=4.)
    p.add_argument('--alpha',type=float,default=.01);p.add_argument('--margin',type=float,default=0.)
    p.add_argument('--keep-per-group',type=int,default=3)
    p.add_argument('--protect-seed',nargs='*',default=['lc_opposite','ps_co_even'])
    p.add_argument('--sector-winners',action='store_true');p.add_argument('--separate-ansatz',action='store_true')
    a=p.parse_args()
    if a.min_samples<1 or a.min_ess<=0 or a.max_rhat<1 or a.z<=0 or not 0<a.alpha<1 or a.margin<0 or a.keep_per_group<1 or not np.isfinite([a.min_ess,a.max_rhat,a.z,a.alpha,a.margin]).all():p.error('Invalid screening controls')
    a.output.mkdir(parents=True,exist_ok=True)
    plan=load(a.plan);rows=select(interval_rows(plan,a.output,a),a)
    if rows:
        with (a.output/'remeasurement_screen.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    resume=sorted(r['index'] for r in rows if r['resume'])
    retain=sorted(r['index'] for r in rows if r['retain'])
    out=dict(method='conservative_scheduling_heuristic_not_sequential_CI',resume_indices=resume,resume_array=compact(resume),
             retained_indices=retain,independent_confirmation_array=compact(retain),
             screened_out_indices=sorted(r['index'] for r in rows if not r['retain']),
             repair_required_indices=sorted(r['index'] for r in rows if r.get('repair_required',False)),
             status='resume_exact_same_settings' if resume else 'no_retained_incomplete_candidates')
    (a.output/'remeasurement_resume.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
    print('Screening only. Reuse identical original flags for resume; for independent confirmation choose a new output and RNG seed.')
if __name__=='__main__':main()
