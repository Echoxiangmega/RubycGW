#!/usr/bin/env python3
"""Optional exact Slater -> unrestricted Pfaffian warm start.

The source is a completed new Slater checkpoint. Export the same intrinsic
wavefunction, including its global phase and correlators. Preserve its
actual total momentum, little-group irrep and real-TR component. No SC
source or random pairing perturbation at transfer; subsequent PF VAP may
explore its larger variational space. No restrictions on other competitors.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from fullpf_sector_search import momentum_label
from fullpf_symmetry import projectors
from fullpf_projected_sampler import coherent_logs,image_logs as pf_logs
from fullpf_projected import evaluate as pf_eval,ProjectedPool
from slater_projected import SlaterSampler,image_logs as sl_logs,evaluate as sl_eval
from slater_correlations import embedded
from remeasure_vmc_competitors import source,prepare
import run_fullpf_vap as vap
import run_unrestricted_vmc as runner

def read(p):return json.loads(Path(p).read_text())
def digest(u):return hashlib.sha256(u.tobytes()).hexdigest()

def rotated_embedding(t,theta,seed=None):
    """Same intrinsic determinant, alternative antisymmetric occupied block.

    A real SO(Nf) rotation has determinant +1, hence preserves the entire
    complex Slater wavefunction, including the phase before TR projection.
    Distinct J may have distinct virtual-virtual PF tangent directions.
    """
    pf,phi=embedded(t,theta)
    if seed is None:return pf,phi,None
    if seed<0:raise ValueError('Occupied rotation seed must be nonnegative')
    rng=np.random.default_rng(seed)
    R,_=np.linalg.qr(rng.normal(size=(t.nf,t.nf)))
    if np.linalg.det(R)<0:R[:,-1]*=-1
    np.testing.assert_allclose(R.T@R,np.eye(t.nf),atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(R),1.,atol=1e-12)
    Q,j,eta=t.unpack(theta);Q=Q@R
    f=Q[:,::2]@Q[:,1::2].T-Q[:,1::2]@Q[:,::2].T
    return pf,pf.pack(f,j,eta),dict(seed=seed,determinant=float(np.linalg.det(R)),
         orthogonality_error=float(np.max(abs(R.T@R-np.eye(t.nf)))),
         rotation_sha256=digest(R))

def promote(src,dest,threads=3,checks=64,check_seed=2026,occupied_rotation_seed=None):
    src=Path(src).resolve();dest=Path(dest).resolve()
    if src==dest or src in dest.parents:raise ValueError('Choose an independent output, not within the source')
    old=read(src/'summary.json')
    cand=source(dict(run_dir=str(src),V=old['V'],E_per_site=old['E_per_site']))
    if cand['ansatz']!='slater':raise ValueError('Source must be a completed Slater run')
    if checks<8 or checks%4:raise ValueError('Verify complete 4-chain frames with >=8 samples')
    t,theta,quotient_sec,physical=prepare(cand,threads)
    if t.nf%2:raise ValueError('Even Nf required by the spinless Pfaffian chart')
    cfg=read(src/'config.json')
    pf,phi,rotation=rotated_embedding(t,theta,occupied_rotation_seed)
    p=cand['projection'];q='off' if not p or p['q'] is None else momentum_label(t.g,p['q'])
    sec=projectors(t.g,q,'none' if not p else p['point'],False if not p else p['time_reversal'],0. if not p else p['phase'])
    # Reuse original physical determinant exactly; do not perform an
    # arbitrary complex QR, whose phase would change a real-TR projection.
    key=dict(source_parameter_sha256=cand['parameter_sha256'],source_projection=p,source_model=cand['model'],
             target_parameter_sha256=digest(phi),check_samples=checks,check_seed=check_seed)
    if rotation is not None:key['occupied_rotation']=rotation
    ident=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()
    if (dest/'transfer.json').is_file():
        audit=read(dest/'transfer.json')
        if audit.get('identity')!=ident or digest(np.load(dest/'final_params.npz',allow_pickle=False)['theta'])!=digest(phi):
            raise ValueError('Warm-start export has different source identity or parameters')
        return dest,audit
    if dest.exists() and any(dest.iterdir()):
        raise ValueError('Incomplete or unrelated export exists; use a fresh output')
    # Draw from the source, then verify *full* physical group projection
    # independently in both charts, not a guessed invariant PF subgroup.
    c=SlaterSampler(t,quotient_sec,check_seed,4,55,raw_burn=4)
    x,_,_=c.draw(theta,checks,4,1)
    la=sl_logs(t.prepare(theta),sec,x);lb=pf_logs(pf.prepare(phi),sec,x)
    a=coherent_logs(la,sec);b=coherent_logs(lb,sec)
    if not np.isfinite(a.real).all() or not np.isfinite(b.real).all():
        raise FloatingPointError('Transfer check encountered a projected node')
    ratio=np.exp(b-a)
    np.testing.assert_allclose(ratio,1.,atol=2e-8,rtol=2e-8)
    ea=sl_eval(t,theta,sec,x,la,cand['model']['V'])[0]
    eb=pf_eval(pf,phi,sec,x,lb,cand['model']['V'])[0]
    np.testing.assert_allclose(eb,ea,atol=2e-7,rtol=2e-8)
    audit=dict(identity=ident,**key,source_run=str(src),geometry=cfg['geometry'],ansatz='pfaffian',
        target_full_nparam=pf.nparam,source_full_nparam=t.nparam,physical_projection=physical,
        source_restricted_chart=cand['restricted_chart'],target_restricted_periodic72=False,
        maximum_amplitude_ratio_error=float(np.max(abs(ratio-1))),
        maximum_local_energy_error=float(np.max(abs(eb-ea))),
        source_E_per_site=old['E_per_site'],source_E_per_site_error=old.get('chain_error_per_site'),
        validation_E_per_site=float(eb.mean().real/t.g.Ns),
        energy_note='source energy inherited at exactly identical wavefunction; validation pool is only an identity check')
    dest.mkdir(parents=True,exist_ok=True)
    # Do not copy Slater-specific run identity, reduced layout or checkpoint.
    keep=('geometry','L1','L2','t','t1','t2','V','filling','nf','Ns','Nf','seed','backflow','jastrow_shells','rng_seed','momentum_seed')
    model={k:cfg[k] for k in keep if k in cfg}
    model.update(ansatz='pfaffian',trial_kind='fullpf_only',kernel_backend='numba',pf_engine='fused',
        nparam=pf.nparam,pf_threads=threads,projection=p,restricted_periodic72=False,steps=0,
        source_slater_hash=cand['parameter_sha256'],source_slater_projection=p,exact_slater_promotion=True)
    if rotation is not None:model['occupied_rotation']=rotation
    # LC/CO/CDW measurements are legitimate inherited values of the
    # exactly equal physical state. Never invent or inherit a pairing order.
    orders={k:v for k,v in old.items() if k.startswith(('competition_','S_LC_','CO_','CDW_'))
            or k in ('observable_samples','order_stage_samples')}
    orders['order_measurement']='inherited_exact_slater'
    report=dict(model,E_per_site=old['E_per_site'],chain_error_per_site=old.get('chain_error_per_site'),
        steps_completed=0,final_parameter_sha256=digest(phi),initial_parameter_sha256=digest(phi),
        energy_measurement='inherited_exact_slater',source_slater_run=str(src),**orders)
    vap.save_npz(dest/'initial_params.npz',theta=phi);vap.save_npz(dest/'final_params.npz',theta=phi)
    runner.write_json(dest/'config.json',model);runner.write_json(dest/'summary.json',report)
    runner.write_json(dest/'observables.json',orders)
    runner.write_json(dest/'transfer.json',audit)
    return dest,audit

def compare_promotion(src,root):
    """Retain exact determinant and finite-step optimized PF as candidates.
    Variational inclusion proves an upper bound for the PF minimum, not
    that a noisy finite run must improve the determinant.
    """
    start=root/'exact_pf_start';final=root/'pf_vap'
    audit=read(start/'transfer.json')
    if Path(audit['source_run']).resolve()!=Path(src).resolve():raise ValueError('Promotion source mismatch')
    old_sl=read(Path(src)/'summary.json')
    sl=source(dict(run_dir=str(src),V=old_sl['V'],E_per_site=old_sl['E_per_site']))
    if sl['parameter_sha256']!=audit['source_parameter_sha256']:raise ValueError('Slater source changed')
    candidates=[]
    for i,(path,reason) in enumerate(((start,'exact_slater_embedding'),(final,'optimized_pf'))):
        d=read(path/'summary.json')
        c=source(dict(run_dir=str(path),V=d['V'],E_per_site=d['E_per_site']))
        candidates.append(dict(c,index=i,reason=[reason]))
    first,last=candidates
    if first['parameter_sha256']!=audit['target_parameter_sha256'] or first['projection']!=last['projection'] or first['model']!=last['model']:
        raise ValueError('Promotion comparator does not share the same physical model and projector')
    if read(final/'config.json').get('source_theta_sha256')!=first['parameter_sha256']:
        raise ValueError('Optimized PF does not descend from exact Slater embedding')
    report=read(final/'summary.json');before=report.get('before')
    comparison=dict(source_slater=str(Path(src).resolve()),physical_projection=first['projection'],
        model=first['model'],exact_embedding=dict(E_per_site=first['prior_E_per_site'],
          E_per_site_error=first['prior_error_per_site'],source=str(start),parameter_sha256=first['parameter_sha256']),
        optimized_pf=dict(E_per_site=last['prior_E_per_site'],E_per_site_error=last['prior_error_per_site'],
          source=str(final),parameter_sha256=last['parameter_sha256']),
        independent_before=before,variational_note='Exact embedding is retained; finite-step PF energy need not be lower.')
    if before is not None:
        eb=before['E_per_site'];ea=last['prior_E_per_site']
        sb=before.get('chain_error_per_site');sa=last['prior_error_per_site']
        err=float(np.hypot(sb,sa)) if sb is not None and sa is not None else None
        gap=ea-eb
        comparison.update(delta_optimized_minus_before=gap,combined_standard_error=err,
             gap_in_combined_SE=gap/err if err else None,
             observed_change=('lower_beyond_2SE' if err is not None and gap< -2*err else
                              'higher_beyond_2SE' if err is not None and gap>2*err else 'not_resolved'))
    # The baseline is not silently discarded. Both immutable hashes enter
    # the ordinary high-precision measurement/LC-CO pipeline.
    identical=first['parameter_sha256']==last['parameter_sha256']
    if identical:
        first['reason'].append('optimized_pf_same_parameters')
        candidates=[first]
    comparison['identical_parameters']=identical
    plan=dict(format='frozen_vmc_remeasurement_v1',candidates=candidates)
    name='promotion_compare_plan_'+hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:12]+'.json'
    dest=root/name
    if dest.exists() and read(dest)!=plan:raise ValueError('Existing promotion plan has different identity')
    runner.write_json(dest,plan);comparison['remeasurement_plan']=str(dest)
    runner.write_json(root/'promotion_comparison.json',comparison)
    print(json.dumps({'plan':str(dest),'delta_optimized_minus_before':comparison.get('delta_optimized_minus_before'),
                      'combined_standard_error':comparison.get('combined_standard_error'),
                      'observed_change':comparison.get('observed_change')},indent=2),flush=True)
    return comparison

def from_plan(plan,index):
    """Use immutable high-precision candidate selection, never rerank on array nodes."""
    doc=read(plan)
    if doc.get('format')!='frozen_vmc_remeasurement_v1':raise ValueError('Expected frozen remeasurement plan')
    rows=doc['candidates']
    if not 0<=index<len(rows):raise ValueError('Promotion plan index out of range')
    row=rows[index]
    if row.get('ansatz')!='slater':raise ValueError('Promotion plan candidate must be Slater')
    src=Path(row['run_dir']).resolve();summary=read(src/'summary.json')
    now=source(dict(run_dir=str(src),V=summary['V'],E_per_site=summary['E_per_site'],
                    parameter_sha256=row['parameter_sha256']))
    for k in ('ansatz','seed','model','projection','parameter_sha256','restricted_chart','restricted_periodic72'):
        if now[k]!=row[k]:raise ValueError('Frozen promotion source changed: '+k)
    return src

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,nargs='?');parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plan',type=Path,help='Immutable candidate plan created by remeasure_vmc_competitors.py plan')
    parser.add_argument('--index',type=int,default=0,help='Candidate index; output becomes candidate_NNNN under root')
    parser.add_argument('--threads',type=int,default=3);parser.add_argument('--checks',type=int,default=64)
    parser.add_argument('--check-seed',type=int,default=2026)
    parser.add_argument('--occupied-rotation-seed',type=int,help='Exact SO(Nf) rotation of occupied block, same determinant with alternate PF tangent; use new output')
    parser.add_argument('--export-only',action='store_true')
    parser.add_argument('--audit-only',action='store_true',help='Write comparison and frozen remeasurement plan for an already completed fixed-sector promotion; no sampling')
    parser.add_argument('--all-sectors',action='store_true',help='From a raw Slater source, use complete PF sector screen and shortlist')
    parser.add_argument('--sector-budget',type=int,default=2);parser.add_argument('--screen-samples',type=int,default=4096)
    parser.add_argument('--order-samples',type=int,default=16384);parser.add_argument('--intermediate-order-samples',type=int,default=2048)
    parser.add_argument('--steps',type=int,default=60);parser.add_argument('--samples',type=int,default=8192)
    parser.add_argument('--eval-samples',type=int,default=65536);parser.add_argument('--chains',type=int,default=32)
    parser.add_argument('--micro',type=int,default=124);parser.add_argument('--thin',type=int,default=1)
    parser.add_argument('--eval-thin',type=int,default=2);parser.add_argument('--burn',type=int,default=6)
    parser.add_argument('--eval-burn',type=int,default=96);parser.add_argument('--raw-burn',type=int,default=64)
    parser.add_argument('--lr',type=float,default=.01);parser.add_argument('--shift',type=float,default=.05)
    parser.add_argument('--projected-overlap-fraction',type=float,default=0.)
    parser.add_argument('--sr-mixed-iterations',type=int,default=0);parser.add_argument('--sr-precondition-rank',type=int,default=64);parser.add_argument('--sr-parameter-row-rank',type=int,default=0);parser.add_argument('--max-mib',type=int,default=8192)
    parser.add_argument('--seed',type=int,default=929011);parser.add_argument('--resume',action='store_true')
    a=parser.parse_args(argv)
    if not 0<=a.sr_parameter_row_rank<=512:parser.error('Parameter row rank must be in 0..512')
    if not 0<=a.projected_overlap_fraction<1:parser.error('Projected overlap fraction must be in [0,1)')
    if (a.source is None)==(a.plan is None):parser.error('Supply exactly one source or --plan')
    root=a.output.resolve()
    if a.plan is not None:
        a.source=from_plan(a.plan,a.index);root=root/f'candidate_{a.index:04d}'
    if root==a.source.resolve() or a.source.resolve() in root.parents:
        parser.error('Choose a new output outside the immutable Slater source')
    from vmc_run_lock import writer_lock
    with writer_lock(root,'slater_to_pf'):
        return run_locked(a,root)

def run_locked(a,root):
    if getattr(a,'audit_only',False):
        if a.all_sectors or a.export_only:raise ValueError('Audit-only is for a completed fixed-sector promotion')
        return compare_promotion(a.source,root)
    if a.all_sectors and read(a.source/'config.json').get('projection') is not None:
        raise ValueError('All-sector PF screening requires an unprojected Slater raw source')
    start,audit=promote(a.source,root/('raw' if a.all_sectors else 'exact_pf_start'),a.threads,a.checks,a.check_seed,getattr(a,'occupied_rotation_seed',None))
    print(json.dumps(audit,indent=2),flush=True)
    if a.export_only:return
    if a.all_sectors:
        from run_fullpf_sector_search import main as sector_main
        args=['--raw',str(start),'--output',str(root/'sector_search'),'--sector-steps',str(a.steps),
              '--sector-budget',str(a.sector_budget),'--screen-samples',str(a.screen_samples),
              '--order-samples',str(a.order_samples),'--intermediate-order-samples',str(a.intermediate_order_samples),
              '--sr-blas-threads',str(a.threads),'--no-auto-scan']
        for k in ('threads','samples','eval_samples','chains','micro','thin','eval_thin','burn','eval_burn','raw_burn','lr','shift','sr_precondition_rank','sr_mixed_iterations','max_mib','seed'):
            args+=['--'+k.replace('_','-'),str(getattr(a,k))]
        if getattr(a,'sr_parameter_row_rank',0):args+=['--sr-parameter-row-rank',str(a.sr_parameter_row_rank)]
        if a.projected_overlap_fraction:args+=['--projected-overlap-fraction',str(a.projected_overlap_fraction)]
        return sector_main(args)
    p=audit['source_projection'];q='off' if not p or p['q'] is None else ','.join(str(v) for v in p['q'])
    args=[str(start),'--output',str(root/'pf_vap'),'--momentum',q,
          '--point','none' if not p else p['point'],'--phase',str(0. if not p else p['phase']),
          '--control','energy','--sr-blas-threads',str(a.threads)]
    if p and p['time_reversal']:args+=['--tr']
    for k in ('threads','steps','samples','eval_samples','chains','micro','thin','eval_thin','burn','eval_burn','raw_burn','lr','shift','sr_precondition_rank','sr_mixed_iterations','max_mib','seed'):
        args+=['--'+k.replace('_','-'),str(getattr(a,k))]
    if getattr(a,'sr_parameter_row_rank',0):args+=['--sr-parameter-row-rank',str(a.sr_parameter_row_rank)]
    if a.projected_overlap_fraction:args+=['--overlap-fraction',str(a.projected_overlap_fraction)]
    if a.resume:args+=['--resume','--reuse-complete']
    result=vap.main(args)
    compare_promotion(a.source,root)
    return result
if __name__=='__main__':main()
