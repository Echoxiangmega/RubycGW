#!/usr/bin/env python3
"""Matched exact projected sample pool: full-H versus CV correction work.

For an explicit PAV benchmark one may give a raw source with --momentum and
--point; this is a fixed projected state, not an optimized VAP energy.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,read,prepare
from remeasure_vmc_commuted_cv import pilot,sampler,full_local,choose_frames,corrected_frames
from vmc_commuted_energy import subgroup_projectors,commuted_energy
from fullpf_projected import ProjectedPool
from fullpf_symmetry import projectors
from fullpf_stats import energy_diagnostics

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--research-q-images',type=int,help='Research-only force a supported Q size even if efficiency pilot rejects it');p.add_argument('--save-pool',type=Path,help='Optional local experimental exact/cheap values, not production checkpoint');p.add_argument('--momentum');p.add_argument('--point');p.add_argument('--embed-pf',action='store_true',help='Benchmark exact determinant embedding only; no trained PF claim');p.add_argument('--samples',type=int,default=2048);p.add_argument('--pilot-samples',type=int,default=512)
 p.add_argument('--chains',type=int,default=32);p.add_argument('--micro',type=int,default=124);p.add_argument('--threads',type=int,default=2)
 p.add_argument('--burn',type=int,default=96);p.add_argument('--raw-burn',type=int,default=64);p.add_argument('--thin',type=int,default=2)
 p.add_argument('--global-probability',type=float,default=.01);p.add_argument('--correction-span',type=int,default=1);p.add_argument('--batch',type=int,default=64)
 p.add_argument('--auto-correction-fraction',action='store_true');p.add_argument('--correction-fraction',type=float,default=.25);p.add_argument('--max-leakage',type=float,default=.05);p.add_argument('--min-predicted-gain',type=float,default=1.1)
 a=p.parse_args();rep=read(a.source/'summary.json');cfg=read(a.source/'config.json');c=source(dict(run_dir=str(a.source),V=rep['V'],E_per_site=rep['E_per_site']))
 t,theta,sec,physical=prepare(c,a.threads);Ns=t.g.Ns;V=c['model']['V']
 if a.embed_pf:
    if t.ansatz!='slater' or not a.momentum:raise ValueError('PF determinant embedding benchmark requires Slater and an explicit projector')
    from slater_correlations import embedded
    t,theta=embedded(t,theta);t.pf_threads=a.threads
 balance=.4 if t.ansatz=='pfaffian' else 0.
 chart=None
 if a.embed_pf and c['restricted_chart']:
    from fullpf_periodic_projection import periodic_trial,restrict
    chart=periodic_trial(t,dict(cfg,ansatz='pfaffian',trial_kind='fullpf_only'));restrict(t,chart,theta)
 elif c['restricted_chart']:
    from slater_periodic_chart import Chart
    chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts'])
 elif c['restricted_periodic72']:
    from fullpf_periodic_projection import periodic_trial,restrict
    chart=periodic_trial(t,cfg);restrict(t,chart,theta)
 if a.momentum:
    P=projectors(t.g,a.momentum,a.point)
    sec=P
    if chart is not None:
        if t.ansatz=='slater':sec=chart.quotient(P)
        else:
            from fullpf_periodic_projection import quotient
            sec=quotient(chart,P)
 else:
    if not physical or physical.get('q') is None:raise ValueError('Supply an exact supported physical projection')
    from fullpf_sector_search import momentum_label
    P=projectors(t.g,momentum_label(t.g,physical['q']),physical['point'],physical['time_reversal'],physical['phase'])
 dec=pilot(t,theta,sec,P,chart,a,c,4991,balance)
 if a.research_q_images is not None:
    options=[r for r in dec['alternatives'] if r['images']==a.research_q_images]
    if not options:raise ValueError('Research Q not supported by pilot')
    dec['selected']=max(options,key=lambda r:r['predicted_efficiency_gain']);dec['forced_research']=True
 print(json.dumps(dec,indent=2),flush=True)
 if dec['selected'] is None:
    a.output.write_text(json.dumps(dict(Ns=Ns,Nf=t.nf,ansatz=t.ansatz,embedded_slater=a.embed_pf,physical=P.description(),computed_images=len(sec.coeff),pilot=dec),indent=2)+'\n');return
 q=next(r['projector'] for r in subgroup_projectors(t,P,chart) if r['translation_indices']==dec['selected']['translation_indices'])
 ch=sampler(t,sec,a,4992,balance);st=time.process_time();x,logs,_=ch.draw(theta,a.samples,a.burn,a.thin)
 sample_cpu=time.process_time()-st;pool=ProjectedPool(sec,x,logs)
 st=time.process_time();exact=full_local(t,theta,sec,pool.occ,pool.logs,V,a.batch);full_cpu=time.process_time()-st
 st=time.process_time();cheap=commuted_energy(t,theta,sec,pool.occ,pool.logs,V,dec['Eref'],q,a.batch);cheap_cpu=time.process_time()-st
 frac=dec['selected'].get('correction_fraction',a.correction_fraction);choose=choose_frames(a.samples//a.chains,a.chains,frac,np.random.default_rng(4993));ids=pool.index.reshape(-1,a.chains)[choose,np.arange(a.chains)[None,:]];uid=np.unique(ids)
 st=time.process_time();selected=full_local(t,theta,sec,pool.occ[uid],pool.logs[uid],V,a.batch);corr_cpu=time.process_time()-st
 np.testing.assert_allclose(selected,exact[uid],atol=1e-11,rtol=1e-9)
 ec=np.full(len(exact),np.nan+1j*np.nan);ec[uid]=selected;cv,_=corrected_frames(pool,cheap,ec,choose)
 data=dict(Ns=Ns,Nf=t.nf,ansatz=t.ansatz,embedded_slater=a.embed_pf,physical=P.description(),computed_images=len(sec.coeff),partial_images=len(q.coeff),
      pilot=dec,samples=a.samples,roots=len(exact),selected_correction_fraction=frac,correction_roots=len(uid),sample_cpu=sample_cpu,full_H_cpu=full_cpu,
      cheap_Q_cpu=cheap_cpu,exact_correction_cpu=corr_cpu,full_total_CPU=sample_cpu+full_cpu,CV_total_CPU=sample_cpu+cheap_cpu+corr_cpu,
      note='PAV fixed projected raw state if --momentum supplied; not optimized VAP energy or end-to-end job timing')
 for name,v in [('full',exact[pool.index]),('cv',cv),('cheap',cheap[pool.index]),('difference',cv-exact[pool.index])]:
    d=energy_diagnostics(v,a.chains);data[name]=dict(E_per_site=float(v.mean().real/Ns),SE=d['energy_chain_error']/Ns,ESS=d['energy_ess_estimate'],Rhat=d['energy_split_rhat'])
 data['cpu_speedup']=data['full_total_CPU']/data['CV_total_CPU'];data['cpu_efficiency_ratio']=data['cpu_speedup']*(data['full']['SE']/data['cv']['SE'])**2
 if a.save_pool:
    from remeasure_vmc_commuted_cv import keys
    from fullpf_projected_sampler import coherent_logs
    lookup={z:i for i,z in enumerate(keys(sec))};tags=keys(q)
    if all(z in lookup for z in tags):qlogs=pool.logs[:,[lookup[z] for z in tags]]
    else:
        if t.ansatz=='slater':from slater_projected import image_logs
        else:from fullpf_projected_sampler import image_logs
        qlogs=image_logs(t.prepare(theta),q,pool.occ)
    leak=np.abs(np.exp(coherent_logs(qlogs,q)-coherent_logs(pool.logs,sec))-1.)
    np.savez_compressed(a.save_pool,full=exact[pool.index],cheap=cheap[pool.index],leak=leak[pool.index],chains=a.chains)
 a.output.write_text(json.dumps(data,indent=2)+'\n');print(json.dumps(data,indent=2),flush=True)
if __name__=='__main__':main()
