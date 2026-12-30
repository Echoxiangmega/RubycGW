#!/usr/bin/env python3
"""Test actual real-component VAP initialized by optimal 2x2 PAV phase."""
import argparse,json,time,csv
from pathlib import Path
import numpy as np
import run_slater_symmetry_vscan as d
import run_unrestricted_vmc as r
from remeasure_vmc_competitors import source,prepare,read
from continue_vmc_sector import model_cfg
from slater_periodic_chart import Chart
from fullpf_symmetry import projectors
from fullpf_sector_search import momentum_label

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',type=float)
    for k,v in dict(steps=8,samples=2048,eval_samples=4096,order_samples=1024,chains=32,threads=3,micro=124,burn=6,eval_burn=32,raw_burn=32,seed=2026).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
    rep=read(a.source/'summary.json');cfg0=read(a.source/'config.json')
    c=source(dict(run_dir=str(a.source),V=rep['V'],E_per_site=rep['E_per_site']))
    assert c['ansatz']=='slater' and not c['projection']['time_reversal']
    t,theta,s,phys=prepare(c,a.threads);V=c['model']['V']
    chart=Chart(t,cfg0['L1'],cfg0['L2'],cfg0['bloch_counts']) if c['restricted_chart'] else None
    u=theta if chart is None else chart.restrict(theta)
    o=d.parser().parse_args(['--output',str(a.output),'--competition-only','--samples',str(a.samples),
       '--eval-samples',str(a.eval_samples),'--order-samples',str(a.order_samples),'--intermediate-order-samples',str(a.order_samples),
       '--chains',str(a.chains),'--threads',str(a.threads),'--sr-blas-threads',str(a.threads),'--micro',str(a.micro),
       '--burn',str(a.burn),'--eval-burn',str(a.eval_burn),'--raw-burn',str(a.raw_burn),'--eval-thin','1',
       '--rng-seed',str(a.seed),'--optimal-tr-phase'])
    initfile=a.output/'phase_screen.json'
    if a.phase is None:
        if initfile.exists():phase=read(initfile)['phase']
        else:
            est=d.sampled_energy(t,theta,s,V,o,a.seed+112)
            phase=est['tr_phase_screen']['phase'];r.write_json(initfile,est['tr_phase_screen'])
    else:phase=a.phase
    physical=projectors(t.g,momentum_label(t.g,phys['q']),phys['point'],True,phase)
    cfg=model_cfg(c,cfg0,t,V);cfg.pop('cross_V_continuation',None);cfg.update(Ns=t.g.Ns,Nf=t.nf,nparam=t.nparam)
    if chart is not None:cfg.update(bloch_counts=chart.counts,bloch_supercell_q=chart.total_q.tolist())
    st=time.perf_counter()
    _,rep=d.stage(o,t,cfg,u,physical,a.output/'state',a.steps,'time_reversal',a.source,chart=chart)
    tr=sum(float(x['total_seconds']) for x in csv.DictReader(open(a.output/'state/trace.csv')))
    result=dict(phase=phase,source=str(a.source),seed=c['seed'],physical_projection=physical.description(),
       E_per_site=rep['E_per_site'],E_error=rep['chain_error_per_site'],
       LC=rep.get('competition_LC_opposite_intertriangle_qmax'),CO=rep.get('competition_CO_full_intertriangle_qmax'),
       samples=a.samples,eval_samples=a.eval_samples,threads=a.threads,steps=a.steps,train_seconds=tr,wall_seconds=time.perf_counter()-st)
    r.write_json(a.output/'result.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
