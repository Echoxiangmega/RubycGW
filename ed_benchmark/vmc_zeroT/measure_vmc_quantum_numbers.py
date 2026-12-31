#!/usr/bin/env python3
"""Independent quantum-number diagnostics, no retraining, no order/SC measurement.

Works on a completed native Slater or Pfaffian run_dir, or a frozen
remeasure_vmc_competitors.py candidate plan. Reuses the saved physical
projector and exact chart quotient, not a guessed Gamma projector.
"""
import argparse,json
from pathlib import Path
from remeasure_vmc_competitors import source,prepare,read
from run_unrestricted_vmc import write_json
from vmc_run_lock import writer_lock

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--source',type=Path);g.add_argument('--plan',type=Path)
    p.add_argument('--index',type=int,default=0);p.add_argument('--output',type=Path,required=True)
    for k,v in dict(samples=128,chains=32,threads=3,micro=124,thin=2,burn=64,raw_burn=32,
                    correction_span=1,seed=371942).items():p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--global-probability',type=float,default=.01)
    p.add_argument('--balanced-probability',type=float)
    a=p.parse_args(argv)
    if min(a.samples,a.chains,a.threads,a.micro,a.thin,a.correction_span)<1 or a.chains<4 or a.burn<0 or a.raw_burn<0:
        p.error('Invalid sampling settings')
    if not 0<=a.global_probability<1:p.error('Invalid global probability')
    if a.source:
        f=a.source.resolve();report=read(f/'summary.json')
        c=source(dict(run_dir=str(f),V=report['V'],E_per_site=report['E_per_site']))
    else:
        candidates=read(a.plan)['candidates']
        if not 0<=a.index<len(candidates):p.error('Invalid frozen candidate index')
        c=candidates[a.index]
    t,theta,sec,physical=prepare(c,a.threads)
    label='quantum_numbers'
    out=a.output.resolve()
    if out==Path(c['run_dir']).resolve() or Path(c['run_dir']).resolve() in out.parents:
        p.error('Use an independent output directory')
    out.mkdir(parents=True,exist_ok=True)
    balance=a.balanced_probability if a.balanced_probability is not None else (.4 if c['ansatz']=='pfaffian' else 0.)
    if not 0<=balance<1-a.global_probability:p.error('Invalid balanced probability')
    samples=max(4*a.chains,((a.samples+a.chains-1)//a.chains)*a.chains)
    ident=dict(candidate=c,physical_projection=physical,computed_images=len(sec.coeff),samples=samples,
               requested_samples=a.samples,chains=a.chains,micro=a.micro,thin=a.thin,burn=a.burn,
               raw_burn=a.raw_burn,correction_span=a.correction_span,seed=a.seed,
               global_probability=a.global_probability,balanced_probability=balance,threads=a.threads)
    with writer_lock(out,label):
        target=out/'quantum_numbers.json'
        if target.exists():
            if read(target).get('measurement_config')!=ident:p.error('Existing output has different settings; use a new output directory')
            print(json.dumps(read(target),indent=2));return
        if c['ansatz']=='slater':
            from slater_projected import SlaterSampler
            chain=SlaterSampler(t,sec,a.seed,a.chains,a.micro,a.global_probability,a.correction_span,a.raw_burn,balance)
        else:
            from fullpf_projected_sampler import ProjectedSampler
            t.global_probability=a.global_probability;t.balanced_probability=balance
            chain=ProjectedSampler(t,sec,a.seed,a.chains,a.micro,False,a.global_probability,balance,a.raw_burn,a.correction_span)
        x,logs,stats=chain.draw(theta,samples,a.burn,a.thin)
        from fullpf_quantum_numbers import diagnose
        result=diagnose(t,theta,sec,x,logs,a.chains)
        result.update(sector=physical,computed_images=len(sec.coeff),measurement_config=ident,sampler=stats,independent_mc=True)
        write_json(target,result);print(json.dumps(read(target),indent=2))
if __name__=='__main__':main()
