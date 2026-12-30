#!/usr/bin/env python3
"""Read-only phase PAV audit of a self-conjugate ordinary/signed sector.

Apply the selected complex spatial projector directly to the saved
intrinsic wavefunction, then estimate the real-component phase
generalized Rayleigh quotient from a single exact coherent sample pool.
No variational update or assertion that one phase always optimizes better.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from remeasure_vmc_pair_bridge import state,draw,prepare_state,eval_prepared
from fullpf_symmetry import projectors
from fullpf_tr_phase import optimal_real_phase
from fullpf_periodic_projection import periodic_trial,restrict,quotient
from slater_periodic_chart import Chart
import run_unrestricted_vmc as r
from remeasure_vmc_competitors import read

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--momentum',required=True);p.add_argument('--point',required=True)
    for k,v in dict(samples=4096,chains=32,threads=3,micro=124,burn=64,raw_burn=32,
                    thin=2,correction_span=1,seed=2026).items():p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--global-probability',type=float,default=.01);p.add_argument('--pf-balanced-probability',type=float,default=.4)
    a=p.parse_args()
    if a.chains<4 or a.samples<4*a.chains or a.samples%a.chains:p.error('Complete independent chains required')
    c,t,u,old,oldproj=state(a.source,a.threads)
    physical=projectors(t.g,a.momentum,a.point,False,0.)
    if physical.q is None or np.max(abs(physical.coeff.imag))>1e-12:p.error('Real-pair audit needs a self-conjugate spatial projector')
    cfg=read(a.source/'config.json');sec=physical
    if c['restricted_chart']:
        chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']);chart.restrict(u);sec=chart.quotient(physical)
    if c['restricted_periodic72']:
        chart=periodic_trial(t,cfg);restrict(t,chart,u);sec=quotient(chart,physical)
    st=(c,t,u,sec,physical.description())
    start=time.perf_counter();x=draw(st,a,a.seed);prepared=prepare_state(st,x)
    el,di=eval_prepared(st,prepared);lp=prepared[3][prepared[1]]
    result=optimal_real_phase(lp,el,a.chains,t.g.Ns)
    result.update(source=c,projection=physical.description(),computed_images=len(sec.coeff),
                  samples=a.samples,complex_E_per_site=float(el.mean().real/t.g.Ns),seconds=time.perf_counter()-start)
    if a.output.exists():p.error('Choose a new output')
    a.output.parent.mkdir(parents=True,exist_ok=True);r.write_json(a.output,result)
    print(json.dumps({k:result[k] for k in ('projection','metric_eigenvalues','phase0','phase_pi2','selected','complex_E_per_site')},indent=2),flush=True)
if __name__=='__main__':main()
