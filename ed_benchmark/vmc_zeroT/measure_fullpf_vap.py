"""Independent n(k) and pair measurements from a saved VAP or PAV state."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from fullpf_order import measure
from run_fullpf_vap import read_start
from run_unrestricted_vmc import write_json
from fullpf_projected_order import ProjectedObservables
from fullpf_projected_sampler import ProjectedSampler
from fullpf_symmetry import projectors


def measured_sector(g,cfg):
    if cfg.get('trial_kind')!='fullpf_vap':
        raise ValueError('Use a projected VAP or PAV output directory')
    a = cfg['vap']
    sec = projectors(g,a['momentum'],a['point'],a['tr'],a['phase'])
    if sec.description()!=cfg.get('projection'):
        raise ValueError('Projected-state metadata do not match model and sector')
    return sec


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--basis',choices=['ab','extended'],default='ab')
    for name,value in (('threads',1),('chains',16),('samples',1024),('origins',1),
                       ('eval-burn',128),('thin',4),('seed',848915),('probes',0)):
        parser.add_argument('--'+name,type=int,default=value)
    a = parser.parse_args(argv)
    if (a.chains<4 or a.samples<a.chains or a.samples%a.chains or a.probes<0
            or a.probes==1 or min(a.origins,a.threads,a.thin)<1 or a.eval_burn<0):
        parser.error('Use whole frames, >=4 chains, positive threads, stride, origins and 0 or >=2 probes')
    t,theta,_,digest = read_start(a.run,a.threads)
    cfg = json.loads((a.run/'config.json').read_text())
    sec = measured_sector(t.g,cfg)
    v = cfg['vap']
    chain = ProjectedSampler(t,sec,a.seed,a.chains,v['micro'],False,
                             v['global_probability'],v['balanced_probability'],v.get('raw_burn',0))
    a.output.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    x,logs,stats = chain.draw(theta,a.samples,a.eval_burn,a.thin)
    dt = perf_counter()-start
    proj = ProjectedObservables(sec,logs,a.chains,a.seed+2,a.probes)
    summary = measure(t,theta,x,a.output,a.chains,a.origins,a.seed+1,a.basis,projection=proj)
    summary.update(source_theta_sha256=digest,sampling_seconds=dt,sampler=stats,
                   Ns=t.g.Ns,Nf=t.nf,V=cfg['V'],t=cfg['t'],t1=cfg['t1'],t2=cfg['t2'],
                   measurement={k:str(x) if isinstance(x,Path) else x for k,x in vars(a).items()})
    write_json(a.output/'summary.json',summary)
    print(sec.description(),'sum n(k)',summary['nk_sum'],'samples',len(x))
    return summary


if __name__ == '__main__':
    main()
