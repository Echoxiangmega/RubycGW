"""Equal attempted hops benchmark: direct projected MH and image proposals."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import run_unrestricted_vmc as runner
from fullpf_projected_sampler import ProjectedSampler
from fullpf_symmetry import projectors, POINTS
from fullpf_projected import ProjectedPool, evaluate
from fullpf_stats import energy_diagnostics


def compare(t,theta,v,sector,chains,samples,burn,thin,micro,seed,global_probability):
    rows = []
    for direct in [False,True]:
        def sampler(rng):
            return ProjectedSampler(t,sector,rng,chains,micro,direct,global_probability)
        # Exclude JIT and library startup from the comparison.
        x,logs,_ = sampler(0).draw(theta,chains,1,1)
        evaluate(t,theta,sector,x,logs,v)
        k = micro if direct else 1
        engine = sampler(seed+int(direct))
        start = perf_counter()
        x,logs,stats = engine.draw(theta,samples,burn*k,thin*k)
        split = perf_counter()
        pool = ProjectedPool(sector,x,logs)
        el,_,_ = evaluate(t,theta,sector,pool.occ,pool.logs,v)
        local = el[pool.index]/t.g.Ns
        end = perf_counter()
        row = dict(Ns=t.g.Ns,Nf=t.nf,V=v,images=len(sector.coeff),
                   sampler='direct' if direct else 'auxiliary',seed=seed+int(direct),
                   attempts=(burn*chains+samples*thin)*micro,
                   samples=samples,unique=len(pool.occ),sampling_s=split-start,
                   energy_s=end-split,total_s=end-start,E_per_site=local.mean().real,
                   **stats,**energy_diagnostics(local,chains))
        ess = row.get('energy_ess_estimate')
        if ess:
            row.update(ess_per_sampling_s=ess/(split-start),ess_per_total_s=ess/(end-start))
        rows.append(row)
        print(row,flush=True)
    return rows


if __name__ == '__main__':
    from run_fullpf_vap import read_start
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--momentum',default='gamma')
    parser.add_argument('--point',choices=POINTS,default='none')
    parser.add_argument('--global-probability',type=float,default=.01)
    for name,value in (('samples',512),('burn',32),('thin',1),('chains',16),
                       ('threads',1),('micro',None),('seed',70219)):
        parser.add_argument('--'+name,type=int,default=value)
    a = parser.parse_args()
    t,theta,cfg,_ = read_start(a.run,a.threads)
    sec = projectors(t.g,a.momentum,a.point)
    rows = compare(t,theta,cfg['V'],sec,a.chains,a.samples,a.burn,a.thin,
                   a.micro or t.nf,a.seed,a.global_probability)
    runner.write_csv(a.output,rows)
