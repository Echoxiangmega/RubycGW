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



def scan(t,theta,v,sector,chains,samples,burn,thin,micro,seed,global_probability,
         spans,budgets,balanced_probability=0.,repeats=1,batch=16,theta_sha256=None):
    """Benchmark each correction interval and reuse its chain for all energies.

    Repeat identical numbers of raw proposal attempts. Only methods sharing
    the exact same sampled configurations admit a paired energy comparison.
    """
    from run_fullpf_vap import validation_values
    from time import process_time
    if (not spans or min(spans)<1 or repeats<1 or not budgets or budgets[0]!=0
            or min(budgets)<0 or 1 in budgets or batch<1 or len(set(spans))!=len(spans)
            or len(set(budgets))!=len(budgets) or chains<2 or samples<4*chains or samples%chains):
        raise ValueError('Use distinct positive spans, budgets starting at 0 without 1 and >=4 frames')
    def sampler(rng,span):
        return ProjectedSampler(t,sector,rng,chains,micro,False,global_probability,
                                balanced_probability,correction_span=span)
    # Exclude initialization of compiled kernels. No warm-up samples are reused.
    x,logs,_ = sampler(243,spans[0]).draw(theta,chains,1,1)
    for budget in budgets:
        validation_values(t,theta,sector,v,x,logs,batch,budget,341)
    for repeat in range(repeats):
        rng = seed+repeat
        # Rotate the order to reduce systematic drift in machine load.
        order = spans[repeat%len(spans):]+spans[:repeat%len(spans)]
        for span in order:
            engine = sampler(rng,span)
            start,cpu = perf_counter(),process_time()
            x,logs,stats = engine.draw(theta,samples,burn,thin)
            sampling,sampling_cpu = perf_counter()-start,process_time()-cpu
            target = None
            for budget in budgets:
                start,cpu = perf_counter(),process_time()
                values,method = validation_values(t,theta,sector,v,x,logs,batch,budget,
                                                  np.random.SeedSequence([rng,span,budget,1]))
                evaluation,energy_cpu = perf_counter()-start,process_time()-cpu
                local = values/t.g.Ns
                d = energy_diagnostics(local,chains)
                mean = local.mean().real
                if target is None:
                    target = mean
                row = dict(Ns=t.g.Ns,Nf=t.nf,V=v,images=len(sector.coeff),
                           theta_sha256=theta_sha256,threads=t.pf_threads,seed=rng,
                           burn=burn,thin=thin,micro=micro,chains=chains,samples=samples,
                           global_filter=getattr(t,'global_filter',False),
                           local_filter=getattr(t,'local_filter',False),
                           global_probability=global_probability,balanced_probability=balanced_probability,
                           sampling_s=sampling,energy_s=evaluation,total_s=sampling+evaluation,
                           sampling_cpu_s=sampling_cpu,energy_cpu_s=energy_cpu,
                           cpu_s=sampling_cpu+energy_cpu,E_per_site=mean,
                           difference_from_full=mean-target,**stats,**method)
                if method['energy_method']=='complete':
                    ess = d['energy_ess_estimate']
                    if ess:
                        row.update(ess_per_cpu_s=ess/row['cpu_s'],ess_per_total_s=ess/row['total_s'])
                else:
                    for name in ('energy_ess_estimate','energy_split_rhat'):
                        d['noisy_'+name] = d.pop(name)
                row.update(d)
                if d['energy_chain_error']>0:
                    row['precision_per_cpu_s'] = 1./(d['energy_chain_error']**2*row['cpu_s'])
                print(f"seed={rng} span={span} budget={budget} E/N={mean:.9f} "
                      f"error={d['energy_chain_error']:.3g} cpu_s={row['cpu_s']:.2f}",flush=True)
                yield row


if __name__ == '__main__':
    from run_fullpf_vap import read_start
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--momentum',default='gamma')
    parser.add_argument('--point',choices=POINTS,default='none')
    parser.add_argument('--spans',type=int,nargs='+',
                        help='Compare correction spans instead of benchmarking direct MH')
    parser.add_argument('--budgets',type=int,nargs='+',default=[0],
                        help='With --spans, start at 0 and optionally compare paired screening estimates')
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--balanced-probability',type=float,default=0.)
    parser.add_argument('--local-filter',action='store_true')
    parser.add_argument('--global-filter',action='store_true')
    parser.add_argument('--global-probability',type=float,default=.01)
    for name,value in (('samples',512),('burn',32),('thin',1),('chains',16),
                       ('threads',1),('micro',None),('seed',70219)):
        parser.add_argument('--'+name,type=int,default=value)
    a = parser.parse_args()
    t,theta,cfg,digest = read_start(a.run,a.threads)
    sec = projectors(t.g,a.momentum,a.point)
    if a.spans:
        t.global_filter = a.global_filter
        t.local_filter = a.local_filter
        rows = []
        for row in scan(t,theta,cfg['V'],sec,a.chains,a.samples,a.burn,a.thin,
                        t.nf if a.micro is None else a.micro,a.seed,a.global_probability,
                        a.spans,a.budgets,a.balanced_probability,a.repeats,theta_sha256=digest):
            rows.append(row)
            runner.write_csv(a.output,rows)
    else:
        if a.budgets!=[0] or a.repeats!=1 or a.balanced_probability or a.global_filter or a.local_filter:
            parser.error('Specify --spans to use budgets, repeats, balanced moves or filters')
        rows = compare(t,theta,cfg['V'],sec,a.chains,a.samples,a.burn,a.thin,
                       a.micro or t.nf,a.seed,a.global_probability)
        runner.write_csv(a.output,rows)
