"""Independent LC/CO/CDW, quantum-number, n(k) and pair measurements from PAV/VAP."""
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


def measurement_config(cfg, digest, options):
    """Record the physical sector and the measurement RNG for cross-size analyses."""
    model = {k:cfg[k] for k in ('geometry','L1','L2','t','t1','t2','V','filling','ansatz',
                                'backflow','jastrow_shells','projection')}
    return dict(**model,trial_kind='fullpf_vap_measurement',seed=cfg.get('seed'),
                nf=cfg.get('nf'),rng_seed=options['seed'],chains=options['chains'],
                eval_samples=options['samples'],eval_burn=options['eval_burn'],thin=options['thin'],
                pair_basis=options['basis'],pair_samples=0 if options['basis']=='off' else options['samples'],
                correlation_image_probes=options['correlation_probes'],
                measure_correlations=not options['skip_correlations'],
                measure_quantum_numbers=not options['skip_quantum_numbers'],
                sc_origins=options['origins'],order_image_probes=options['probes'],
                correction_span=options.get('correction_span',1),sampling_micro=options.get('micro',cfg.get('vap',{}).get('micro')),
                competition_only=options.get('competition_only',False),
                source_run=options['run'],run_dir=options['output'],source_parameter_file='final_params.npz',
                source_theta_sha256=digest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--basis',choices=['ab','extended','off'],default='ab')
    parser.add_argument('--skip-correlations',action='store_true',help='Legacy pair-only measurements')
    parser.add_argument('--competition-only',action='store_true',help='Exact LC/CO/CDW only, requires --basis off')
    parser.add_argument('--micro',type=int,help='Independent order-measurement sweep size; defaults to training')
    parser.add_argument('--skip-quantum-numbers',action='store_true')
    parser.add_argument('--correction-span',type=int,
                        help='Override the training correction span for independent measurements')
    for name,value in (('threads',1),('chains',16),('samples',1024),('origins',1),
                       ('eval-burn',128),('thin',4),('seed',848915),('probes',0),('correlation-probes',0)):
        parser.add_argument('--'+name,type=int,default=value)
    a = parser.parse_args(argv)
    if (a.chains<4 or a.samples<a.chains or a.samples%a.chains or a.probes<0
            or a.probes==1 or a.correlation_probes<0 or a.correlation_probes==1 or min(a.origins,a.threads,a.thin)<1 or a.eval_burn<0):
        parser.error('Use whole frames, >=4 chains, positive threads, stride, origins and 0 or >=2 probes')
    if a.competition_only and (a.basis!='off' or a.probes or a.correlation_probes or a.skip_correlations):
        parser.error('Competition-only requires --basis off, exact correlations and no probes')
    if a.micro is not None and a.micro<1:parser.error('Use positive --micro')
    t,theta,_,digest = read_start(a.run,a.threads)
    cfg = json.loads((a.run/'config.json').read_text())
    sec = measured_sector(t.g,cfg)
    if getattr(sec,'gauge_mask',None) is not None and np.any(sec.gauge_mask) and (a.basis!='off' or (not a.skip_correlations and not a.competition_only)):
        parser.error('Gauge-compensated states support --basis off --competition-only (or quantum-only)')
    if cfg.get('restricted_periodic72'):
        from fullpf_periodic_projection import periodic_trial,restrict,quotient
        p = periodic_trial(t,cfg)
        restrict(t,p,theta)  # Never shorten the group for a released wavefunction.
        sec = quotient(p,sec)
        if cfg.get('quotient_images') != len(sec.coeff):
            raise ValueError('Stored quotient image count disagrees with exact subgroup')
    v = cfg['vap']
    if a.correction_span is None:
        a.correction_span = v.get('correction_span',1)
    if a.correction_span < 1:
        parser.error('Use a positive --correction-span')
    if a.micro is None:a.micro=v['micro']
    chain = ProjectedSampler(t,sec,a.seed,a.chains,a.micro,False,
                             v['global_probability'],v['balanced_probability'],v.get('raw_burn',0),
                             a.correction_span)
    t.global_filter = v.get('global_filter',False)
    t.local_filter = v.get('local_filter',False)
    t.global_probability = v['global_probability']
    t.balanced_probability = v['balanced_probability']
    a.output.mkdir(parents=True,exist_ok=False)
    options = {k:str(x) if isinstance(x,Path) else x for k,x in vars(a).items()}
    write_json(a.output/'config.json',measurement_config(cfg,digest,options))
    start = perf_counter()
    x,logs,stats = chain.draw(theta,a.samples,a.eval_burn,a.thin)
    dt = perf_counter()-start
    proj = ProjectedObservables(sec,logs,a.chains,a.seed+2,a.probes)
    summary = {}
    joint = None
    if not a.skip_correlations:
        from fullpf_projected_correlations import measure_correlations
        # Only exact sums have the same weights. Independent probe streams
        # and the legacy pair-only mode still run through their own kernels.
        if a.basis!='off' and not a.probes and not a.correlation_probes:
            from fullpf_order import JointOrder
            joint = JointOrder(t,x,a.chains,a.origins,a.seed+1,a.basis)
        summary.update(measure_correlations(t,theta,x,logs,sec,a.output,a.chains,
                                            a.correlation_probes,a.seed+3,joint=joint,competition_only=a.competition_only))
    if not a.skip_quantum_numbers:
        from fullpf_quantum_numbers import diagnose
        quantum = diagnose(t,theta,sec,x,logs,a.chains)
        quantum['computed_images'] = len(sec.coeff)
        quantum['sector'] = cfg['projection']
        write_json(a.output/'quantum_numbers.json',quantum)
        summary['quantum_numbers'] = quantum
    if a.basis != 'off':
        summary.update(measure(t,theta,x,a.output,a.chains,a.origins,a.seed+1,a.basis,projection=proj,joint=joint))
    summary.update(source_theta_sha256=digest,sampling_seconds=dt,sampler=stats,
                   projection=cfg['projection'],computed_projection_images=len(sec.coeff),
                   restricted_periodic72=cfg.get('restricted_periodic72',False),
                   Ns=t.g.Ns,Nf=t.nf,V=cfg['V'],t=cfg['t'],t1=cfg['t1'],t2=cfg['t2'],
                   seed=cfg.get('seed'),evaluation_rng_seed=a.seed,observables_rng_seed=a.seed+1,
                   measurement=options)
    write_json(a.output/'summary.json',summary)
    print(sec.description(),'sum n(k)',summary.get('nk_sum','not measured'),'samples',len(x))
    return summary


if __name__ == '__main__':
    main()
