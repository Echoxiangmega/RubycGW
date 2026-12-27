#!/usr/bin/env python3
"""Independent energy, pair and n(k) measurements on a full-space Pfaffian."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np

import run_unrestricted_vmc as runner
from fullpf_order import layout, measure
from fullpf_stats import energy_diagnostics,check_final_checkpoint


def read_parameters(run,initial):
    """Check state identity when a training summary is available."""
    tag = 'initial' if initial else 'final'
    source = tag+'_params.npz'
    with np.load(run/source,allow_pickle=False) as z:
        theta = z['theta'].copy()
    if theta.ndim!=1 or theta.dtype.kind!='f' or not np.isfinite(theta).all():
        raise ValueError('Invalid real Pfaffian parameter vector')
    digest = hashlib.sha256(theta.tobytes()).hexdigest()
    summary = run/'summary.json'
    report = dict(final_parameter_sha256=digest)
    if summary.is_file():
        report = json.loads(summary.read_text())
        expected = report.get(tag+'_parameter_sha256')
        if expected is not None and expected!=digest:
            raise ValueError(f'{source} does not match the parameter hash in summary.json')
    if not initial:
        check_final_checkpoint(run,report)
    return source,theta,digest


def measure_energy(trial,theta,occ,v,chunk,chains):
    """Unweighted independent draws need no overlap logs for reweighting."""
    from unrestricted_ansatz import block_error
    local = trial.local_energies(occ,theta,v,chunk)
    if not np.isfinite(local).all():
        raise FloatingPointError('Nonfinite local energy in independent measurement')
    weights = np.full(len(occ),1./len(occ))
    energy = float(np.dot(weights,local).real)
    variance = float(np.dot(weights,abs(local-energy)**2))
    result = energy_diagnostics(local,chains)
    result.update(E=energy,E_error=block_error(local,chains),E_per_site=energy/trial.g.Ns,
                  variance=variance,variance_per_site=variance/trial.g.Ns,
                  energy_samples=len(occ))
    if 'energy_chain_error' in result:
        result['E_per_site_chain_error'] = result['energy_chain_error']/trial.g.Ns
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path,help='Run containing config.json and final_params.npz')
    p.add_argument('--initial',action='store_true',help='Measure initial_params.npz before any updates')
    p.add_argument('--output',type=Path,required=True,help='New directory, never the training directory')
    p.add_argument('--basis',choices=['ab','extended'],default='ab')
    for name,value in (('samples',4096),('origins',1),('burn',128),('thin',2),('chains',32),
                       ('threads',1),('rng-seed',407271)):
        p.add_argument('--'+name,type=int,default=value)
    p.add_argument('--global-probability',type=float,help='Default inherits the training proposal mixture')
    p.add_argument('--balanced-probability',type=float,help='Weight of interaction-preserving hops')
    p.add_argument('--sweep-size',type=int,help='Default inherits the training sweep length')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--energy-only',action='store_true',
                       help='Skip pair and one-body measurements for an energy ranking')
    group.add_argument('--mixed-q',nargs='+',help='Retain coherent mixing of gamma k kprime m1 m2 m3, fractions x,y or all')
    group.add_argument('--mixed-mode',type=Path,help='Use a saved mixed_pair_mode.npz on independent holdout chains')
    p.add_argument('--independent-mixed',action='store_true',
                   help='Project all fresh chains on a frozen mode discovered with a different RNG seed')
    p.add_argument('--mixed-max-mib',type=float,default=2048,help='Extra pair matrix budget, excludes eigensolver workspace')
    a = p.parse_args()
    if (a.chains<4 or a.samples<=0 or a.samples%a.chains or a.burn<0 or
            min(a.thin,a.threads,a.origins)<1):
        p.error('Require at least four chains, positive whole frames, origins, thin and threads')
    if a.independent_mixed and a.mixed_mode is None:
        p.error('--independent-mixed requires --mixed-mode and fresh independent chains')
    cfg = json.loads((a.run/'config.json').read_text())
    if cfg.get('trial_kind') == 'fullpf_vap':
        p.error('Projected state: use run_fullpf_vap.py with its target sector for projected energy')
    if (cfg['ansatz']!='pfaffian' or cfg.get('geometry') not in ('primitive','ring3','fullpf72')
            or cfg.get('trial_kind') in ('slater72','periodic72')):
        p.error('Only full-space spinless Pfaffian runs are supported')
    source,theta,digest = read_parameters(a.run,a.initial)
    # A new measurement never needs the optimizer's temporary disk or SR layout.
    cfg.update(trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',
               mc_seed=None,sr_scratch_dir=None,packed_sr=False,packed_layout='active',
               amplitude_kernel='cached',pf_threads=a.threads,chains=a.chains,
               rng_seed=a.rng_seed,eval_samples=a.samples,eval_burn=a.burn,thin=a.thin,
               sc_origins=a.origins,pair_basis=a.basis,pair_samples=a.samples,
               source_run=str(a.run.resolve()),source_parameter_file=source,run_dir=str(a.output.resolve()),
               source_theta_sha256=digest)
    if a.global_probability is not None:
        cfg['global_probability'] = a.global_probability
    if a.balanced_probability is not None:
        cfg['balanced_probability'] = a.balanced_probability
    if a.sweep_size is not None:
        cfg['sweep_size'] = a.sweep_size
    g,nf = runner.geometry(cfg)
    if a.energy_only:
        cfg.update(pair_basis='off',pair_samples=0,sc_origins=0)
    else:
        bonds,dr,labels = layout(g,a.basis)
    mixed = None
    if a.mixed_q is not None or a.mixed_mode is not None:
        from fullpf_mixed import MixedOrder
        mixed = dict(momenta=a.mixed_q,max_mib=a.mixed_max_mib,
                     sampling_seed=a.rng_seed,independent=a.independent_mixed,
                     reference=str(a.mixed_mode.resolve()) if a.mixed_mode is not None else None,
                     signature=[cfg['t'],cfg['t1'],cfg['t2'],cfg['V'],nf/g.Ns])
        # Reject aliased momenta and incompatible references before sampling.
        MixedOrder(g,bonds,dr,labels,a.chains,a.threads,mixed)
        cfg['mixed_measurement'] = mixed
    else:
        cfg.pop('mixed_measurement',None)
    trial = runner.make_trial(g,nf,cfg)
    if theta.shape!=(trial.nparam,) or not np.isfinite(theta).all():
        p.error('Incompatible or nonfinite parameter vector')
    a.output.mkdir(parents=True,exist_ok=False)
    runner.write_json(a.output/'config.json',cfg)
    sampler = runner.Metropolis(trial,theta,a.rng_seed,a.chains,cfg.get('sweep_size'))
    start = time.perf_counter()
    occ,rate = sampler.draw(theta,a.samples,a.burn,a.thin)
    sampling_seconds = time.perf_counter()-start
    result = measure_energy(trial,theta,occ,cfg['V'],cfg['chunk_size'],a.chains)
    if a.energy_only:
        result.update(sc_status='not_measured',sc_samples=0)
    else:
        result.update(measure(trial,theta,occ,a.output,a.chains,a.origins,a.rng_seed+1,a.basis,mixed=mixed))
        result['observables_rng_seed'] = a.rng_seed+1
    result['evaluation_rng_seed'] = a.rng_seed
    result.update(final_sampling_seconds=sampling_seconds,final_sampler=sampler.last_kernel_stats,
                  global_probability=trial.global_probability,balanced_probability=trial.balanced_probability,
                  final_evaluation_seconds=time.perf_counter()-start)
    if result.get('energy_ess_estimate') is not None:
        result['energy_ess_per_sampling_second'] = result['energy_ess_estimate']/sampling_seconds
    result.update(Ns=g.Ns,Nf=nf,V=cfg['V'],seed=cfg['seed'],
                  final_acceptance=rate,source_parameter_file=source,source_theta_sha256=cfg['source_theta_sha256'],
                  source_sha256=runner.source_hashes(cfg))
    result['source_sha256']['measure_fullpf_order.py'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    runner.write_json(a.output/'summary.json',result)
    print((a.output/'summary.json').read_text())


if __name__=='__main__':
    main()
