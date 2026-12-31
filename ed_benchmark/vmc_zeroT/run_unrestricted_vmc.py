#!/usr/bin/env python3
"""Compare finite-depth BFGS and SR for full-space Ruby Slater/Pfaffian VMC.

Example (24 sites, 6 fermions, exact ED evaluation after MC optimization):
  OPENBLAS_NUM_THREADS=1 python ed_benchmark/vmc_zeroT/run_unrestricted_vmc.py \
    --L1 2 --L2 2 --V-values 1.5 --ansatz both --optimizer both --ed \
    --steps 40 --samples 512 --output results/unrestricted_2x2
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from math import comb
from decimal import Decimal
import os
import platform
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

try:
    import resource as _resource
except ImportError:  # Windows
    _resource = None
try:
    import psutil as _psutil
except ImportError:  # Optional on Linux; needed for Windows RSS accounting.
    _psutil = None

import numpy as np
from scipy.sparse import load_npz, save_npz
from scipy.sparse.linalg import eigsh

from unrestricted_ansatz import (FullSpaceTrial, primitive_geometry, particle_number,
    ExactProblem, Metropolis, mc_evaluation, energy_gradient, sr_direction, FiniteDepthBFGS, InsufficientESS)
from unrestricted_schedule import (SCHEDULE_DEFAULTS,FOUR_STAGE_KEYS,add_schedule_arguments,point_schedule,
    validate_schedule,training_phase,training_budgets)
from unrestricted_optimization import (split_chains,subset_evaluation,
    limit_wavefunction_step,validation_check)


def write_json(path, data):
    def clean(x):
        if isinstance(x, dict):
            return {k:clean(v) for k,v in x.items()}
        if isinstance(x, (list,tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, (np.integer,np.bool_)):
            return x.item()
        if isinstance(x, (float,np.floating)):
            return float(x) if np.isfinite(x) else None
        return x
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(clean(data),indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
        w.writeheader(); w.writerows(rows)


class Progress:
    """Throttled synchronous progress; never changes RNG or numerical state."""
    def __init__(self,label,interval=30.,bar=False):
        self.label,self.interval = label,interval
        self.bar = bar
        self.started = time.perf_counter()
        self.last,self.previous = -float('inf'),None

    def __call__(self,done,total,detail=''):
        now = time.perf_counter()
        final = done >= total
        if (self.interval <= 0 or self.previous == (done,total,detail)
                or (done > 0 and not final and now-self.last < self.interval)):
            return
        percent = 100*done/max(total,1)
        filled = max(0,min(24,int(percent*24/100)))
        bar = '['+'#'*filled+'-'*(24-filled)+'] ' if self.bar else ''
        print(f'[{self.label}] {bar}{percent:.1f}% ({done:g}/{total:g}) {detail}; elapsed={now-self.started:.1f}s',flush=True)
        self.last,self.previous = now,(done,total,detail)


def read_history(path):
    if not path.exists():
        return []
    def value(x):
        if x == '':
            return None
        if x in ('True','False'):
            return x == 'True'
        try:
            return float(x)
        except ValueError:
            return x
    with path.open(newline='',encoding='utf-8') as f:
        rows = [{k:value(v) for k,v in row.items()} for row in csv.DictReader(f)]
    for row in rows:
        row['step'] = int(row['step'])
    return rows


def save_checkpoint(out, theta, step, history, sampler, bfgs, initial_hash,
                    best_theta, best_score, elapsed, cpu_seconds, baseline, peak):
    """One atomic bundle: parameters, trace, Markov/RNG and optimizer state."""
    payload = dict(schema_version=2,theta=theta,step=step,
        initial_parameter_sha256=initial_hash,history_json=json.dumps(history),
        best_theta=best_theta,best_score=best_score,elapsed_seconds=elapsed,
        cpu_seconds=np.nan if cpu_seconds is None else cpu_seconds,
        rss_baseline=baseline,rss_peak=peak,bfgs_steps=bfgs.steps,
        optimizer_controls_version=2,bfgs_step_scale=bfgs.step_scale,
        bfgs_reject_streak=bfgs.reject_streak,bfgs_validation_fraction=bfgs.validation_fraction,
        bfgs_s=np.array([s for s,y in bfgs.history]).reshape(-1,len(theta)),
        bfgs_y=np.array([y for s,y in bfgs.history]).reshape(-1,len(theta)))
    if sampler is not None:
        payload.update(sampler_occ=sampler.occ,
                       sampler_rng_json=json.dumps(sampler.rng.bit_generator.state))
    tmp = out/'checkpoint.npz.tmp'
    with tmp.open('wb') as f:
        np.savez_compressed(f,**payload)
    tmp.replace(out/'checkpoint.npz')


def restore_checkpoint(out, trial, sampler, bfgs, initial_hash):
    with np.load(out/'checkpoint.npz',allow_pickle=False) as z:
        theta,step = z['theta'].copy(),int(z['step'])
        if theta.shape != (trial.nparam,) or not np.all(np.isfinite(theta)) or step < 0:
            raise ValueError('Invalid checkpoint parameter shape, values, or step')
        legacy = 'schema_version' not in z
        if not legacy and str(z['initial_parameter_sha256']) != initial_hash:
            raise ValueError('Checkpoint initial state does not match initial_params.npz')
        history = read_history(out/'history.csv') if legacy else json.loads(str(z['history_json']))
        history = [row for row in history if int(row['step']) < step]
        if [int(row['step']) for row in history] != list(range(step)):
            raise ValueError('Checkpoint and trace disagree; preserve both files for inspection')
        elapsed = float(history[-1]['elapsed_seconds']) if history else 0.
        state = dict(theta=theta,start_step=step,history=history,elapsed=elapsed,
            cpu_seconds=None,best_theta=theta.copy(),best_score=float('inf'),
            rss_baseline=None,rss_peak=max((r['rss_bytes'] for r in history),default=0),legacy=legacy)
        if not legacy:
            state.update(elapsed=float(z['elapsed_seconds']),cpu_seconds=float(z['cpu_seconds']),
                         best_theta=z['best_theta'].copy(),best_score=float(z['best_score']),
                         rss_baseline=int(z['rss_baseline']),rss_peak=int(z['rss_peak']))
            if not np.isfinite(state['cpu_seconds']):
                state['cpu_seconds'] = None
            if sampler is not None:
                occ = z['sampler_occ'].copy()
                if occ.shape != sampler.occ.shape:
                    raise ValueError('Checkpoint chain shape differs; keep --chains unchanged')
                sampler.occ = occ
                sampler.rng.bit_generator.state = json.loads(str(z['sampler_rng_json']))
            bfgs.steps = int(z['bfgs_steps'])
            bfgs.history = [(s.copy(),y.copy()) for s,y in zip(z['bfgs_s'],z['bfgs_y'])]
            if ('optimizer_controls_version' in z and 'bfgs_validation_fraction' in z
                    and int(z['optimizer_controls_version'])==2
                    and float(z['bfgs_validation_fraction'])==bfgs.validation_fraction):
                bfgs.step_scale = float(z['bfgs_step_scale'])
                bfgs.reject_streak = int(z['bfgs_reject_streak'])
                if not np.isfinite(bfgs.step_scale) or not 0<bfgs.step_scale<=1 or not 0<=bfgs.reject_streak<3:
                    raise ValueError('Invalid checkpoint optimizer step controls')
            else:
                # Old secants used the entire pool, including validation chains.
                bfgs.history.clear();bfgs.steps = 0
                state['optimizer_controls_migrated'] = True
    return state


def rss_bytes():
    if sys.platform == 'win32':
        if _psutil is None:
            raise RuntimeError('Windows memory accounting needs psutil: python -m pip install psutil')
        return int(_psutil.Process().memory_info().rss)
    try:
        return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
    except (OSError,IndexError,ValueError,AttributeError):
        if _psutil is not None:
            return int(_psutil.Process().memory_info().rss)
        if _resource is not None:
            return int(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024)
        raise RuntimeError('Memory accounting needs psutil: python -m pip install psutil')


def peak_rss_bytes():
    if _resource is not None:
        return int(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024)
    if _psutil is not None:
        value = getattr(_psutil.Process().memory_info(),'peak_wset',None)
        return None if value is None else int(value)
    return None


class PeakRSS:
    """Sample process RSS separately for training and final evaluation."""
    def __enter__(self):
        self.baseline = self.peak = rss_bytes()
        self.stop = threading.Event()
        def monitor():
            while not self.stop.wait(.01):
                self.peak = max(self.peak,rss_bytes())
        self.thread = threading.Thread(target=monitor,daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.peak = max(self.peak,rss_bytes())
        self.stop.set(); self.thread.join()


def geometry(a):
    if a.get('geometry', 'primitive') in ('ring3','periodic72','fullpf72'):
        from geometry import make_ring3_supercell
        scale = 2 if a.get('geometry') in ('periodic72','fullpf72') else 1
        g = make_ring3_supercell(scale*a['L1'],scale*a['L2'],a['t'],a['t1'],a['t2'])
    else:
        g = primitive_geometry(a['L1'],a['L2'],a['t'],a['t1'],a['t2'])
    nf=particle_number(g,a['filling'],a.get('nf'));g._vmc_particle_number=nf
    return g,nf


def make_trial(g, nf, a):
    star = None
    if a.get('geometry') in ('ring3','periodic72','fullpf72'):
        from supercell_ansatz import ring3_periodic_star_formfactor
        scale = 2 if a.get('geometry') in ('periodic72','fullpf72') else 1
        star = ring3_periodic_star_formfactor(g,scale*a['L1'],scale*a['L2'])
    if a.get('trial_kind') == 'fullpf_only' and a.get('geometry') == 'primitive':
        from fullpf_seeds import periodic_star
        star = periodic_star(g)
    if a.get('trial_kind')=='slater72':
        from slater72_pretrain import Slater72Trial
        return Slater72Trial(g,nf,a['slater_L1'],a['slater_L2'],a['slater_occupations'],
            a['backflow']=='bond',a['jastrow_shells'],star=star,
            amplitude_kernel=a.get('amplitude_kernel','cached'),kernel_backend=a.get('kernel_backend','auto'))
    if a.get('geometry')=='periodic72':
        from periodic72_ansatz import Periodic72Trial
        if a['ansatz']!='pfaffian':
            raise ValueError('periodic72 currently supports --ansatz pfaffian')
        return Periodic72Trial(g,nf,a['L1'],a['L2'],a['backflow']=='bond',a['jastrow_shells'],
            star=star,amplitude_kernel=a.get('amplitude_kernel','cached'),random_kind=a.get('random_kind','mixed'),
            random_amplitude=a.get('random_amplitude',.5),kernel_backend=a.get('kernel_backend','auto'))
    trial = FullSpaceTrial(g,nf,a['ansatz'],a['backflow']=='bond',a['jastrow_shells'],star=star,
                          amplitude_kernel=a.get('amplitude_kernel','cached'),kernel_backend=a.get('kernel_backend','auto'),
                          derivative_kernel=a.get('derivative_kernel','auto'),
                          random_kind=a.get('random_kind','mixed'),random_amplitude=a.get('random_amplitude',.5))

    if a.get('trial_kind') == 'fullpf_only':
        trial.shell_index = a.get('shell_index', 0)
        trial.shell_sector = a.get('shell_sector', 'auto')
        if trial.random_kind!='stratified' and (trial.shell_index or trial.shell_sector!='auto'):
            raise ValueError('Explicit shell controls require --random-kind stratified')
        trial.pair_background = a.get('pair_background','normal')
        if trial.random_kind!='stratified' and trial.pair_background!='normal':
            raise ValueError('Pair backgrounds require --random-kind stratified')
        trial.pair_window = a.get('pair_window', .15)
        if trial.shell_index < 0 or not np.isfinite(trial.pair_window) or trial.pair_window < 0:
            raise ValueError('Require nonnegative shell-index and finite nonnegative pair-window')
        trial.fused_pf = (a.get('pf_engine', 'legacy') == 'fused' and
                          trial.kernel_backend == 'numba' and trial.amplitude_kernel == 'cached')
        if a.get('packed_layout','active') not in ('active','inverse'):
            raise ValueError('Unknown packed derivative layout')
        if a.get('packed_layout')=='inverse' and not (a.get('packed_sr') and trial.fused_pf
                and trial.derivative_kernel=='auto'):
            raise ValueError('--packed-layout inverse needs --packed-sr and fused Numba analytic derivatives')
        if a.get('packed_sr_min_samples',1)<1:
            raise ValueError('--packed-sr-min-samples must be positive')
        if a.get('packed_sr'):
            if not (a.get('compact_sr') and a.get('mode')=='mc' and a.get('optimizer')=='sr'
                    and trial.kernel_backend=='numba' and a.get('sr_solver')!='woodbury'):
                raise ValueError('--packed-sr requires Numba compact MC SR and --sr-solver auto or cg')
        if a.get('sr_scratch_dir') is not None:
            if not Path(a['sr_scratch_dir']).is_dir():
                raise ValueError('--sr-scratch-dir must be an existing directory')
            if not (a.get('compact_sr') and a.get('mode')=='mc' and a.get('optimizer')=='sr'):
                raise ValueError('--sr-scratch-dir requires compact MC SR')
        trial.global_probability = a.get('global_probability', .05)
        if not 0. < trial.global_probability < 1.:
            raise ValueError('--global-probability must lie strictly between 0 and 1')
        trial.local_filter = a.get('local_filter',False)
        if trial.local_filter and not trial.fused_pf:
            raise ValueError('--local-filter requires fused Pfaffian sampling')
        trial.global_filter = a.get('global_filter',False)
        if trial.global_filter and not trial.fused_pf:
            raise ValueError('--global-filter requires fused Pfaffian sampling')
        trial.balanced_probability = a.get('balanced_probability',0.)
        if not 0. <= trial.balanced_probability < 1.-trial.global_probability:
            raise ValueError('Require 0 <= balanced-probability < 1 - global-probability')
        if trial.balanced_probability and not trial.fused_pf:
            raise ValueError('Balanced hops require the fused Numba Pfaffian sampler')
        if a.get('sr_blas_threads',0)<0:
            raise ValueError('SR BLAS thread count must be nonnegative')
        trial.pf_threads = a.get('pf_threads', 1)
        if trial.pf_threads < 1:
            raise ValueError('--pf-threads must be positive')
    return trial


def source_hashes(a):
    names = ['unrestricted_ansatz.py','unrestricted_fast_updates.py','unrestricted_compiled.py','unrestricted_optimization.py','unrestricted_sr.py','run_unrestricted_vmc.py','unrestricted_schedule.py']
    if a.get('schedule') == 'four-stage-decay':
        names.extend(['periodic72_decay_schedule.py','run_periodic72_decay_vscan.py'])
    if a.get('schedule') == 'slater-pf-decay':
        names.extend(['hybrid_pf_schedule.py','slater72_pretrain.py','run_slater72_fullpf_vscan.py'])
    if a.get('measure_orders'):
        names.extend(['unrestricted_observables.py','unrestricted_pair_updates.py','pseudospin_co_observables.py','order_competition.py'])
    if a.get('geometry') in ('ring3','fullpf72'):
        names.extend(['run_unrestricted_supercell.py','supercell_ansatz.py'])
    if a.get('trial_kind')=='fullpf_only':
        if a.get('mixed_measurement') is not None:
            names.append('fullpf_mixed.py')
        if a.get('packed_sr'):
            names.append('fullpf_packed.py')
            if a.get('packed_layout')=='inverse':
                names.append('fullpf_inverse.py')
        names.extend(['run_fullpf_only_vscan.py', 'vmc_ansatz.py', 'periodic72_decay_schedule.py', 'fullpf_kernels.py', 'fullpf_columns.py', 'fullpf_joint.py', 'fullpf_transitions.py', 'fullpf_sr.py', 'fullpf_seeds.py', 'filling_diagnostics.py',
                      'fullpf_order.py','fullpf_fermi.py','fullpf_measure_kernels.py','fullpf_vertex.py','fullpf_stats.py'])
    if a.get('geometry') == 'periodic72':
        names.extend(['run_periodic72_vscan.py','periodic72_ansatz.py','supercell_ansatz.py','filling_diagnostics.py'])
    return {name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in names}


def load_exact(g, nf, V, a):
    reference = a.get('reference')
    if reference:
        from core import FixedHamiltonian
        # Avoid allocating hopping triplets again in every worker.
        z = np.load(Path(reference)/'reference.npz')
        h = object.__new__(FixedHamiltonian)
        h.g,h.nf,h.V = g,nf,V
        h.states = z['states']
        h.operator = load_npz(Path(reference)/'hamiltonian.npz')
        return ExactProblem(g,nf,V,a['max_exact_states'],hamiltonian=h)
    return ExactProblem(g,nf,V,a['max_exact_states'])


def sampling_stream(a):
    """Optional branch-specific stream, independent of array order and parallelism."""
    base = a.get('mc_seed')
    if base is None:
        return a['rng_seed']
    if base<0:
        raise ValueError('--mc-seed must be nonnegative')
    # Separate stochastic sampling from matched shell and tensor initialization.
    keys = ('mc_seed','geometry','L1','L2','nf','filling','t','t1','t2','V',
            'shell_sector','shell_index','seed','pair_background','rng_seed')
    payload = json.dumps([a.get(k) for k in keys],separators=(',',':'),allow_nan=False)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8],'big') >> 2


def worker(a):
    out = Path(a['run_dir']); out.mkdir(parents=True,exist_ok=True)
    started = time.perf_counter()
    verbose = a.get('log_level','compact') == 'verbose'
    def detail_log(*args, **kwargs):
        if verbose:print(*args, **kwargs)
    print(f'[worker] V={a["V"]:g} {a["seed"]}/{a["ansatz"]}/{a["optimizer"]}, '
          f'{a.get("point_role","anchor")} target={a["steps"]}; output={out}',flush=True)
    print('[init] constructing geometry, Jastrow and backflow channels',flush=True)
    g,nf = geometry(a)
    trial = make_trial(g,nf,a)
    print(f'[init] trial ready: Ns={g.Ns}, Nf={nf}, parameters={trial.nparam}, backend={trial.kernel_backend}, elapsed={time.perf_counter()-started:.1f}s',flush=True)
    if a.get('geometry')=='periodic72':
        print(f'[translation] {a["L1"]}x{a["L2"]} cells of 72 sites; '
              f'{trial.norb} independent complex F entries; all relative-cell separations retained; '
              'no fixed momentum-block occupation counts',flush=True)
        np.savez_compressed(out/'variational_layout.npz',site_cell=trial.sc,internal_site=trial.internal,
            upper_i=trial.upper[0],upper_j=trial.upper[1],orbit_index=trial.orbit_index,
            orbit_sign=trial.orbit_sign,cell_matrix=np.array([[2,2],[-2,4]]),
            physical_matrix=g.M,cell_repetitions=[a['L1'],a['L2']])
    def progress(label):
        return Progress(label,a.get('progress_interval',30.),bar=a.get('geometry')=='periodic72' or a.get('progress_bar',False)) if verbose else None
    resuming = a.get('resume',False) and (out/'checkpoint.npz').exists()
    if resuming and (out/'initial_params.npz').exists():
        with np.load(out/'initial_params.npz',allow_pickle=False) as z:
            theta = z['theta'].copy()
        if theta.shape != (trial.nparam,):
            raise ValueError('Initial parameter shape does not match this run')
    else:
        if a.get('warm_start'):
            with np.load(a['warm_start'],allow_pickle=False) as z:
                theta = z['theta'].copy()
            if theta.shape != (trial.nparam,) or not np.all(np.isfinite(theta)):
                raise ValueError('Invalid continuation parameter vector')
            print(f'[continuation] V={a["V"]:g} from V={a["warm_start_V"]:g}: {a["warm_start"]}',flush=True)
        else:
            print(f'[init] preparing seed {a["seed"]}',flush=True)
            theta = trial.initialize(a['seed'],a['seed_amplitude'],a['jitter'],a['rng_seed'])
            if hasattr(trial,'seed_diagnostics'):
                write_json(out/'seed_diagnostics.json',trial.seed_diagnostics)
                detail_log(f'[seed shell] {trial.seed_diagnostics}',flush=True)
        np.savez(out/'initial_params.npz',theta=theta)
    init_hash = hashlib.sha256(theta.tobytes()).hexdigest()
    if a.get('warm_start_parameter_sha256') and init_hash != a['warm_start_parameter_sha256']:
        raise ValueError('Continuation initial parameters differ from the preceding V final state')
    exact = load_exact(g,nf,a['V'],a) if a['mode']=='exact' else None
    print(f'[init] parameters ready; initializing {a["chains"]} Markov chains',flush=True)
    stream = sampling_stream(a)
    sampler = Metropolis(trial,theta,stream+1009,a['chains'],a.get('sweep_size')) if exact is None else None
    bfgs = FiniteDepthBFGS(a['bfgs_depth'])
    bfgs.validation_fraction = a.get('validation_fraction',.25) if sampler is not None and a['optimizer']=='bfgs' else 0.
    hashes = source_hashes(a)
    history,start_step,elapsed_before,cpu_before = [],0,0.,0.
    previous_baseline,previous_peak,legacy = None,0,False
    best_theta,best_score = theta.copy(),float('inf')
    if resuming:
        state = restore_checkpoint(out,trial,sampler,bfgs,init_hash)
        theta,start_step,history = state['theta'],state['start_step'],state['history']
        elapsed_before,cpu_before = state['elapsed'],state['cpu_seconds']
        best_theta,best_score = state['best_theta'],state['best_score']
        previous_baseline,previous_peak,legacy = state['rss_baseline'],state['rss_peak'],state['legacy']
        if start_step > a['steps']:
            raise ValueError(f'Checkpoint already has {start_step} steps; do not reduce --steps')
        event_path = out/'resume_events.json'
        events = json.loads(event_path.read_text()) if event_path.exists() else []
        events.append(dict(resumed_from_step=start_step,legacy_parameters_only=legacy,
            sampler_rng_restored=not legacy and sampler is not None,
            optimizer_history_restored=not legacy and not state.get('optimizer_controls_migrated',False),
            optimizer_controls_migrated=state.get('optimizer_controls_migrated',False),settings=a,source_sha256=hashes))
        write_json(event_path,events)
        detail = 'legacy parameters; fresh chains/RNG and optimizer history' if legacy else 'parameters, chains/RNG and optimizer history'
        resume_progress = (f'final evaluation after {start_step} steps' if start_step==a['steps']
                    else f'continuing at {start_step+1}/{a["steps"]}')
        print(f'[resume] {a["ansatz"]}/{a["optimizer"]}: {resume_progress}; {detail}',flush=True)
        if state.get('optimizer_controls_migrated'):
            print('[resume] new step controls: rebuild curvature history; parameters and chains/RNG preserved',flush=True)
        write_csv(out/'history.csv',history)
    opt_start = time.perf_counter()
    cpu_start = time.process_time()
    with PeakRSS() as memory:
        baseline = memory.baseline if previous_baseline is None else previous_baseline
        save_checkpoint(out,theta,start_step,history,sampler,bfgs,init_hash,best_theta,best_score,
                        elapsed_before,cpu_before,baseline,max(previous_peak,memory.peak))
        for step in range(start_step,a['steps']):
            start = time.perf_counter()
            if a['time_budget'] is not None and step > start_step and start-opt_start >= a['time_budget']:
                break
            phase = training_phase(a,step)
            label = f'V={a["V"]:g} {a["seed"]} step={step+1}/{a["steps"]}'
            detail_log(f'[step] {label}, {phase["stage"]}, samples={phase["train_samples"]}',flush=True)
            if phase['stage_bfgs_reset']:
                bfgs.history.clear(); bfgs.steps = 0
                bfgs.step_scale,bfgs.reject_streak = 1.,0
            if step == start_step or phase['stage_bfgs_reset']:
                print(f'[stage] {phase["stage"]}: samples={phase["train_samples"]}, '
                      f'lr={phase["learning_rate"]:g}, shift={phase["sr_shift"]:g}',flush=True)
            t0 = time.perf_counter()
            sampling_seconds = 0.
            joint = None
            if exact is not None:
                ev = exact.evaluate(trial,theta,a['chunk_size']); acceptance = None
            else:
                occ,acceptance = sampler.draw(theta,phase['train_samples'],a['burn'],a['thin'],
                    progress=progress('sampling '+label))
                sampling_seconds = time.perf_counter()-t0
                if (a.get('trial_kind') == 'fullpf_only' and a.get('compact_sr', False)
                        and a['optimizer']=='sr' and trial.fused_pf and trial.derivative_kernel=='auto'):
                    from fullpf_joint import JointDerivatives
                    joint = JointDerivatives(trial,theta,occ,a['chunk_size'],a['max_jacobian_mib'],
                        packed=a.get('packed_sr',False) and len(occ)>=a.get('packed_sr_min_samples',1),
                        scratch=a.get('sr_scratch_dir'),layout=a.get('packed_layout','active'))
                ev = mc_evaluation(trial,theta,occ,a['V'],a['chunk_size'],chains=a['chains'],
                    progress=progress('energy '+label),joint=joint)
            eval_seconds = time.perf_counter()-t0
            fit_mask,validation_mask,fit_chains,validation_chains = split_chains(
                len(ev.occ),a['chains'],a.get('validation_fraction',.25) if exact is None and a['optimizer']=='bfgs' else 0.)
            fit_ev = subset_evaluation(ev,fit_mask,fit_chains) if validation_mask is not None else ev
            validation_ev = subset_evaluation(ev,validation_mask,validation_chains)
            if validation_ev is not None:
                detail_log(f'[pool] fit={len(fit_ev.occ)} ({fit_chains} chains), held-out={len(validation_ev.occ)} ({validation_chains} chains)',flush=True)
            if ev.energy < best_score:
                best_score,best_theta = ev.energy,theta.copy()
            t0 = time.perf_counter()
            compact_sr = (a.get('trial_kind') == 'fullpf_only' and a.get('compact_sr', False)
                          and exact is None and a['optimizer'] == 'sr')
            if joint is not None:
                grad,jac,alloc = joint.finish(fit_ev)
                del joint
            elif compact_sr:
                if a.get('packed_sr') and len(fit_ev.occ)>=a.get('packed_sr_min_samples',1):
                    from fullpf_packed import packed_gradient as gradient_builder
                else:
                    from fullpf_sr import compact_gradient as gradient_builder
                grad,jac,alloc = gradient_builder(trial,theta,fit_ev,a['chunk_size'],
                    a['max_jacobian_mib'],progress('gradient '+label),scratch=a.get('sr_scratch_dir'))
            else:
                grad,jac,alloc = energy_gradient(trial,theta,fit_ev,a['chunk_size'],
                    store_jacobian=a['optimizer']=='sr',max_jacobian_mib=a['max_jacobian_mib'],
                    progress=progress('gradient '+label),real_jacobian=a['optimizer']=='sr')
            gradient_seconds = time.perf_counter()-t0
            t0 = time.perf_counter()
            info = {}
            if a['optimizer']=='sr':
                residual_force = ev.residual if ev.psi is not None else np.sqrt(ev.weights)*(ev.local-ev.weights@ev.local)
                sample_force = 2*np.r_[residual_force.real,residual_force.imag]
                solve_sr = sr_direction
                extra_sr = {}
                if a.get('sr_regularization','absolute') == 'diagonal':
                    from unrestricted_sr import diagonal_scaled_direction
                    solve_sr = diagonal_scaled_direction
                    extra_sr['diagonal_floor'] = a.get('sr_diagonal_floor',1e-6)
                from contextlib import nullcontext
                blas = nullcontext()
                sr_threads = a.get('sr_blas_threads',0)
                if sr_threads:
                    try:
                        from threadpoolctl import threadpool_limits
                        blas = threadpool_limits(limits=sr_threads,user_api='blas')
                    except ImportError:
                        if step==start_step:
                            print('[SR] threadpoolctl unavailable, keeping environment BLAS settings',flush=True)
                        sr_threads = 0
                with blas:
                    direction,info = solve_sr(jac,grad,phase['sr_shift'],a['cg_tol'],a['cg_maxiter'],
                        solver=a.get('sr_solver','auto'),dual_max_rows=a.get('sr_dual_max_rows',2048),
                        progress=progress('SR solve '+label),sample_force=sample_force,
                        preconditioner=a.get('sr_preconditioner','auto'),
                        precondition_rank=a.get('sr_precondition_rank',64),**extra_sr)
                if a.get('trial_kind')=='fullpf_only':
                    info['sr_blas_limit'] = sr_threads
                del blas
                del jac
                if info['sr_regularization_retries'] and (verbose or not history or
                        history[-1].get('sr_shift_effective') != info['sr_shift_effective'] or
                        history[-1].get('sr_relative_shift') != info['sr_relative_shift']):
                    print(f'[SR damping] step={step+1}, shift={info["sr_shift_effective"]:g}, '
                          f'diag_shift={info["sr_relative_shift"]:g}, residual={info["cg_relative_residual"]:.3g}',flush=True)
                if info.get('sr_sample_fallback') and (verbose or not history or
                        history[-1].get('sr_sample_fallback') != info['sr_sample_fallback']):
                    print(f'[SR fallback] {info["sr_sample_fallback"]}',flush=True)
            else:
                direction = bfgs.direction(grad)
            solve_seconds = time.perf_counter()-t0
            if not np.all(np.isfinite(direction)) or np.dot(grad,direction) <= 0:
                direction = grad.copy()
                bfgs.history.clear()
                bfgs.steps = 0
                info['direction_fallback'] = True
            lr = phase['learning_rate']
            if a.get('schedule','constant') == 'constant':
                lr = a.get(a['optimizer']+'_learning_rate') or lr
            phase['learning_rate'] = lr
            delta = -lr*direction
            norm = np.linalg.norm(delta)
            if norm > a['max_step_norm']:
                delta *= a['max_step_norm']/norm
            t0 = time.perf_counter()
            if exact is None and a['optimizer']=='bfgs':
                delta,trust_info = limit_wavefunction_step(trial,theta,fit_ev,delta,a['chunk_size'],
                    a.get('wavefunction_radius',.1),progress=progress('step control '+label))
                # Independent block limits can change a cross-block BFGS direction.
                if float(grad@delta)>=0:
                    bfgs.history.clear();bfgs.steps = 0
                    delta = -lr*grad
                    delta *= min(1.,a['max_step_norm']/max(np.linalg.norm(delta),1e-300))
                    delta,trust_info = limit_wavefunction_step(trial,theta,fit_ev,delta,a['chunk_size'],a.get('wavefunction_radius',.1))
                    info['direction_fallback'] = True
                info.update(trust_info)
            used_scale = bfgs.step_scale if a['optimizer']=='bfgs' else 1.
            info['step_scale_before'] = used_scale
            delta *= used_scale
            accepted,new_ev = False,None
            overlap_scale = None
            trials = 0
            for backtrack in range(a['max_backtracks']+1):
                trials += 1
                proposal = theta+delta
                detail_log(f'[line-search] {label}, trial={trials}/{a["max_backtracks"]+1}, step_norm={np.linalg.norm(delta):.4g}',flush=True)
                try:
                    candidate = (exact.evaluate(trial,proposal,a['chunk_size']) if exact is not None
                        else mc_evaluation(trial,proposal,ev.occ,a['V'],a['chunk_size'],reference=ev,
                            progress=progress(f'line-search {label} trial={trials}'),
                            min_ess=a['min_ess_fraction']*len(ev.occ)))
                    candidate_fit = subset_evaluation(candidate,fit_mask,fit_chains) if validation_mask is not None else candidate
                    ess_ok = exact is not None or candidate_fit.ess >= a['min_ess_fraction']*len(fit_ev.occ)
                    val_ok = True
                    if validation_ev is not None:
                        candidate_validation = subset_evaluation(candidate,validation_mask,validation_chains)
                        val_ok,val_info = validation_check(validation_ev,candidate_validation,validation_chains,
                            a['min_ess_fraction'],a.get('validation_sigma',0.))
                        info.update(val_info)
                        detail_log(f'[validation] dE={val_info["validation_energy_change"]:.6g} +/- {val_info["validation_change_error"]:.3g}, ESS={candidate_validation.ess:.1f}/{len(candidate_validation.occ)}, pass={val_ok}',flush=True)
                    detail_log(f'[line-search] E_fit={candidate_fit.energy:.9f}, ESS={candidate_fit.ess:.1f}/{len(fit_ev.occ)}, ESS_ok={ess_ok}',flush=True)
                    if ess_ok and (validation_ev is None or val_info['validation_ess_ok']):
                        if overlap_scale is None:overlap_scale = used_scale
                    if ess_ok and val_ok and candidate_fit.energy <= fit_ev.energy+1e-4*float(grad@delta):
                        accepted,new_ev = True,candidate
                        new_fit_ev = candidate_fit
                        break
                except InsufficientESS as error:
                    detail_log(f'[line-search] ESS={error.ess:.1f}/{len(ev.occ)} below {error.minimum:g}; skip local energy and backtrack',flush=True)
                except (FloatingPointError,np.linalg.LinAlgError):
                    pass
                if backtrack<a['max_backtracks']:
                    delta *= .5;used_scale *= .5
            if accepted:
                if a['optimizer']=='bfgs':
                    # Same exact sum or reweighted MC pool at both ends of
                    # the secant. Finite-history storage does not retain O_sa.
                    next_grad,_,_ = energy_gradient(trial,proposal,new_fit_ev,a['chunk_size'],
                        progress=progress('secant-gradient '+label))
                    info.update(bfgs.update(delta,next_grad-grad))
                theta = proposal
                if new_ev.energy < best_score:
                    best_score,best_theta = new_ev.energy,theta.copy()
            if a['optimizer']=='bfgs':
                # A new noisy direction need not inherit tiny scales tried only
                # because a previous direction failed energy/hold-out checks.
                control_scale = used_scale if accepted or overlap_scale is None else overlap_scale
                failure_restart = bfgs.record_step(accepted,control_scale)
                info['bfgs_failure_restart'] = failure_restart
                info['bfgs_reset'] = bool(info.get('bfgs_reset',False) or failure_restart)
                info['step_scale_after'] = bfgs.step_scale
                info['optimizer_reject_streak'] = bfgs.reject_streak
            line_seconds = time.perf_counter()-t0
            row = dict(step=step,E=ev.energy,E_per_site=ev.energy/g.Ns,
                point_role=a.get('point_role','anchor'),**phase,
                mc_E_error=ev.error,variance=ev.variance,gradient_norm=float(np.linalg.norm(grad)),
                accepted=accepted,E_correlated_after=None if new_ev is None else new_ev.energy,
                E_fit_before=fit_ev.energy,E_fit_after=None if new_ev is None else new_fit_ev.energy,
                fit_samples=len(fit_ev.occ),validation_samples=0 if validation_ev is None else len(validation_ev.occ),
                line_search_trials=trials,step_norm=float(np.linalg.norm(delta)) if accepted else 0.,
                acceptance=acceptance,sampling_local_seconds=eval_seconds,gradient_seconds=gradient_seconds,
                compact_sr=compact_sr,sampling_seconds=sampling_seconds,local_energy_seconds=eval_seconds-sampling_seconds,
                direction_seconds=solve_seconds,line_search_seconds=line_seconds,
                step_seconds=time.perf_counter()-start,elapsed_seconds=elapsed_before+time.perf_counter()-opt_start,
                rss_bytes=rss_bytes(),**alloc,**info)
            if a.get('trial_kind')=='fullpf_only' and exact is None:
                row.update({'sampler_'+name:value for name,value in sampler.last_kernel_stats.items()})
            history.append(row)
            # The checkpoint owns its trace, so a crash between these writes
            # cannot mix parameters from one step with a trace from another.
            save_checkpoint(out,theta,step+1,history,sampler,bfgs,init_hash,best_theta,best_score,
                row['elapsed_seconds'],None if cpu_before is None else cpu_before+time.process_time()-cpu_start,
                baseline,max(previous_peak,memory.peak))
            write_csv(out/'history.csv',history)
            sr_status = (f", shift={info['sr_shift_effective']:g}, rel={info['sr_relative_shift']:g}"
                         if a['optimizer']=='sr' else '')
            if a['optimizer']=='sr' and a.get('sr_regularization','absolute')=='diagonal':
                sr_status += ', reg=diagonal'
            lr_status = (f", lr={phase['learning_rate']:.6g}, segment={phase['lr_segment']}/{phase['lr_segments']}"
                         if 'lr_segment' in phase else '')
            bar = ('['+'#'*int(16*(step+1)/a['steps'])+'-'*(16-int(16*(step+1)/a['steps']))+'] '
                   if a.get('progress_bar',False) else '')
            print(f"[{a['ansatz']}/{a['optimizer']}/{a['seed']}] {step+1}/{a['steps']} "
                  f"({100*(step+1)/a['steps']:.1f}%) {bar}{phase['stage']} "
                  f"E={ev.energy:.9f} +/- {ev.error:.3g}, E/site={ev.energy/g.Ns:.9f}, "
                  f"accept={accepted}{sr_status}{lr_status}, dt={row['step_seconds']:.1f}s",flush=True)
    invocation_seconds = time.perf_counter()-opt_start
    training_seconds = elapsed_before+invocation_seconds
    training_cpu_seconds = None if cpu_before is None else cpu_before+time.process_time()-cpu_start
    highwater_bytes = peak_rss_bytes()
    training_highwater = None if highwater_bytes is None else highwater_bytes/2**20
    # Evaluate the last iterate, not the noisy minimum among training scores.
    # The best-training checkpoint is saved separately, without claiming its
    # energy is an unbiased estimate or silently selecting via ED.
    np.savez(out/'final_params.npz',theta=theta)
    np.savez(out/'best_training_params.npz',theta=best_theta)
    t0 = time.perf_counter()
    orders_accumulator = None
    with PeakRSS() as eval_memory:
        if a['ed'] or exact is not None:
            if exact is None:
                exact = load_exact(g,nf,a['V'],a)
            final = exact.evaluate(trial,theta,a['chunk_size'])
            initial = exact.evaluate(trial,np.load(out/'initial_params.npz')['theta'],a['chunk_size'])
            np.savez_compressed(out/'final_state.npz',psi=final.psi,states=exact.H.states)
            np.savez_compressed(out/'site_density.npz',
                density=np.bincount(final.occ.ravel(),weights=np.repeat(final.weights,nf),minlength=g.Ns))
            final_source = 'exact_fixed_N_sum'
        else:
            print(f'[final] independent sampling: {a["eval_samples"]} states',flush=True)
            final_sampler = Metropolis(trial,theta,stream+99173,a['chains'],a.get('sweep_size'))
            final_sampling_start = time.perf_counter()
            occ,final_acceptance = final_sampler.draw(theta,a['eval_samples'],a['eval_burn'],a['thin'],
                progress=progress('final sampling'))
            final_sampling_seconds = time.perf_counter()-final_sampling_start
            if a.get('measure_orders',False):
                from unrestricted_observables import OrderAccumulator
                orders_accumulator = OrderAccumulator(trial,np.full(len(occ),1/len(occ)))
                print('[final] fused energy and hopping observables: one shared pass',flush=True)
            final = mc_evaluation(trial,theta,occ,a['V'],a['chunk_size'],chains=a['chains'],
                hop_observer=None if orders_accumulator is None else orders_accumulator.consume,
                progress=progress('final energy + orders'))
            initial,final_source = None,'independent_MC'
        order_summary = {}
        if a.get('measure_orders', False):
            from unrestricted_observables import measure_orders
            label = 'density, bonds, charge/current/pseudospin correlations'
            if a['pair_samples']:
                label += ' and pairs'
            print(f'[observables] {label}',flush=True)
            order_summary = measure_orders(trial,theta,final,out,chunk=a['chunk_size'],
                chains=a['chains'],pair_samples=a['pair_samples'],pair_origins=a['pair_origins'],
                rng_seed=stream+200003,accumulated=orders_accumulator,
                progress=progress('final correlations'), pair_basis=a.get('pair_basis','off'),
                sc_origins=a.get('sc_origins',1), legacy_pairs=a.get('legacy_pairs',True))
    summary = dict(ansatz=a['ansatz'],optimizer=a['optimizer'],seed=a['seed'],V=a['V'],
        rng_seed=a['rng_seed'],
        pf_engine='fused' if getattr(trial,'fused_pf',False) else 'legacy',
        pf_threads=getattr(trial,'pf_threads',1),
        sampling_seconds=sum(r.get('sampling_seconds',0.) for r in history),
        local_energy_seconds=sum(r.get('local_energy_seconds',0.) for r in history),
        kernel_backend=trial.kernel_backend,kernel_backend_requested=a.get('kernel_backend','auto'),
        derivative_kernel=a.get('derivative_kernel','auto'),
        derivative_fallbacks=trial.derivative_fallbacks,
        schedule=a.get('schedule','constant'),point_role=a.get('point_role','anchor'),target_steps=a['steps'],
        sweep_size=nf if a.get('sweep_size') is None else a['sweep_size'],
        phase_switches=a.get('phase_switches',[]),phase_samples=a.get('phase_samples',[a['samples']]),
        phase_names=a.get('phase_names',['constant'] if a.get('schedule','constant')=='constant'
            else ['early','late','transition','refine'] if a.get('schedule') in ('four-stage','four-stage-decay') else ['early','late','refine']),
        phase_learning_rates=a.get('phase_learning_rates',[a['learning_rate']]),
        phase_sr_shifts=a.get('phase_sr_shifts',[a['sr_shift']]),
        scan_mode=a.get('scan_mode','independent'),direction=a.get('direction','up'),
        warm_start=a.get('warm_start'),warm_start_V=a.get('warm_start_V'),
        warm_start_parameter_sha256=a.get('warm_start_parameter_sha256'),
        final_parameter_sha256=hashlib.sha256(theta.tobytes()).hexdigest(),
        L1=a['L1'],L2=a['L2'],Ns=g.Ns,Nf=nf,primitive_cells=g.num_cells,
        geometry=a.get('geometry','primitive'),torus_matrix=g.M.tolist(),
        spatial_constraints=('72-site simultaneous F-index translations; covariant shared Jastrow/backflow'
                             if a.get('geometry')=='periodic72' else 'none beyond physical torus PBC'),
        variational_cell_sites=72 if a.get('geometry')=='periodic72' else g.Ns,
        n_real_parameters=trial.nparam,
        bfgs_depth=a['bfgs_depth'],backflow=a['backflow'],initial_parameter_sha256=init_hash,
        mc_force_estimator='complex_centered_covariance',sr_solver=a.get('sr_solver','auto'),
        sr_regularization=a.get('sr_regularization','absolute'),sr_diagonal_floor=a.get('sr_diagonal_floor',1e-6),
        sr_dual_max_rows=a.get('sr_dual_max_rows',2048),
        sr_preconditioner=a.get('sr_preconditioner','auto'),sr_precondition_rank=a.get('sr_precondition_rank',64),
        wavefunction_radius=a.get('wavefunction_radius',.1),validation_fraction=a.get('validation_fraction',.25),
        validation_sigma=a.get('validation_sigma',0.),
        steps_completed=len(history),training_seconds=training_seconds,training_cpu_seconds=training_cpu_seconds,
        resumed_from_step=start_step,resumed_from_legacy_checkpoint=legacy,training_this_invocation_seconds=invocation_seconds,
        training_baseline_rss_mib=baseline/2**20,training_peak_rss_mib=max(previous_peak,memory.peak)/2**20,
        training_peak_rss_increase_mib=max(0,max(previous_peak,memory.peak)-baseline)/2**20,
        process_highwater_after_training_mib=training_highwater,
        final_evaluation_peak_rss_mib=eval_memory.peak/2**20,
        final_evaluation_seconds=time.perf_counter()-t0,
        E=final.energy,E_per_site=final.energy/g.Ns,variance=final.variance,
        E_error=final.error,final_evaluation=final_source,
        E_initial=None if initial is None else initial.energy,
        peak_jacobian_mib=max((r['jacobian_bytes'] for r in history),default=0)/2**20,
        peak_derivative_output_block_mib=max((r['derivative_block_bytes'] for r in history),default=0)/2**20,
        peak_bfgs_history_mib=max((r.get('bfgs_history_bytes',0) for r in history),default=0)/2**20,
        sampling_local_seconds=sum(r['sampling_local_seconds'] for r in history),
        gradient_seconds=sum(r['gradient_seconds'] for r in history),
        direction_seconds=sum(r['direction_seconds'] for r in history),
        line_search_seconds=sum(r['line_search_seconds'] for r in history),
        accepted_steps=sum(r['accepted'] for r in history),
        cg_retried_steps=sum(bool(r.get('cg_retried',False)) for r in history),
        max_cg_relative_residual=max((r.get('cg_relative_residual') or 0. for r in history),default=0.),
        sr_regularized_steps=sum((r.get('sr_regularization_retries') or 0)>0 for r in history),
        max_sr_relative_shift=max((r.get('sr_relative_shift') or 0. for r in history),default=0.),
        source_sha256=hashes,
        notes=['RSS is sampled every 10ms and includes NumPy/SciPy/runtime memory.',
               'Peak derivative output block excludes internal matrix-multiplication workspaces.',
               'BFGS depth is a restart period; no dense inverse Hessian is stored.',
               'MC BFGS uses streaming per-block wavefunction tangent limits and held-out whole-chain checks.',
               'Importance-weight ESS does not measure Markov-chain autocorrelation or guarantee unbiased reweighting.',
               'Exact evaluation and ED memory are excluded from MC training RSS.',
               'best_training_params may be biased by MC selection; reported energy is the last iterate.',
               'Legacy checkpoints recover parameters/trace, but not old RNG/chains, CPU time, or full RSS peak.'])
    if a.get('reference'):
        z = np.load(Path(a['reference'])/'reference.npz')
        e0 = float(z['eigenvalues'][0])
        gs = z['eigenvectors'][:,abs(z['eigenvalues']-e0)<1e-8]
        summary.update(E_ED=e0,E_minus_ED=final.energy-e0,
                       E_minus_ED_per_site=(final.energy-e0)/g.Ns,
                       fidelity_resolved_ground_subspace=float(np.sum(abs(gs.conj().T@final.psi)**2)),
                       ed_ground_manifold_may_be_truncated=bool(len(gs.T)==len(z['eigenvalues'])))
    if a.get('schedule') == 'four-stage-decay':
        summary.update(lr_decay_parts=a['lr_decay_parts'],lr_decay_factor=a['lr_decay_factor'],
                       lr_decay_stage_indices=[2,3])
    if a.get('geometry') == 'periodic72':
        summary.update(pair_total_supercell_momentum=[0.,0.],
            momentum_constraint='Invariant pair F and covariant Jastrow/backflow select zero total 72-cell momentum; '
                                'this does not include every translation-eigenstate Slater determinant.')
    if a.get('schedule') == 'slater-pf-decay':
        summary.update(workflow_stage=a['workflow_stage'],trial_kind=a.get('trial_kind','full'),
            workflow_L1=a.get('slater_L1'),workflow_L2=a.get('slater_L2'),
            lr_decay_parts=a['lr_decay_parts'],lr_decay_factor=a['lr_decay_factor'],
            refine_decay_parts=a['refine_decay_parts'],refine_decay_factor=a.get('refine_decay_factor'),
            initialization_source=a.get('initialization_source'))
    if a.get('trial_kind')=='slater72':
        summary.update(spatial_constraints='72-site Bloch Slater; fixed occupations per k during pretraining',
            variational_cell_sites=72,slater_occupations=a['slater_occupations'],
            slater_total_k_indices=a.get('slater_total_k_indices'))
    if a.get('trial_kind') == 'fullpf_only' and final.psi is None:
        from fullpf_stats import energy_diagnostics
        summary.update(energy_diagnostics(final.local, a['chains']))
        summary.update(training_rng_seed=stream+1009,evaluation_rng_seed=stream+99173,
                       observables_rng_seed=stream+200003,mc_seed=a.get('mc_seed'))
        if 'energy_chain_error' in summary:
            summary['E_per_site_chain_error'] = summary['energy_chain_error']/g.Ns
        summary.update(global_probability=trial.global_probability,balanced_probability=trial.balanced_probability,
                       global_filter=trial.global_filter,local_filter=trial.local_filter,
                       final_sampling_seconds=final_sampling_seconds, final_acceptance=final_acceptance,
                       final_sampler=final_sampler.last_kernel_stats)
    summary.update(order_summary)
    if 'sc_m2_cv' in order_summary:
        print(f'[pair] Q=({summary["sc_q1"]:.5g},{summary["sc_q2"]:.5g}) '
              f'held-out lambda/Ncell={summary["sc_m2_cv"]:.6g} +/- {summary["sc_m2_cv_error"]:.3g}, '
              f'far={summary["sc_far_cv"]} +/- {summary["sc_far_cv_error"]}, '
              'finite size only', flush=True)
    write_json(out/'summary.json',summary)


def prepare_reference(a, V, path):
    from core import FixedHamiltonian
    g,nf = geometry(a)
    dimension = comb(g.Ns,nf)
    if dimension > a['max_exact_states']:
        raise ValueError(f'ED dimension {dimension} exceeds --max-exact-states')
    path.mkdir(parents=True,exist_ok=True)
    start = time.perf_counter()
    h = FixedHamiltonian(g,nf,V,method='sparse')
    build = time.perf_counter()-start
    rng = np.random.default_rng(a['rng_seed'])
    k = min(a['ed_eigenpairs'],dimension-2)
    values,vectors = eigsh(h.operator,k=k,which='SA',tol=1e-10,v0=rng.normal(size=dimension))
    order = np.argsort(values); values,vectors = values[order],vectors[:,order]
    residual = np.linalg.norm(h.operator@vectors-vectors*values,axis=0)
    np.savez_compressed(path/'reference.npz',states=h.states,eigenvalues=values,eigenvectors=vectors)
    save_npz(path/'hamiltonian.npz',h.operator)
    write_json(path/'summary.json',dict(E_ED=float(values[0]),dimension=dimension,
        Ns=g.Ns,Nf=nf,V=V,build_seconds=build,total_seconds=time.perf_counter()-start,
        eigenvalues=values,eigenpair_residuals=residual))
    print(f'[ED] Ns={g.Ns}, Nf={nf}, dim={dimension}, E0={values[0]:.10f}, '
          f't={time.perf_counter()-start:.2f}s',flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--L1',type=int,default=2,help='Number of six-site primitive cells along a1')
    p.add_argument('--L2',type=int,default=2,help='Number of six-site primitive cells along a2')
    p.add_argument('--geometry',choices=['primitive','ring3','periodic72','fullpf72'],default='primitive',
                   help='primitive: Ns=6*L1*L2; ring3: Ns=18*L1*L2; periodic72: encoded translations; fullpf72: Ns=72*L1*L2, unrestricted Pf')
    p.add_argument('--measure-orders',action='store_true',help='Final spatial maps and equal-time correlations')
    p.add_argument('--pair-samples',type=int,default=128,help='Final-chain samples for separated s/d+id pair correlators; 0 disables')
    p.add_argument('--pair-origins',type=int,default=4,help='Number of spatially distinct far-pair origins')
    p.add_argument('--filling',default='1/4'); p.add_argument('--nf',type=int)
    p.add_argument('--t',type=float,default=1.); p.add_argument('--t1',type=float,default=-.5)
    p.add_argument('--t2',type=float,default=.5)
    p.add_argument('--V-values',type=float,nargs='+',default=None)
    p.add_argument('--V-min',type=float); p.add_argument('--V-max',type=float)
    p.add_argument('--V-step',type=float)
    p.add_argument('--direction',choices=['up','down'],default='up')
    p.add_argument('--scan-mode',choices=['independent','continuation'],default='independent',
                   help='continuation: each branch starts from its previous V final state')
    p.set_defaults(default_v_range=None)
    p.add_argument('--ansatz',choices=['slater','pfaffian','both'],default='both')
    p.add_argument('--optimizer',choices=['bfgs','sr','both'],default='both')
    p.add_argument('--seeds',nargs='+',default=['random'])
    p.add_argument('--seed-amplitude',type=float,default=.09)
    p.add_argument('--jitter',type=float,default=.01,help='Full-space complex initial perturbation; not a training constraint')
    p.add_argument('--backflow',choices=['none','bond'],default='bond')
    p.add_argument('--amplitude-kernel',choices=['cached','full'],default='cached',
                   help='cached: exact low-rank determinant/Pfaffian updates; full: recompute every target for verification')
    p.add_argument('--kernel-backend',choices=['auto','numpy','numba'],default='auto',
                   help='auto: strict complex128 compiled kernels if Numba is installed, otherwise NumPy')
    p.add_argument('--derivative-kernel',choices=['auto','dense'],default='auto',
                   help='auto: exact sparse full-space Pf derivatives with Numba; dense: independent reference')
    p.add_argument('--jastrow-shells',type=int,default=4)
    p.add_argument('--mode',choices=['mc','exact'],default='mc')
    p.add_argument('--ed',action='store_true',help='Solve ED and evaluate final states by exact fixed-N sum')
    p.add_argument('--max-exact-states',type=int,default=200000)
    p.add_argument('--ed-eigenpairs',type=int,default=4)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--samples',type=int,default=512,help='Training samples, not final measurement samples')
    add_schedule_arguments(p)
    p.add_argument('--eval-samples',type=int,default=4096)
    p.add_argument('--chains',type=int,default=16)
    p.add_argument('--burn',type=int,default=16); p.add_argument('--eval-burn',type=int,default=128)
    p.add_argument('--thin',type=int,default=2)
    p.add_argument('--sweep-size',type=int,help='Proposed moves per chain per sweep; default Nf. Applies to training and final MC')
    p.add_argument('--chunk-size',type=int,default=64)
    p.add_argument('--learning-rate',type=float,default=.05)
    p.add_argument('--bfgs-learning-rate',type=float)
    p.add_argument('--sr-learning-rate',type=float)
    p.add_argument('--bfgs-depth',type=int,help='Restart period; default min(L1,L2), paper gives no numerical K')
    p.add_argument('--max-step-norm',type=float,default=.5)
    p.add_argument('--max-backtracks',type=int,default=12)
    p.add_argument('--min-ess-fraction',type=float,default=.3)
    p.add_argument('--wavefunction-radius',type=float,default=.1,help='MC BFGS tangent std limit per F/Q, Jastrow and backflow block; 0 disables')
    p.add_argument('--validation-fraction',type=float,default=.25,help='Fraction of whole MC chains held out of BFGS gradients; 0 disables')
    p.add_argument('--validation-sigma',type=float,default=0.,help='Allowed held-out energy increase in paired standard errors; default requires nonincrease')
    p.add_argument('--sr-shift',type=float,default=.05)
    p.add_argument('--sr-regularization',choices=['absolute','diagonal'],default='absolute',
                   help='absolute: legacy shift I; diagonal: optional scale-aware shift diag(S) with a positive floor')
    p.add_argument('--sr-diagonal-floor',type=float,default=1e-6,
                   help='For diagonal SR: minimum damping diagonal as a fraction of max diag(S)')
    p.add_argument('--sr-solver',choices=['auto','cg','woodbury'],default='auto',help='auto: sample-space Woodbury for small MC pools and large P; parameter CG otherwise')
    p.add_argument('--sr-dual-max-rows',type=int,default=2048,help='Auto Woodbury limit on stacked real/imaginary sample rows (2 x samples)')
    p.add_argument('--sr-preconditioner',choices=['auto','diagonal','sample-lowrank'],default='auto',
        help='auto: preconditioned sample CG for large pools when applicable; diagonal: legacy parameter CG')
    p.add_argument('--sr-precondition-rank',type=int,default=64,help='Column-block rank of the sample-CG preconditioner; SR matrix and tolerance stay exact')
    p.add_argument('--cg-tol',type=float,default=1e-6); p.add_argument('--cg-maxiter',type=int,default=100)
    p.add_argument('--max-jacobian-mib',type=float,default=4096)
    p.add_argument('--time-budget',type=float,help='Training wall-time limit per run; checked between complete steps')
    p.add_argument('--progress-interval',type=float,default=30.,help='Seconds between progress messages within sampling/energy/gradient; 0 disables periodic messages')
    p.add_argument('--log-level',choices=['compact','verbose'],default='compact',
        help='compact: one energy/error line per iteration, stage changes and warnings; verbose: include kernel/line-search progress')
    p.add_argument('--rng-seed',type=int,default=2026)
    p.add_argument('--output',type=Path,default=Path('results/unrestricted_2x2'))
    p.add_argument('--resume',action='store_true',help='Load saved settings, skip completed runs, and continue checkpoints')
    p.add_argument('--worker-config',type=Path,help=argparse.SUPPRESS)
    return p


def resolve_arguments(argv=None):
    """--resume --output DIR inherits omitted arguments from that run."""
    argv = sys.argv[1:] if argv is None else argv
    p = parser()
    args = vars(p.parse_args(argv))
    options = {flag:action.dest for action in p._actions for flag in action.option_strings}
    explicit = {options[token.split('=',1)[0]] for token in argv if token.split('=',1)[0] in options}
    staged = set(SCHEDULE_DEFAULTS)-{'schedule'}
    if not args['resume'] and 'schedule' not in explicit:
        if explicit & FOUR_STAGE_KEYS:
            args['schedule'] = 'four-stage'
        elif explicit & staged:
            args['schedule'] = 'three-stage'
        elif explicit & {'steps','samples'}:
            args['schedule'] = 'constant'
    if args['output'] is None:
        label = args.get('output_label') or ('periodic72' if args['geometry']=='periodic72' else 'unrestricted_ring3')
        args['output'] = Path(f'results/{label}_{args["L1"]}x{args["L2"]}')/args['scan_mode']/args['direction']
    if args['resume'] and args['worker_config'] is None:
        settings_path = args['output'].resolve()/'settings.json'
        if not settings_path.exists():
            raise FileNotFoundError(f'Cannot resume: {settings_path} does not exist')
        saved = json.loads(settings_path.read_text())
        if saved.get('trial_kind') == 'fullpf_only':
            saved.setdefault('pf_engine', 'legacy')
            saved.setdefault('compact_sr', False)
            saved.setdefault('pair_basis','off')
        # Runs created before directional scans were independent at every V.
        saved.setdefault('scan_mode','independent')
        saved.setdefault('direction','up')
        saved.setdefault('schedule','constant')
        args.update({key:value for key,value in saved.items() if key not in explicit})
        if explicit & {'V_min','V_max','V_step'} and 'V_values' not in explicit:
            args['V_values'] = None
        args['output'] = Path(args['output'])
        args['resume'] = True
    if args['geometry']=='periodic72' or args.get('trial_kind')=='fullpf_only':
        from periodic72_ansatz import seed_candidates
        presets = args.get('preset_seeds',args['seeds']) if args['resume'] and 'seeds' not in explicit else args['seeds']
        args['preset_seeds'] = presets
        candidates = seed_candidates(presets,args.get('random_seeds',0))
        args['seed_candidates'] = candidates
        index = args.get('seed_index')
        if index is not None:
            if not 0 <= index < len(candidates):
                raise ValueError(f'--seed-index must be 0..{len(candidates)-1}')
            args['seeds'] = [candidates[index]]
        else:
            args['seeds'] = candidates
    return args


def check_resume_settings(saved, settings):
    # Solver controls may change to recover a failed solve; the physical
    # system, ansatz, initialization and sampling distribution stay fixed.
    mutable = {'output','steps','anchor_iter','cont_iter','time_budget','cg_tol','cg_maxiter','sr_shift','sr_solver','sr_dual_max_rows','max_jacobian_mib','default_v_range','progress_interval','amplitude_kernel','max_backtracks','max_step_norm','min_ess_fraction','wavefunction_radius','validation_fraction','validation_sigma'}
    mutable.update({'kernel_backend','pf_threads','sr_blas_threads','sr_scratch_dir','packed_sr','packed_layout','packed_sr_min_samples'})
    mutable.add('derivative_kernel')
    mutable.update({'sr_regularization','sr_diagonal_floor'})
    mutable.add('log_level')
    mutable.update({'sr_preconditioner','sr_precondition_rank'})
    mutable.update(k for k in SCHEDULE_DEFAULTS if '_shift' in k)
    if settings.get('geometry')=='periodic72' or settings.get('trial_kind')=='fullpf_only':
        # Adding other branches does not change this branch's selected seed.
        mutable.update({'random_seeds','seed_candidates','seed_index'})
    defaults = dict(SCHEDULE_DEFAULTS,log_level='compact',sr_preconditioner='auto',sr_precondition_rank=64,
                    sr_regularization='absolute',sr_diagonal_floor=1e-6,
                    geometry='primitive',measure_orders=False,pair_samples=128,pair_origins=4,
                    scan_mode='independent',direction='up',V_min=None,V_max=None,V_step=None,sweep_size=None)
    if settings.get('trial_kind')=='fullpf_only':
        defaults.update(mc_seed=None,global_probability=.05,global_filter=False,local_filter=False,balanced_probability=0.,shell_sector='auto',shell_index=0,pair_window=.15,
                        pair_background='normal',packed_sr=False,
                        pf_engine='legacy',compact_sr=False,pair_basis='off')
    saved = dict(defaults,**saved)
    settings = dict(defaults,**settings)
    changed = [key for key,value in saved.items() if key not in mutable and settings.get(key)!=value]
    if changed:
        raise ValueError(f'Resume changes incompatible settings: {", ".join(changed)}; use a new output directory')


def build_v_values(a):
    """Inclusive Decimal grid, or explicit values, ordered for the scan."""
    limits = [a.get(k) for k in ('V_min','V_max','V_step')]
    if a.get('V_values') is not None:
        if any(v is not None for v in limits):
            raise ValueError('Use --V-values OR --V-min/--V-max/--V-step')
        values = list(a['V_values'])
    else:
        if any(v is not None for v in limits):
            if any(v is None for v in limits):
                raise ValueError('Provide all of --V-min/--V-max/--V-step')
        elif a.get('default_v_range'):
            limits = a['default_v_range']
        else:
            return [1.5]
        if not np.all(np.isfinite(limits)):
            raise ValueError('V range must be finite')
        lo,hi,step = map(lambda x:Decimal(str(x)),limits)
        if step <= 0 or hi < lo:
            raise ValueError('Require V-step > 0 and V-max >= V-min')
        n = int((hi-lo)//step)
        if n > 100000:
            raise ValueError('V grid exceeds 100001 points')
        values = [float(lo+i*step) for i in range(n+1)]
        if Decimal(str(values[-1])) < hi:
            values.append(float(hi))
    if not values or not np.all(np.isfinite(values)):
        raise ValueError('V values must be nonempty and finite')
    values = sorted(set(values),reverse=a.get('direction','up')=='down')
    tags = [f'{v:g}' for v in values]
    if len(tags) != len(set(tags)):
        raise ValueError('V values are too close for the result directory tags')
    return values


def continuation_source(previous):
    path = Path(previous['run_dir'])/'final_params.npz'
    with np.load(path,allow_pickle=False) as z:
        digest = hashlib.sha256(z['theta'].tobytes()).hexdigest()
    if previous.get('final_parameter_sha256',digest) != digest:
        raise ValueError(f'Previous V parameters changed: {path}')
    return dict(warm_start=str(path),warm_start_V=previous['V'],warm_start_parameter_sha256=digest)


def make_plots(out, summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,3,figsize=(14,4))
    for row in summaries:
        path = Path(row['run_dir'])
        with (path/'history.csv').open() as f:
            trace = list(csv.DictReader(f))
        label = f"{row['ansatz']}/{row['optimizer']}/{row['seed']}/V={row['V']:g}"
        x = [float(r['elapsed_seconds']) for r in trace]
        y = [(float(r['E'])-row.get('E_ED',0))/row['Ns'] for r in trace]
        axes[0].plot(x,y,label=label)
        axes[0].scatter([row['training_seconds']],
            [(row['E']-row.get('E_ED',0))/row['Ns']],marker='x')
    labels = [f"{r['ansatz']}\n{r['optimizer']}\n{r['seed']}\nV={r['V']:g}" for r in summaries]
    axes[0].set(xlabel='Training time (s)',ylabel='(E - ED) / site' if all('E_ED' in r for r in summaries) else 'E / site')
    axes[0].legend(fontsize=6)
    axes[1].bar(range(len(summaries)),[r['training_peak_rss_mib'] for r in summaries])
    axes[1].set(ylabel='Sampled training peak RSS (MiB)',xticks=range(len(labels)),xticklabels=labels)
    axes[2].bar(range(len(summaries)),[r['variance']/r['Ns'] for r in summaries])
    axes[2].set(ylabel='Final variance / site',xticks=range(len(labels)),xticklabels=labels)
    for ax in axes:
        ax.grid(alpha=.2,axis='y')
    fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=160); plt.close(fig)


def worker_exit_description(code):
    if code<0:
        try:
            return signal.Signals(-code).name
        except ValueError:
            return f'signal {-code}'
    return f'exit status {code}'


def main(result_name='comparison', point_callback=None, preflight=None):
    a = resolve_arguments()
    if a['worker_config']:
        worker(json.loads(a['worker_config'].read_text())); return
    a['V_values'] = build_v_values(a)
    for key in ('V_min','V_max','V_step'):
        a[key] = None
    g,nf = geometry(a)
    if preflight is not None:
        preflight(g,a)
    if a['bfgs_depth'] is None:
        scale = 2 if a['geometry']=='fullpf72' else 1
        a['bfgs_depth'] = scale*min(a['L1'],a['L2'])
    for key in ('steps','samples','eval_samples','chains','chunk_size','bfgs_depth','cg_maxiter','thin','max_exact_states','ed_eigenpairs','sr_dual_max_rows','sr_precondition_rank'):
        if a[key] < 1:
            raise ValueError(f'--{key.replace("_","-")} must be positive')
    validate_schedule(a)
    if not np.isfinite(a['sr_diagonal_floor']) or not 0 < a['sr_diagonal_floor'] <= 1:
        raise ValueError('--sr-diagonal-floor must be finite and in (0,1]')
    if not np.isfinite(a['progress_interval']) or a['progress_interval'] < 0:
        raise ValueError('--progress-interval must be finite and nonnegative')
    if a['sweep_size'] is not None and a['sweep_size'] < 1:
        raise ValueError('--sweep-size must be positive')
    if min(a['burn'],a['eval_burn'],a['max_backtracks']) < 0:
        raise ValueError('burn and backtracks must be nonnegative')
    if not (np.isfinite(a['wavefunction_radius']) and a['wavefunction_radius']>=0
            and np.isfinite(a['validation_fraction']) and 0<=a['validation_fraction']<1
            and np.isfinite(a['validation_sigma']) and a['validation_sigma']>=0):
        raise ValueError('Require radius>=0, 0<=validation-fraction<1, validation-sigma>=0, all finite')
    if a.get('pair_basis','off') != 'off' and a['pair_samples']:
        if a['chains'] < 4 or a['pair_samples'] < a['chains'] or a.get('sc_origins',1) < 1:
            raise ValueError('All-Q pairs require chains>=4, pair-samples>=chains and sc-origins>=1')
        from fullpf_order import layout
        layout(g, a['pair_basis'])
    if a['pair_samples'] < 0 or a['pair_origins'] < 1:
        raise ValueError('Require pair-samples >= 0 and pair-origins >= 1')
    if (a['schedule']=='constant' and a['samples'] % a['chains']) or a['eval_samples'] % a['chains']:
        raise ValueError('samples and eval-samples must be multiples of chains for block errors')
    if a['measure_orders'] and a['pair_samples'] and a['mode']=='mc' and not a['ed'] and a['pair_samples'] < a['chains']:
        raise ValueError('Nonzero pair-samples must be >= chains; use 0 to disable')
    if not 0 < a['min_ess_fraction'] <= 1 or a['sr_shift'] <= 0 or a['learning_rate'] <= 0 or a['max_step_norm'] <= 0:
        raise ValueError('Require positive learning rate/step bound/SR shift, and 0<min-ess-fraction<=1')
    if a['cg_tol'] <= 0 or a['max_jacobian_mib'] <= 0 or a['jitter'] < 0:
        raise ValueError('Require positive CG tolerance/memory cap and nonnegative jitter')
    for key in ('bfgs_learning_rate','sr_learning_rate','time_budget'):
        if a[key] is not None and a[key] <= 0:
            raise ValueError(f'--{key.replace("_","-")} must be positive')
    out = a['output'].resolve(); out.mkdir(parents=True,exist_ok=True)
    settings = {k:(str(v) if isinstance(v,Path) else v) for k,v in a.items() if k not in ('resume','worker_config')}
    if (out/'settings.json').exists():
        if not a['resume']:
            raise FileExistsError(f'{out} already has settings; use a new output directory or --resume')
        saved_settings = json.loads((out/'settings.json').read_text())
        check_resume_settings(saved_settings,settings)
        if (a['scan_mode']=='continuation' and training_budgets(saved_settings) != training_budgets(a)
                and any(any((out/f'V_{v:g}'.replace('.','p')).glob('**/checkpoint.npz')) for v in a['V_values'][1:])):
            raise ValueError('Changing training budgets on an existing continuation scan can invalidate downstream V states; use a new output directory')
        if saved_settings != settings:
            audit_path = out/'settings_history.json'
            audit = json.loads(audit_path.read_text()) if audit_path.exists() else []
            audit.append(dict(previous=saved_settings,current=settings))
            write_json(audit_path,audit)
    write_json(out/'settings.json',settings)
    import scipy
    if a['resume'] and (out/'runtime.json').exists():
        audit_path = out/'runtime_history.json'
        audit = json.loads(audit_path.read_text()) if audit_path.exists() else []
        audit.append(json.loads((out/'runtime.json').read_text()))
        write_json(audit_path,audit)
    write_json(out/'runtime.json',dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
        platform=platform.platform(),cpu_count=os.cpu_count(),
        thread_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
        source_sha256=source_hashes(a)))
    spatial = 'encoded 72-site translations' if a['geometry']=='periodic72' else 'no spatial constraint'
    print(f'[geometry] {a["geometry"]} {a["L1"]}x{a["L2"]}, primitive cells={g.num_cells}, Ns={g.Ns}, Nf={nf}; '
          f'{spatial}, optimizer={a["optimizer"]}, BFGS depth={a["bfgs_depth"]}',flush=True)
    print(f'[scan] {a["scan_mode"]}, direction={a["direction"]}, V={a["V_values"]}',flush=True)
    if a['geometry']=='periodic72' or a.get('trial_kind') == 'fullpf_only':
        from filling_diagnostics import noninteracting_filling_diagnostics
        if a.get('trial_kind') == 'fullpf_only':
            from fullpf_seeds import spectrum, shell_occupations
            q,e,_,_ = spectrum(g)
            _,counts = shell_occupations(q,e,nf,a.get('shell_index',0),a.get('shell_sector','auto'))
            filling = noninteracting_filling_diagnostics(g,nf,tolerance=1.e-11)
            filling['shell_occupation_counts'] = counts
            print(f'[shell] distinct bare n(k) vectors by total momentum {counts}',flush=True)
        else:
            filling = noninteracting_filling_diagnostics(g,nf)
        write_json(out/'filling_diagnostics.json',filling)
        print(f'[filling] fixed N={nf}, n={filling["filling_exact"]}; bare PBC gap={filling["noninteracting_shell_gap"]:.6g}, '
              f'open_shell={filling["open_shell"]}, below={filling["levels_below_shell"]}, '
              f'occupied/shell={filling["occupied_in_shell"]}/{filling["shell_degeneracy"]}',flush=True)
    summaries = []
    previous = {}
    for V in a['V_values']:
        tag = f'V_{V:g}'.replace('.','p')
        reference = out/tag/'ed'
        if a['ed'] or a['mode']=='exact':
            if not (reference/'summary.json').exists():
                prepare_reference(a,V,reference)
        for ansatz in (['slater','pfaffian'] if a['ansatz']=='both' else [a['ansatz']]):
            for seed in a['seeds']:
                # The worker initializes and validates once, with visible
                # progress, instead of repeating the costly setup here.
                for opt in (['bfgs','sr'] if a['optimizer']=='both' else [a['optimizer']]):
                    key = (ansatz,seed,opt)
                    warm = continuation_source(previous[key]) if a['scan_mode']=='continuation' and key in previous else {}
                    run = out/tag/ansatz/seed/opt; run.mkdir(parents=True,exist_ok=True)
                    config = dict(settings,V=V,ansatz=ansatz,optimizer=opt,seed=seed,run_dir=str(run),
                                  reference=str(reference) if reference.exists() else None,resume=a['resume'],
                                  **warm,**point_schedule(a,anchor=not bool(warm)))
                    if a['geometry']=='periodic72' or a.get('trial_kind')=='fullpf_only':
                        from periodic72_ansatz import branch_rng_seed
                        config['rng_seed'] = branch_rng_seed(a['rng_seed'],seed)
                    completed = (json.loads((run/'summary.json').read_text()).get('steps_completed',0)
                                 if (run/'summary.json').exists() else 0)
                    if not (a['resume'] and completed >= config['steps']):
                        print(f'[launch] V={V:g}, seed={seed}, {config["point_role"]}, target={config["steps"]}; {run}',flush=True)
                        write_json(run/'config.json',config)
                        # Fresh process for each run: allocator high-water marks
                        # and BFGS/SR memory measurements cannot contaminate one another.
                        with (run/'run.log').open('a' if a['resume'] else 'w') as log:
                            proc = subprocess.Popen([sys.executable,__file__,'--worker-config',str(run/'config.json')],
                                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                            for line in proc.stdout:
                                print(line,end='',flush=True); log.write(line); log.flush()
                            code = proc.wait()
                            if code:
                                message = f'{ansatz}/{seed}/{opt} failed ({worker_exit_description(code)})'
                                if (run/'checkpoint.npz').exists():
                                    message += '. A checkpoint is available for --resume'
                                print(f'[worker] {message}',file=log,flush=True)
                                raise RuntimeError(f'{message}. See {run}/run.log')
                    row = json.loads((run/'summary.json').read_text()); row['run_dir'] = str(run)
                    partners = [r for r in summaries if r['V']==V and r['ansatz']==ansatz and r['seed']==seed]
                    if warm and row['initial_parameter_sha256'] != warm['warm_start_parameter_sha256']:
                        raise ValueError('Saved continuation point does not match its preceding V; use a new output directory')
                    if not warm and partners and partners[0]['initial_parameter_sha256'] != row['initial_parameter_sha256']:
                        raise AssertionError('Optimizer comparison did not start from identical parameters')
                    summaries.append(row)
                    if a['geometry']=='periodic72':
                        total = len(a['V_values'])*len(a['seeds'])*(2 if a['optimizer']=='both' else 1)
                        fraction = len(summaries)/total
                        filled = int(24*fraction)
                        print('[scan progress] ['+'#'*filled+'-'*(24-filled)+f'] {100*fraction:.1f}% ({len(summaries)}/{total} branch-points)',flush=True)
                    write_csv(out/f'{result_name}.csv',[{k:v for k,v in r.items() if k!='notes'} for r in summaries])
                    previous[key] = row
                    if point_callback is not None and row['steps_completed'] >= config['steps']:
                        # Never substitute the projected parameters into the next raw V warm start.
                        point_callback(run,row,a)
                    if a['scan_mode']=='continuation' and row['steps_completed'] < config['steps']:
                        print(f'[paused] V={V:g}, {seed}/{opt}: incomplete training; resume this output before advancing V',flush=True)
                        return
    if result_name == 'comparison':
        make_plots(out,summaries)
    else:
        from unrestricted_observables import plot_scan
        plot_scan(out,summaries)
    print(f'[done] {out}/{result_name}.csv',flush=True)


if __name__ == '__main__':
    main()
