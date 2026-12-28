#!/usr/bin/env python3
"""Full real-space number-projected Pfaffian V scan (no supercell translations).

In the default geometry L1 and L2 count 72-site cells. 2x2 gives 288 sites.
Use --geometry primitive --L1 6 --L2 6 for a 216-site physical torus.
Neither geometry constrains the full physical-site pairing matrix.
Each branch starts directly as a Pfaffian, then continues its Pf parameters in V.
"""
import argparse
import sys

import run_unrestricted_vmc as runner
from periodic72_ansatz import seed_candidates
from periodic72_decay_schedule import DECAY_DEFAULTS, SCHEDULE

BASE_PARSER = runner.parser
BASE_RESOLVE = runner.resolve_arguments

PRESETS = ['normal','sd','isd','ps_co_even','ps_co_odd','lc_same',
           'lc_opposite','sdw','pf_s','pf_dplus','pf_dxy','pf_dx2y2']


def production_parser():
    p = BASE_PARSER()
    p.description = __doc__
    p.add_argument('--pair-basis', choices=['ab','extended','off'], default='ab',
                   help='All-Q number-conserving bond-pair diagnostic and n(k)')
    p.add_argument('--sc-origins', type=int, default=1, help='Uniform origins per sample, all displacements')
    p.add_argument('--legacy-pairs', action=argparse.BooleanOptionalAction, default=True,
                   help='Also measure historical far s/d/f projections')
    p.add_argument('--compact-sr', action=argparse.BooleanOptionalAction, default=True,
                   help='Store each holomorphic derivative once in MC SR')
    p.add_argument('--packed-sr',action='store_true',
                   help='Keep only active-site F derivatives in compact MC SR (CG only)')
    p.add_argument('--packed-layout',choices=('active','inverse'),default='active',
                   help='Stored F derivatives or an exact factorization from each sampled inverse')
    p.add_argument('--packed-sr-min-samples',type=int,default=1,
                   help='With --packed-sr, keep smaller pools on the regular compact solver')
    p.add_argument('--sr-scratch-dir', help='Optional local scratch directory for a mapped compact SR matrix')
    p.add_argument('--pf-engine', choices=['legacy', 'fused'], default='fused',
                   help='Fused Numba Markov chains and hopping. NumPy or full amplitudes use legacy.')
    p.add_argument('--global-probability', type=float, default=.05,
                   help='Fraction of uniform whole-configuration proposals, in (0,1)')
    p.add_argument('--local-filter',action='store_true',
                   help='Two-stage Jastrow acceptance on local proposals')
    p.add_argument('--global-filter',action='store_true',
                   help='Two-stage Jastrow acceptance on uniform global proposals')
    p.add_argument('--balanced-probability', type=float, default=0.,
                   help='Unconditional weight of symmetric hops preserving triangle interaction energy')
    p.add_argument('--sr-blas-threads',type=int,default=0,
                   help='BLAS threads in the SR solver only. Zero retains environment settings')
    p.add_argument('--pf-threads', type=int, default=1,
                   help='Number of independent chain and energy workers')
    p.add_argument('--random-seeds',type=int,default=20,
                   help='Additional numbered random initial Pfaffian states')
    p.add_argument('--random-kind',choices=['stratified','mixed','normal','pair'],default='stratified')
    p.add_argument('--mc-seed',type=int,help='Separate MC stream per model, occupation and phase. Leaves initialization RNG unchanged.')
    p.add_argument('--shell-sector',choices=['auto','any','gamma','k','kprime'],default='auto',
                   help='Total momentum of the common bare determinant before adding order sources')
    p.add_argument('--shell-index', type=int, default=0, help='Shared open-shell tie breaking, stratified mode')
    p.add_argument('--pair-background',default='normal',
                   choices=['normal','lc_opposite','lc_same','ps_co_even','ps_co_odd'],
                   help='Matched reference for the structured pair sources')
    p.add_argument('--pair-window', type=float, default=.15, help='Smooth two-leg filter width in energy units, 0 disables')
    p.add_argument('--random-amplitude',type=float,default=.5)
    p.add_argument('--seed-index',type=int,help='Zero-based index in --list-seeds')
    p.add_argument('--audit-seeds', type=str, metavar='JSON',
                   help='Inspect all starting shells and random families without running MC')
    p.add_argument('--list-seeds',action='store_true',help='Print branch indices and exit')
    p.add_argument('--lr-decay-parts',type=int,default=5)
    p.add_argument('--lr-decay-factor',type=float,default=.8409)
    p.set_defaults(**{k:v for k,v in DECAY_DEFAULTS.items() if k!='output_label'},
                   trial_kind='fullpf_only',geometry='fullpf72',L1=2,L2=2,
                   ansatz='pfaffian',optimizer='sr',seeds=PRESETS,
                   measure_orders=True,scan_mode='continuation',direction='down',
                   default_v_range=[1.5,3.5,.2],eval_samples=16384,
                   sr_dual_max_rows=4096,output_label='fullpf72',progress_bar=True,output=None)
    for action in p._actions:
        if action.dest=='schedule':
            action.choices=[SCHEDULE]
        elif action.dest=='ansatz':
            action.choices=['pfaffian']
        elif action.dest=='geometry':
            action.choices=['fullpf72','primitive','ring3']
        elif action.dest in ('L1','L2'):
            action.help='Number of geometry units (fullpf72=72, primitive=6, ring3=18 sites)'
    return p


def resolve_fullpf_arguments(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    if not any(arg.split('=',1)[0]=='--schedule' for arg in argv):
        argv.extend(['--schedule',SCHEDULE])
    return BASE_RESOLVE(argv)


def shell_grid(argv):
    """Enumerate a Cartesian product of occupations and matched phase starts.

    A private generator per sector keeps the shell plan independent of the
    training RNG, the requested sector order and the number of phase starts.
    An individual array task needs neither the full TSV nor an orbital matrix
    for every possible initial state.
    """
    import random
    from fullpf_seeds import spectrum,shell_occupations
    p = production_parser()
    p.add_argument('--list-shell-grid',action='store_true')
    p.add_argument('--grid-sectors',nargs='+',choices=('gamma','k','kprime','any'),required=True)
    p.add_argument('--grid-draws',type=int,default=1,help='Shells per sector, 0 selects every occupation vector')
    p.add_argument('--grid-seed',type=int,default=2026)
    p.add_argument('--grid-index',type=int)
    a = p.parse_args(argv)
    sectors = a.grid_sectors
    if a.random_kind!='stratified':
        p.error('Shell scans require stratified starts')
    if a.grid_draws<0 or len(set(sectors))!=len(sectors) or ('any' in sectors and len(sectors)>1):
        p.error('Use distinct sectors or any alone, with nonnegative draws')
    g,nf = runner.geometry(vars(a))
    q,e,_,_ = spectrum(g)
    _,available = shell_occupations(q,e,nf,0,'any')
    seeds = seed_candidates(a.seeds,a.random_seeds)
    counts = {s:min(available[s],a.grid_draws or available[s]) for s in sectors}
    total = len(seeds)*sum(counts.values())
    if not total:
        p.error(f'No requested bare shell occupations. Available counts {available}')
    print(f'Available occupations {available}. Selected per sector {counts}. '
          f'{total} tasks, array 0-{total-1}.',file=sys.stderr)
    if a.grid_index is not None and not 0<=a.grid_index<total:
        p.error(f'Array index must be between 0 and {total-1}')
    offset = 0
    for sector,count in counts.items():
        stop = offset+count*len(seeds)
        if not count:
            print(f'Skipping unavailable bare sector {sector}',file=sys.stderr)
        elif a.grid_index is None or offset<=a.grid_index<stop:
            number = available[sector]
            if count==number:
                shell_ids = range(number)
            else:
                # Floyd sampling also works when the DP count exceeds int64.
                rng = random.Random(f'fullpf:{a.grid_seed}:{sector}')
                chosen = set()
                for upper in range(number-count,number):
                    pick = rng.randrange(upper+1)
                    chosen.add(upper if pick in chosen else pick)
                shell_ids = sorted(chosen)
            tasks = range(offset,stop) if a.grid_index is None else [a.grid_index]
            for task in tasks:
                draw,i = divmod(task-offset,len(seeds))
                print(task,i,seeds[i],sector,shell_ids[draw],total,sep='\t')
        offset = stop


def main():
    if '--list-shell-grid' in sys.argv:
        return shell_grid(sys.argv[1:])
    if any(x.split('=',1)[0]=='--audit-seeds' for x in sys.argv):
        from pathlib import Path
        from periodic72_ansatz import branch_rng_seed
        from filling_diagnostics import noninteracting_filling_diagnostics
        a = production_parser().parse_args()
        if a.random_kind != 'stratified':
            raise ValueError('--audit-seeds uses the stratified initializer')
        out = Path(a.audit_seeds)
        if out.exists():
            raise FileExistsError(out)
        out.parent.mkdir(parents=True,exist_ok=True)
        g,nf = runner.geometry(vars(a))
        t = runner.make_trial(g,nf,vars(a))
        rows = []
        for i,name in enumerate(seed_candidates(a.seeds,a.random_seeds)):
            rng = branch_rng_seed(a.rng_seed,name)
            t.initialize(name,a.seed_amplitude,a.jitter,rng)
            d = t.seed_diagnostics
            rows.append(dict(index=i,rng_seed=rng,**d))
            print(i,name,d['family'],d['determinant_total_k'],d['matched_shell'])
        runner.write_json(out,dict(filling=noninteracting_filling_diagnostics(g,nf,tolerance=1.e-11),seeds=rows))
        return
    if '--list-seeds' in sys.argv:
        a=production_parser().parse_args()
        for i,name in enumerate(seed_candidates(a.seeds,a.random_seeds)):
            print(f'{i}\t{name}')
        return
    # Parse workflow controls separately so old raw settings/checkpoints remain
    # unchanged and an omitted --restore-symmetry can be inherited on resume.
    import json
    from pathlib import Path
    import run_fullpf_symmetry_stages as staged
    sp=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    sp.add_argument('--restore-symmetry',action=argparse.BooleanOptionalAction,default=None,
                    help='After completing each raw V point, train nested physical symmetry stages')
    staged.add_options(sp,'sym-')
    if '--help' in sys.argv or '-h' in sys.argv:
        production_parser().print_help()
        print('\nOptional sequential symmetry restoration:')
        sp.print_help()
        return
    sym,raw_args=sp.parse_known_args(sys.argv[1:])
    sys.argv=[sys.argv[0],*raw_args]
    flags=vars(sym)
    workflow={}
    scan_context={}
    def preflight(g,a):
        root=Path(a['output']).resolve()
        saved=root/'symmetry_workflow.json'
        old=json.loads(saved.read_text()) if saved.exists() else {}
        active=flags['restore_symmetry'] if flags['restore_symmetry'] is not None else old.get('enabled',False)
        if not active:
            return
        inherited=old.get('options',{})
        if not inherited:
            inherited=dict(threads=a.get('pf_threads',1),chains=a['chains'])
        opts=staged.resolved(flags,inherited)
        staged.plan(g,opts)  # reject incompatible TR/K or point/torus before training
        if not a.get('measure_orders',False):
            print('[symmetry] raw orders disabled; identity-state measurement will provide the baseline',flush=True)
        if saved.exists() and old.get('options',{}).get('tag')==opts['tag']:
            keys=set(opts)-{'x_order','y_order','auto_scan','scan_root'}
            if any(old['options'].get(k,staged.DEFAULTS.get(k))!=opts[k] for k in keys):
                raise ValueError('Saved staged workflow options changed; use a new --sym-tag')
        workflow.update(opts)
        scan_context['root']=root
        # Store in the raw scan root, not the immutable raw training settings.
        root.mkdir(parents=True,exist_ok=True)
        runner.write_json(saved,dict(enabled=True,options=opts))
    def after_point(run,row,a):
        if workflow:
            suffix='' if workflow['tag']=='default' else '_'+workflow['tag']
            staged.run_workflow(run,run/('symmetry_stages'+suffix),workflow)
    runner.parser=production_parser
    runner.resolve_arguments=resolve_fullpf_arguments
    runner.main(result_name='fullpf_branch_scan',point_callback=after_point,preflight=preflight)
    # Analyze once per completed/paused seed scan, not after every V point.
    if workflow:
        staged.scan(Path(workflow.get('scan_root') or scan_context['root']),workflow)


if __name__=='__main__':
    main()
