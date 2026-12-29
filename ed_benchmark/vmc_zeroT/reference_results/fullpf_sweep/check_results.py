"""Verify the archived VAP starts and comparisons, without rerunning MC.

Run with PYTHONPATH=. from vmc_zeroT. Prints ratios of sums, never a
mean of per-step ratios. Timing fluctuations alone do not fail a check.
"""
import csv
import json
from pathlib import Path
import numpy as np
from run_fullpf_vap import read_start

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent/'fullpf_speed'


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def compare(title,records,key):
    old,new = (sum(float(r[side+'_'+key]) for r in records) for side in ('old','new'))
    if not (0 < old < np.inf and 0 < new < np.inf):
        raise ValueError('Missing or invalid timing')
    print(f'{title:32} {old:9.3f} -> {new:9.3f} s  {old/new:.3f}x')


def match(records):
    for r in records:
        for key,value in r.items():
            if key.startswith('max_abs_') and not 0 <= float(value) <= 1.e-10:
                raise ValueError(f'Check {key} in {r}')
        if 'new_E_per_site' in r:
            np.testing.assert_allclose(float(r['new_E_per_site']),float(r['old_E_per_site']),
                                       rtol=0,atol=1.e-10)


def check(ns,nf,name,source,nsteps):
    root = HERE/name
    trial,_,cfg,sha = read_start(root,1)
    previous = read_start(FIXTURES/source,1)[-1]
    summary = json.loads((root/'summary.json').read_text())
    trace = rows(root/'trace.csv')
    assert (trial.g.Ns,trial.nf)==(ns,nf)
    assert cfg['source_theta_sha256']==summary['initial_parameter_sha256']==previous
    assert summary['final_parameter_sha256']==sha
    assert summary['steps_completed']==cfg['vap']['steps']==nsteps
    assert [int(r['step']) for r in trace]==list(range(1,nsteps+1))
    assert sum(r['accepted']=='True' for r in trace)==summary['updates']
    assert all(r['full_sum']=='True' for r in trace)
    assert summary['samples']==4096 and summary['energy_method']=='complete'
    assert not summary['restricted_periodic72']
    sectors = rows(HERE/f'orbit{ns}.csv')
    assert all(r['source_sha256']==sha for r in sectors)
    assert len(sectors)==summary['computed_projection_images']==ns//6
    np.testing.assert_allclose(sum(float(r['weight']) for r in sectors),1.,rtol=0,atol=1.e-10)
    print(ns,'sites,',nf,'particles,',nsteps,'steps, E/N',summary['E_per_site'],
          '+/-',summary['chain_error_per_site'])

    for path,count,key in [('walk',1,'cpu_s'),('observables',2,'total_cpu_s'),('spin',3,'cpu_s')]:
        group = [r for r in rows(HERE/(path+'.csv')) if int(r['Ns'])==ns]
        assert len(group)==count
        match(group)
        compare(f'{ns} {path} CPU',group,key)
    for p in (0,6):
        group = [r for r in rows(HERE/'sr_v5.csv') if int(r['Ns'])==ns and int(r['probes'])==p]
        assert len(group)==9 and all(int(r['max_abs_walkers'])==0 for r in group)
        assert {(int(r['seed']),int(r['step'])) for r in group}=={
            (seed,i) for seed in (858216,858217,858218) for i in (1,2,3)}
        match(group)
        compare(f'{ns} SR probes={p} CPU',group,'total_cpu_s')

    order = HERE/f'order{ns}'
    probe,full,mode = (json.loads((order/(k+'.json')).read_text())
                       for k in ('discovery','full','fixed'))
    for result,budget in ((probe,6),(full,0)):
        assert result['source_theta_sha256']==sha
        assert result['measurement']['probes']==budget
        np.testing.assert_allclose(result['nk_sum'],nf,rtol=0,atol=1.e-9)
        unitary = result['quantum_numbers']['unitary_checks']
        assert max(unitary[k]['sampled_residual_rms'] for k in ('T1','T2'))<1.e-9
    held = mode['projections'][0]
    assert held['theta_sha256']==sha and mode['independent_remeasurements']
    assert held['sampling_seed']==full['evaluation_rng_seed']
    assert held['sampling_seed'] not in mode['discovery_seeds']
    assert mode['discovery_seeds']==[probe['evaluation_rng_seed']]
    np.testing.assert_allclose(mode['q'],[probe['sc_q1'],probe['sc_q2']])
    print(ns,'fixed long-distance vertex',held['sc_vertex_far_cv'],
          '+/-',held['sc_vertex_far_cv_error'])

    wall = rows(HERE/f'wall{ns}.csv')
    assert [int(r['step']) for r in wall]==list(range(1,7))
    assert all(r['initial_sha256']==previous and int(r['Ns'])==ns for r in wall)
    assert sum(r['first']=='old' for r in wall)==3
    match(wall)
    if ns==216:
        compare('216 unpinned CPU',wall,'cpu_seconds')
        compare('216 unpinned elapsed',wall,'total_seconds')
        pinned = rows(HERE/'wall216pin.csv')
        assert len(pinned)==len(wall)
        for pair in zip(pinned,wall):
            a,b = pair
            assert all(a[k]==b[k] for k in ('initial_sha256','step','first','seed',
                'probes','unique','samples','accepted','old_E_per_site','new_E_per_site'))
        match(pinned)
        wall = pinned
    trials = [('tri',2,1024,3,6),('fulltri',2,1024,3,0)]
    if ns==288:
        trials.append(('six',6,256,1,6))
    for label,count,samples,threads,budget in trials:
        run = rows(HERE/f'wall{ns}{label}.csv')
        assert [int(r['step']) for r in run]==list(range(1,count+1))
        assert all(int(r['Ns'])==ns and int(r['samples'])==samples and
                   int(r.get('threads',1))==threads and int(r['probes'])==budget
                   and r['initial_sha256']==previous for r in run)
        assert sum(r['first']=='old' for r in run)==count//2
        match(run)
        compare(f'{ns} {label} CPU',run,'cpu_seconds')
        compare(f'{ns} {label} elapsed',run,'total_seconds')
    compare(f'{ns} pinned CPU',wall,'cpu_seconds')
    compare(f'{ns} pinned elapsed',wall,'total_seconds')


def main():
    if not __debug__:
        raise ValueError('Run this check with Python assertions enabled')
    check(216,66,'hole48','hole_refined',48)
    check(288,104,'electron32','electron_gamma',32)
    match(rows(HERE/'roots.csv'))
    control = json.loads((HERE/'control216.json').read_text())
    for label,path in [('old','old216_trace.csv'),('new','hole48/trace.csv')]:
        series = rows(HERE/path)
        assert len(series)==48
        np.testing.assert_allclose(sum(float(r['total_seconds']) for r in series),
                                   control[label]['train_wall_seconds'])
    print('Archive checks passed')


if __name__=='__main__':
    main()
