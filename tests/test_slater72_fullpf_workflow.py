"""Bloch Slater derivatives, unrestricted conversion, workflow and resume."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ed_benchmark/vmc_zeroT'))
import run_slater72_fullpf_vscan as workflow
from hybrid_pf_schedule import DEFAULTS,point_schedule,training_phase
from slater72_pretrain import Slater72Trial,seed_slater72,convert_to_full_pf
from unrestricted_ansatz import FullSpaceTrial
from geometry import make_ring3_supercell
from supercell_ansatz import seed_bloch_blocks


def test_three_independent_budgets_and_refine_decay():
    a=vars(workflow.parser().parse_args([]))
    assert (a['slater_iter'],a['anchor_iter'],a['cont_iter'])==(160,240,220)
    assert a['pairing_jitter']==0 and a['lc_same_initialization']=='legacy18'
    assert [a['anchor_lr'+s] for s in ('','_mid','_transition','_refine')]==[.005,.003,.0015,.00075]
    assert point_schedule(a,'anchor_pf')['phase_sr_shifts']==[.05]*4
    for stage in ('slater','anchor_pf','continuation'):
        p=dict(a,**point_schedule(a,stage));bounds=[0,*p['phase_switches'],p['steps']]
        for index,parts in enumerate((1,5,5,3)):
            rows=[training_phase(p,k) for k in range(bounds[index],bounds[index+1])]
            assert sorted({r['lr_decay_index'] for r in rows})==list(range(parts))
            for offset,r in enumerate(rows):
                assert r['learning_rate']==pytest.approx(p['phase_learning_rates'][index]*.8409**r['lr_decay_index'])
                assert r['stage_bfgs_reset']==(index>0 and offset==0)
        assert training_phase(p,p['steps']-1)['lr_decay_multiplier']==pytest.approx(.8409**2)
    separate=dict(a,refine_decay_factor=.5)
    p=dict(separate,**point_schedule(separate,'anchor_pf'))
    assert training_phase(p,p['steps']-1)['lr_decay_multiplier']==.25
    for update in (dict(slater_switch2=61),dict(anchor_switch3=239),dict(cont_iter=180),
                   dict(refine_decay_factor=0),dict(lr_decay_parts=0)):
        with pytest.raises(ValueError):
            for stage in ('slater','anchor_pf','continuation'):point_schedule(dict(a,**update),stage)


def test_bloch_slater_derivatives_and_nonzero_momentum():
    g=make_ring3_supercell(4,2,t1=-.5,t2=.5)
    q,counts,diag=seed_slater72(g,6,2,1,'random_0001',rng_seed=17)
    assert diag['total_k_indices']==[1,0] and sum(counts)==6
    t=Slater72Trial(g,6,2,1,counts,backflow=True,kernel_backend='numpy')
    rng=np.random.default_rng(11)
    v=rng.normal(size=t.nj)*.02;eta=(rng.normal(size=t.nb)+1j*rng.normal(size=t.nb))*.01
    theta=t.pack(q,v,eta);matrix,v2,e2=t.unpack(theta)
    np.testing.assert_allclose(t.pack(matrix,v2,e2),theta,atol=1e-14)
    occ=np.array([np.sort(rng.choice(g.Ns,6,False)) for _ in range(4)])
    o=t.logderivatives(occ,theta);direction=rng.normal(size=t.nparam);direction/=np.linalg.norm(direction)
    eps=1e-6
    numeric=(t.logpsi(occ,theta+eps*direction)-t.logpsi(occ,theta-eps*direction))/(2*eps)
    np.testing.assert_allclose(o@direction,numeric,rtol=3e-6,atol=3e-6)
    full=FullSpaceTrial(g,6,'slater',backflow=True,kernel_backend='numpy')
    np.testing.assert_allclose(np.exp(t.logpsi(occ,theta)-full.logpsi(occ,full.pack(matrix,v,eta))),1,atol=1e-11)
    p=g.translate((2,-2));rotation=matrix.conj().T@matrix[p]
    np.testing.assert_allclose(matrix[p],matrix@rotation,atol=1e-13)
    np.testing.assert_allclose(np.linalg.det(rotation),-1,atol=1e-12)


def test_random_seeds_balanced_over_all_four_momenta_and_reproducible():
    g=make_ring3_supercell(4,4,t1=-.5,t2=.5)
    targets=[]
    for index in range(4):
        name=f'random_{index:04d}'
        q,counts,d=seed_slater72(g,8,2,2,name,rng_seed=23+index)
        targets.append(tuple(d['total_k_indices']))
        assert sum(counts)==8
        again,c2,d2=seed_slater72(g,8,2,2,name,rng_seed=23+index)
        np.testing.assert_array_equal(q,again)
        assert counts==c2 and d==d2
    assert len(set(targets))==4


@pytest.mark.parametrize('l1,l2',[(1,1),(2,1),(2,2)])
def test_lc_same_exact_legacy18_seed_and_shell_occupations(l1,l2):
    g=make_ring3_supercell(2*l1,2*l2,t1=-.5,t2=.5);nf=g.Ns//4
    old=seed_bloch_blocks(g,nf,2*l1,2*l2,'lc_same',.09)
    # Even a nonzero requested jitter must not alter the compatibility seed.
    q,counts,d=seed_slater72(g,nf,l1,l2,'lc_same',.09,.9,rng_seed=51)
    np.testing.assert_allclose(q@q.conj().T,old['Q0_full']@old['Q0_full'].conj().T,atol=1e-13)
    assert d['legacy18_occupations_per_k']==old['occupations_per_k'].tolist()
    assert d['lc_same_initialization']=='legacy18' and d['applied_jitter']==0
    assert d['legacy18_fold_error']<1e-12
    folded=np.mod(2*old['total_supercell_momentum'],1)
    folded[np.isclose(folded,1,atol=1e-10)]=0
    np.testing.assert_allclose(d['total_k_reciprocal_fractions'],folded,atol=1e-12)
    trial=Slater72Trial(g,nf,l1,l2,counts,backflow=True,kernel_backend='numpy')
    np.testing.assert_allclose(trial.unpack(trial.pack(q))[0],q,atol=1e-13)
    previous,c2,d2=seed_slater72(g,nf,l1,l2,'lc_same',.09,.01,rng_seed=51,lc_same_initialization='bloch72')
    assert previous.shape==q.shape and sum(c2)==nf and d2['lc_same_initialization']=='bloch72'


def test_exact_slater_pf_start_can_follow_a_pairing_gradient():
    from unrestricted_ansatz import ExactProblem,energy_gradient
    g=make_ring3_supercell(1,1,t1=-.5,t2=.5);nf=4
    source=FullSpaceTrial(g,nf,'slater',backflow=False,kernel_backend='numpy')
    rng=np.random.default_rng(67)
    q=np.linalg.qr(rng.normal(size=(g.Ns,nf))+1j*rng.normal(size=(g.Ns,nf)))[0]
    theta=source.pack(q)
    target=FullSpaceTrial(g,nf,'pfaffian',backflow=False,kernel_backend='numpy')
    exact,start,audit=convert_to_full_pf(source,theta,target)
    np.testing.assert_array_equal(start,exact)
    assert audit['relative_pairing_norm']==0
    problem=ExactProblem(g,nf,3.5)
    initial=problem.evaluate(target,start)
    np.testing.assert_allclose(initial.energy,problem.evaluate(source,theta).energy,atol=1e-11)
    grad,_,_=energy_gradient(target,start,initial,64)
    projector=np.eye(g.Ns)-q@q.conj().T
    pair=rng.normal(size=(g.Ns,g.Ns))+1j*rng.normal(size=(g.Ns,g.Ns));pair-=pair.T.copy()
    pair=projector@pair@projector.T;pair=.5*(pair-pair.T);pair/=np.linalg.norm(pair)
    direction=target.pack(pair)
    force=grad@direction
    assert abs(force)>1e-6
    eps=1e-5
    plus=problem.evaluate(target,start+eps*direction).energy
    minus=problem.evaluate(target,start-eps*direction).energy
    np.testing.assert_allclose((plus-minus)/(2*eps),force,rtol=1e-5,atol=1e-7)
    lowered=problem.evaluate(target,start-.001*np.sign(force)*direction).energy
    assert lowered<initial.energy


def test_exact_conversion_with_nonzero_K_and_single_virtual_pair_kick():
    g=make_ring3_supercell(4,2,t1=-.5,t2=.5)
    q,counts,_=seed_slater72(g,6,2,1,'random_0001',rng_seed=51)
    source=Slater72Trial(g,6,2,1,counts,backflow=False,kernel_backend='numpy')
    rng=np.random.default_rng(56)
    source_theta=source.pack(q,rng.normal(size=source.nj)*.03)
    target=FullSpaceTrial(g,6,'pfaffian',backflow=True,kernel_backend='numpy')
    exact,start,audit=convert_to_full_pf(source,source_theta,target,.05,71)
    f,v,eta=target.unpack(exact);changed,_,_=target.unpack(start)
    np.testing.assert_array_equal(eta,0)
    np.testing.assert_allclose(changed-changed.T,2*changed,atol=1e-14)
    np.testing.assert_allclose(q.conj().T@(changed-f),0,atol=1e-13)
    assert np.linalg.matrix_rank(f,tol=1e-8)==6
    assert np.linalg.matrix_rank(changed,tol=1e-8)>6
    assert audit['relative_pairing_norm']==pytest.approx(.05)
    p=g.translate((2,-2))
    assert np.linalg.norm(changed[np.ix_(p,p)]-changed)>.01
    occ=np.array([np.sort(rng.choice(g.Ns,6,False)) for _ in range(4)])
    delta=target.logpsi(occ,exact)-source.logpsi(occ,source_theta)
    np.testing.assert_allclose(np.exp(delta-delta[0]),1,atol=1e-11)
    np.testing.assert_allclose(target.local_energies(occ,exact,3.5,4),
                               source.local_energies(occ,source_theta,3.5,4),rtol=1e-9,atol=1e-9)
    np.testing.assert_array_equal(convert_to_full_pf(source,source_theta,target,.05,71)[1],start)


def test_288_site_quarter_filling_conversion_and_parameter_counts():
    g=make_ring3_supercell(4,4,t1=-.5,t2=.5)
    q,counts,diagnostic=seed_slater72(g,72,2,2,'random_0001',rng_seed=37)
    source=Slater72Trial(g,72,2,2,counts,backflow=False,kernel_backend='numpy')
    target=FullSpaceTrial(g,72,'pfaffian',backflow=True,kernel_backend='numpy')
    assert source.nparam==10375 and target.nparam==82671
    assert diagnostic['total_k_indices']==[0,1]
    theta=source.pack(q)
    exact,start,audit=convert_to_full_pf(source,theta,target,.05,19)
    rng=np.random.default_rng(71)
    occ=np.array([np.sort(rng.choice(g.Ns,72,False)) for _ in range(2)])
    delta=target.logpsi(occ,exact)-source.logpsi(occ,theta)
    np.testing.assert_allclose(np.exp(delta-delta[0]),1,atol=1e-9)
    np.testing.assert_allclose(target.local_energies(occ,exact,3.5,2),
        source.local_energies(occ,theta,3.5,2),rtol=1e-8,atol=1e-8)
    assert np.isfinite(target.logpsi(occ,start)).all()
    assert audit['relative_pairing_norm']==pytest.approx(.05)


def tiny_command(out,values=('1.5','1.7')):
    cmd=[sys.executable,str(ROOT/'ed_benchmark/vmc_zeroT/run_slater72_fullpf_vscan.py'),
         '--output',str(out),'--L1','1','--L2','1','--nf','2','--seeds','lc_same','--random-seeds','0',
         '--V-values',*values,'--chains','2','--eval-samples','4','--slater-eval-samples','4',
         '--burn','0','--eval-burn','0','--thin','1','--sweep-size','1','--pair-samples','0',
         '--kernel-backend','numpy','--chunk-size','4']
    for prefix in ('slater','anchor-pf','cont'):
        cmd += [f'--{prefix}-iter','14',f'--{prefix}-switch1','1',f'--{prefix}-switch2','6',f'--{prefix}-switch3','11']
    for phase in ('early','late','transition','refine'):
        cmd += [f'--train-samples-{phase}','4',f'--slater-samples-{phase}','4']
    return cmd


def execute(cmd):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    r=subprocess.run(cmd,cwd=ROOT,env=env,text=True,capture_output=True,timeout=180)
    assert r.returncode==0,r.stdout+r.stderr
    return r.stdout


def load(path):return json.loads(path.read_text())


def test_cli_workflow_source_reads_and_resume_without_reseeding(tmp_path):
    original=tmp_path/'original'
    log=execute(tiny_command(original))
    slater=original/'anchor_slater/V_1p7/slater/lc_same/sr'
    anchor=original/'V_1p7/pfaffian/lc_same/sr'
    later=original/'V_1p5/pfaffian/lc_same/sr'
    s,p,c=[load(x/'summary.json') for x in (slater,anchor,later)]
    assert s['variational_cell_sites']==72 and s['trial_kind']=='slater72'
    assert p['variational_cell_sites']==72 and p['trial_kind']=='full'  # Ns=72 in this small test.
    assert 'none beyond' in p['spatial_constraints']
    assert p['n_real_parameters']>s['n_real_parameters']
    assert c['initial_parameter_sha256']==p['final_parameter_sha256']
    audit=load(anchor/'conversion_audit.json')
    assert audit['exact_state_preserved'] and audit['pairing_jitter']==0
    assert audit['source_energy']==s['E'] and audit['source_energy_error']==s['E_error']
    np.testing.assert_array_equal(np.load(anchor/'pf_anchor_start.npz')['theta'],
        np.load(anchor/'exact_embedded_source.npz')['theta'])
    assert log.count('[convert]')==1 and '[################]' in log
    assert not (later/'conversion_audit.json').exists()
    for path in (slater,anchor,later):
        rows=list(csv.DictReader((path/'history.csv').open()))
        assert [int(r['lr_decay_index']) for r in rows]==[0,0,1,2,3,4,0,1,2,3,4,0,1,2]
        assert [int(r['lr_segments']) for r in rows[-3:]]==[3,3,3]
    before=(anchor/'pf_anchor_start.npz').read_bytes()
    log=execute([sys.executable,str(ROOT/'ed_benchmark/vmc_zeroT/run_slater72_fullpf_vscan.py'),
                 '--output',str(original),'--resume'])
    assert log.count('[cached]')==3 and '[convert]' not in log
    assert (anchor/'pf_anchor_start.npz').read_bytes()==before
    # Re-evaluation after an interrupted final-measurement write must not retrain.
    end=np.load(later/'final_params.npz')['theta'].copy();(later/'summary.json').unlink()
    execute([sys.executable,str(ROOT/'ed_benchmark/vmc_zeroT/run_slater72_fullpf_vscan.py'),
             '--output',str(original),'--resume'])
    np.testing.assert_array_equal(np.load(later/'final_params.npz')['theta'],end)
    # New run from a saved Slater: no Slater worker, exact state transfer.
    from_slater=tmp_path/'from_slater'
    log=execute(tiny_command(from_slater,('1.7',))+['--anchor-source',str(slater)])
    new=from_slater/'V_1p7/pfaffian/lc_same/sr'
    assert not (from_slater/'anchor_slater').exists()
    assert load(new/'conversion_audit.json')['source_ansatz']=='slater'
    np.testing.assert_array_equal(np.load(new/'initial_params.npz')['theta'],np.load(anchor/'initial_params.npz')['theta'])
    # New run from full Pf: preserve its final parameters exactly, no kick.
    from_pf=tmp_path/'from_pf'
    execute(tiny_command(from_pf,('1.7',))+['--anchor-source',str(anchor)])
    new=from_pf/'V_1p7/pfaffian/lc_same/sr'
    audit=load(new/'conversion_audit.json')
    assert audit['source_ansatz']=='pfaffian' and audit['pairing_jitter']==0
    np.testing.assert_array_equal(np.load(new/'initial_params.npz')['theta'],np.load(anchor/'final_params.npz')['theta'])
    # Physical settings and seed are inherited for a single source directory.
    a=workflow.resolve(['--anchor-source',str(slater),'--output',str(tmp_path/'inherit')])
    assert (a['L1'],a['L2'],a['nf'],a['seeds'])==(1,1,2,['lc_same'])
    a=workflow.resolve(['--anchor-source',str(slater)])
    assert str(a['output'])=='results/slater72_fullpf_exact_1x1/down'
    with pytest.raises(ValueError,match='requires pf-only'):
        workflow.resolve(['--anchor-source',str(slater),'--workflow','slater-pf'])
    # A separate randomized start remains available explicitly.
    kicked=tmp_path/'optional_kick'
    execute(tiny_command(kicked,('1.7',))+['--anchor-source',str(slater),'--pairing-jitter','.05'])
    audit=load(kicked/'V_1p7/pfaffian/lc_same/sr/conversion_audit.json')
    assert not audit['exact_state_preserved'] and audit['relative_pairing_norm']==pytest.approx(.05)


def test_old_workflow_resume_inherits_old_initialization_and_schedule(tmp_path):
    out=tmp_path/'old';out.mkdir()
    old=workflow.resolve(['--output',str(out),'--seeds','lc_same','--random-seeds','0'])
    old.update(workflow_format=1,pairing_jitter=.05,anchor_lr=.02,anchor_shift=.1)
    old.pop('lc_same_initialization')
    (out/'settings.json').write_text(json.dumps(workflow.plain(old)))
    resumed=workflow.resolve(['--output',str(out),'--resume'])
    assert resumed['lc_same_initialization']=='bloch72'
    assert resumed['pairing_jitter']==.05 and resumed['anchor_lr']==.02 and resumed['anchor_shift']==.1
    workflow.check_settings(old,{k:v for k,v in workflow.plain(resumed).items() if k!='resume'})


def test_pause_and_resume_at_slater_and_pf_stages(tmp_path):
    full=tmp_path/'full';split=tmp_path/'split'
    execute(tiny_command(full,('1.7',)))
    log=execute(tiny_command(split,('1.7',))+['--time-budget','0'])
    assert '[paused]' in log and not (split/'V_1p7').exists()
    execute([sys.executable,str(ROOT/'ed_benchmark/vmc_zeroT/run_slater72_fullpf_vscan.py'),
             '--output',str(split),'--resume','--time-budget','100'])
    a=full/'V_1p7/pfaffian/lc_same/sr';b=split/'V_1p7/pfaffian/lc_same/sr'
    for name in ('theta','sampler_occ','sampler_rng_json'):
        with np.load(a/'checkpoint.npz') as x,np.load(b/'checkpoint.npz') as y:
            np.testing.assert_array_equal(x[name],y[name])
    # Pause Pf independently, using the already prepared Slater endpoint.
    source=full/'anchor_slater/V_1p7/slater/lc_same/sr'
    paused=tmp_path/'paused_pf'
    log=execute(tiny_command(paused,('1.7',))+['--anchor-source',str(source),'--time-budget','0'])
    p=paused/'V_1p7/pfaffian/lc_same/sr'
    before=(p/'pf_anchor_start.npz').read_bytes()
    assert '[paused]' in log
    execute([sys.executable,str(ROOT/'ed_benchmark/vmc_zeroT/run_slater72_fullpf_vscan.py'),
             '--output',str(paused),'--resume','--time-budget','100'])
    assert (p/'pf_anchor_start.npz').read_bytes()==before
    np.testing.assert_array_equal(np.load(p/'final_params.npz')['theta'],np.load(a/'final_params.npz')['theta'])


def test_slater_only_and_source_mismatch_checks(tmp_path):
    out=tmp_path/'slater'
    execute(tiny_command(out,('1.7',))+['--workflow','slater-only'])
    assert not (out/'V_1p7').exists() and (out/'slater_anchors.csv').exists()
    source=out/'anchor_slater/V_1p7/slater/lc_same/sr'
    assert (source/'observables.json').exists()
    with pytest.raises(ValueError,match='Need one source'):
        workflow.select_source(source,'lc_opposite',1.7,'auto')
    config=load(out/'settings.json')
    with pytest.raises(ValueError,match='Resume changes'):
        workflow.check_settings(config,dict(config,pairing_jitter=.1))
    workflow.check_settings(config,dict(config,time_budget=200))


def test_shell_forwards_all_three_schedules_and_source(tmp_path):
    bindir=tmp_path/'bin';bindir.mkdir();capture=tmp_path/'args.json'
    stub=bindir/'python'
    stub.write_text('#!'+sys.executable+'\nimport json,os,sys\n'
        'if "--list-seeds" in sys.argv: print("0\\tnormal")\n'
        'else:\n with open(os.environ["CAPTURE"],"w") as f: json.dump(sys.argv[1:],f)\n')
    stub.chmod(0o755)
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SLATER_','ANCHOR_',
        'CONT_','TRAIN_SAMPLES_','LR_DECAY_','REFINE_','CONDA_BASE','OUT_ROOT','WORKFLOW','V_',
        'PAIRING_JITTER','LC_SAME_INITIALIZATION'))}
    env.pop('V',None)
    env.update(PATH=str(bindir)+os.pathsep+env['PATH'],CAPTURE=str(capture),REPO=str(ROOT),
        PRESET_SEEDS='normal',RANDOM_SEEDS='0',SLATER_ITER='170',ANCHOR_PF_ITER='260',CONT_ITER='240',
        REFINE_DECAY_FACTOR='.8',ANCHOR_SOURCE='/tmp/example_anchor')
    subprocess.run(['bash',str(ROOT/'ed_benchmark/vmc_zeroT/slurm_slater72_fullpf_cpu.sh')],
        cwd=ROOT,env=env,check=True,capture_output=True,text=True)
    actual=json.loads(capture.read_text());a=workflow.parser().parse_args(actual[2:])
    assert a.slater_iter==170 and a.anchor_iter==260 and a.cont_iter==240
    assert a.refine_decay_parts==3 and a.refine_decay_factor==.8
    assert str(a.anchor_source)=='/tmp/example_anchor' and a.workflow=='pf-only'
    assert a.derivative_kernel=='auto' and a.sr_preconditioner=='auto'
    assert a.pairing_jitter==0 and a.lc_same_initialization=='legacy18'
    assert a.anchor_lr==.005 and a.anchor_shift==.05
