"""Translation, force, momentum-population and physical CO regressions."""
import sys
import subprocess
import json
import csv
import os
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ed_benchmark/vmc_zeroT'))
from run_unrestricted_vmc import geometry,make_trial
from unrestricted_ansatz import FullSpaceTrial,Metropolis,mc_evaluation,energy_gradient,sr_direction
from periodic72_ansatz import PRESET_SEEDS,seed_candidates,branch_rng_seed
from pseudospin_co_observables import charge_pseudospin_vertices,measure_charge_pseudospin
from filling_diagnostics import noninteracting_filling_diagnostics


def trial_for(l1=2,l2=1,nf=6):
    a = dict(geometry='periodic72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,
        filling='1/4',nf=nf,ansatz='pfaffian',backflow='bond',jastrow_shells=4)
    g,nf = geometry(a)
    return make_trial(g,nf,a)


@pytest.mark.parametrize('shape,expected',[( (1,1),5127),((2,1),10239),((2,2),20463)])
def test_periodic_counts_and_full_covariance(shape,expected):
    t = trial_for(*shape)
    assert t.g.Ns==72*np.prod(shape) and t.nparam==expected
    rng = np.random.default_rng(81)
    theta = rng.normal(size=t.nparam)*.03
    f,v,eta = t.unpack(theta)
    np.testing.assert_allclose(t.pack(f,v,eta),theta,atol=1e-15)
    occ = np.array([np.sort(rng.choice(t.g.Ns,t.nf,replace=False)) for _ in range(5)])
    base = t.prepare(theta).logpsi(occ)
    for shift in ((2,-2),(2,4)):
        p = t.g.translate(shift)
        np.testing.assert_allclose(f[np.ix_(p,p)],f,atol=1e-15)
        translated = p[occ]
        inversions = sum((translated[:,i,None]>translated[:,i+1:]).sum(axis=1) for i in range(t.nf-1))
        logs = t.prepare(theta).logpsi(np.sort(translated,axis=1))
        np.testing.assert_allclose(np.exp(logs-base),(-1.)**inversions,atol=2e-10)


def test_tied_gradient_and_low_rank_hops_match_full_matrix():
    t = trial_for(nf=6)
    theta = t.initialize('random_pair',jitter=.03)
    theta[-t.nj-2*t.nb:] += np.linspace(.001,.01,t.nj+2*t.nb)
    rng = np.random.default_rng(12)
    occ = np.array([np.sort(rng.choice(t.g.Ns,t.nf,replace=False)) for _ in range(4)])
    deriv = t.logderivatives(occ,theta)
    full = FullSpaceTrial(t.g,t.nf,star=t.star)
    f,v,eta = t.unpack(theta)
    fulltheta = full.pack(f,v,eta)
    np.testing.assert_allclose(np.exp(t.logpsi(occ,theta)-full.logpsi(occ,fulltheta)),1,atol=1e-12)
    for _ in range(3):
        direction = rng.normal(size=t.nparam); direction /= np.linalg.norm(direction)
        eps = 2e-6
        numeric = (t.logpsi(occ,theta+eps*direction)-t.logpsi(occ,theta-eps*direction))/(2*eps)
        np.testing.assert_allclose(deriv@direction,numeric,atol=3e-7,rtol=3e-6)
    cached = t.local_energies(occ,theta,1.5,chunk=8)
    t.amplitude_kernel='full'
    direct = t.local_energies(occ,theta,1.5,chunk=8)
    np.testing.assert_allclose(cached,direct,atol=2e-9)


def test_named_and_extra_random_seeds_and_pairing_freedom():
    t = trial_for(1,1,nf=6)
    for seed in PRESET_SEEDS:
        theta = t.initialize(seed,jitter=0)
        assert np.isfinite(theta).all()
    names = seed_candidates(PRESET_SEEDS,5)
    assert len(names)==17 and names[-1]=='random_0004'
    seeds = [branch_rng_seed(2026,name) for name in names[-5:]]
    assert len(set(seeds))==5
    starts = [t.initialize(name,rng_seed=s,jitter=0) for name,s in zip(names[-5:],seeds)]
    np.testing.assert_array_equal(starts[1],t.initialize(names[-4],rng_seed=seeds[1],jitter=0))
    assert all(np.linalg.norm(starts[i]-starts[j])>.01 for i in range(5) for j in range(i))
    normal = t.unpack(t.initialize('random_normal',jitter=0,rng_seed=9))[0]
    paired = t.unpack(t.initialize('random_pair',jitter=0,rng_seed=9))[0]
    assert np.linalg.matrix_rank(normal,tol=1e-9)==t.nf
    assert np.linalg.matrix_rank(paired,tol=1e-9)>t.nf
    # Activating an empty (k,-k) pair changes its population; there is no fixed
    # occupation mask in the encoded optimization parameters.
    t2 = trial_for(3,1,nf=2)
    z = t2.initialize('normal',jitter=0)
    f = t2.unpack(z)[0]
    u0,u1 = t2._embedding((0,0)),t2._embedding((1,0))
    u2 = t2._embedding((2,0))
    target = u1[:,0,None]@u2[:,1,None].T
    target -= target.T.copy()
    changed = z+t2.pack(target)
    np.testing.assert_allclose(t2.unpack(changed)[0]-f,target,atol=1e-14)
    assert np.linalg.norm(u1.conj().T@target@u2.conj())>0


def test_encoded_sr_woodbury_residual():
    t = trial_for(1,1,nf=4)
    theta = t.initialize('random_pair')
    sampler = Metropolis(t,theta,rng_seed=21,chains=2,sweep_size=1)
    occ,_ = sampler.draw(theta,8,burn=1,thin=1)
    ev = mc_evaluation(t,theta,occ,1.5,chunk=4,chains=2)
    grad,jac,_ = energy_gradient(t,theta,ev,chunk=4,store_jacobian=True,real_jacobian=True)
    residual = np.sqrt(ev.weights)*(ev.local-ev.weights@ev.local)
    step,info = sr_direction(jac,grad,solver='woodbury',sample_force=2*np.r_[residual.real,residual.imag])
    assert info['sr_solver_used']=='woodbury'
    assert np.linalg.norm(jac.T@(jac@step)+.05*step-grad)/np.linalg.norm(grad)<1e-6


def test_invariant_pair_matrix_excludes_an_odd_block_determinant():
    # Density periodicity does not require the many-body translation phase to
    # be +1. This determinant has three occupied k=0 modes and one k=(pi,0).
    t = trial_for(2,2,nf=4)
    u0,ux = t._embedding((0,0)),t._embedding((1,0))
    q = np.column_stack([u0[:,:3],ux[:,0]])
    f = np.outer(q[:,0],q[:,1])-np.outer(q[:,1],q[:,0])
    f += np.outer(q[:,2],q[:,3])-np.outer(q[:,3],q[:,2])
    p = t.g.translate((2,-2))
    rotation = q.conj().T@q[p]
    np.testing.assert_allclose(q[p],q@rotation,atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(rotation),-1,atol=1e-14)
    np.testing.assert_allclose((q@q.conj().T)[np.ix_(p,p)],q@q.conj().T,atol=1e-14)
    tied = t.unpack(t.pack(f))[0]
    assert np.linalg.matrix_rank(f,tol=1e-10)==4
    assert np.linalg.matrix_rank(tied,tol=1e-10)==2


def test_unrestricted_pfaffian_exactly_embeds_slater_with_correlators():
    # The algebra is correct, including identical Jastrow and backflow. Spatial
    # constraints must be checked separately, as in the preceding test.
    g = trial_for(1,1,nf=4).g
    slater = FullSpaceTrial(g,4,'slater',backflow=True,kernel_backend='numpy')
    pf = FullSpaceTrial(g,4,'pfaffian',backflow=True,kernel_backend='numpy')
    rng = np.random.default_rng(992)
    q = np.linalg.qr(rng.normal(size=(g.Ns,4))+1j*rng.normal(size=(g.Ns,4)))[0]
    j = np.kron(np.eye(2),np.array([[0.,1.],[-1.,0.]]))
    f = q@j@q.T
    v = rng.normal(size=pf.nj)*.03
    eta = (rng.normal(size=pf.nb)+1j*rng.normal(size=pf.nb))*.02
    occ = np.array([np.sort(rng.choice(g.Ns,4,replace=False)) for _ in range(30)])
    np.testing.assert_allclose(np.exp(pf.logpsi(occ,pf.pack(f,v,eta))-
        slater.logpsi(occ,slater.pack(q,v,eta))),1,atol=3e-12)


def test_normal_seed_is_an_actual_translation_compatible_determinant():
    from ruby_did_vmc import hopping_matrix
    t = trial_for(2,1,nf=6)
    theta = t.initialize('normal',jitter=0)
    f = t.unpack(theta)[0]
    projector = f@f.conj().T
    np.testing.assert_allclose(projector@projector,projector,atol=1e-13)
    expected = np.trace(hopping_matrix(t.g,0.)@projector).real
    rng = np.random.default_rng(321)
    occ = np.array([np.sort(rng.choice(t.g.Ns,t.nf,replace=False)) for _ in range(4)])
    local = t.local_energies(occ,theta,0.,chunk=8)
    np.testing.assert_allclose(local,expected,atol=2e-9)


@pytest.mark.parametrize('l,nf,below,degenerate,occupied',[(1,18,14,6,4),(2,72,62,18,10)])
def test_quarter_filling_open_shell_diagnostics(l,nf,below,degenerate,occupied):
    t = trial_for(l,l,nf=nf)
    result = noninteracting_filling_diagnostics(t.g,nf)
    assert result['open_shell'] and result['filling_exact']=='1/4'
    assert result['levels_below_shell']==below
    assert result['shell_degeneracy']==degenerate and result['occupied_in_shell']==occupied
    assert result['noninteracting_shell_gap']<1e-12
    assert result['shell_energy']==pytest.approx(-1.402801416288796)
    if l==1:
        from ruby_did_vmc import hopping_matrix
        spectrum = np.linalg.eigvalsh(hopping_matrix(t.g,0.))
        assert np.sum(spectrum<result['shell_energy']-1e-8)==below
        assert np.sum(abs(spectrum-result['shell_energy'])<1e-8)==degenerate


def test_random_starts_sample_different_degenerate_shell_populations():
    t = trial_for(2,2,nf=72)
    populations = []
    for rng_seed in range(10):
        # Isolate shell randomization from orbital perturbations.
        theta = t.initialize('random_normal',amplitude=0.,jitter=0.,rng_seed=rng_seed)
        diag = t.seed_diagnostics
        assert diag['pair_shell_randomized']
        populations.append(tuple(diag['initial_occupations_per_k']))
        assert sum(populations[-1])==72
        f = t.unpack(theta)[0]
        assert np.linalg.matrix_rank(f,tol=1e-9)==72
    assert len(set(populations))>1


def test_density_pseudospin_frame_and_exact_classical_structure(tmp_path):
    t = trial_for(1,1,nf=6); g = t.g
    vertices = charge_pseudospin_vertices(g)
    omega = np.exp(2j*np.pi/3)
    w = np.array([[1,1],[omega,omega.conjugate()],[omega**2,omega]],complex)/np.sqrt(3)
    swap = np.array([[0,1],[1,0]])
    pauli = [swap,np.array([[0,-1j],[1j,0]])]
    for sub in range(2):
        u = w@(np.eye(2) if sub==0 else swap)
        for axis in range(2):
            d = np.diag(vertices[sub,axis,3*sub:3*sub+3])
            np.testing.assert_allclose(u.conj().T@d@u,pauli[axis],atol=1e-14)
    density = np.zeros(g.Ns)
    density[np.arange(0,g.Ns,3)] = 1
    result = measure_charge_pseudospin(g,density,np.outer(density,density),tmp_path)
    assert result['CO_ps_even_x_mean']==2
    assert result['CO_ps_even_y_mean']==0
    assert result['CO_ps_even_xy_qmax']==pytest.approx(4)
    assert result['CO_ps_xy_qmax']==pytest.approx(4)
    assert abs(result['CO_ps_xy_connected_qmax'])<1e-12


@pytest.mark.parametrize('schedule',['three-stage','four-stage'])
def test_real_cli_stages_extra_random_continuation_and_resume(tmp_path,schedule):
    total = 4 if schedule=='four-stage' else 3
    samples = [8,12,14,16] if total==4 else [8,12,16]
    script = ROOT/'ed_benchmark/vmc_zeroT/run_periodic72_vscan.py'
    cmd = [sys.executable,str(script),'--output',str(tmp_path),'--L1','1','--L2','1',
        '--nf','2','--seeds','normal','--random-seeds','2','--seed-index','2',
        '--V-values','.5','.7','--direction','down','--schedule',schedule,
        '--anchor-iter',str(total),'--anchor-switch1','1','--anchor-switch2','2',
        '--cont-iter',str(total),'--cont-switch1','1','--cont-switch2','2',
        '--train-samples-early','8','--train-samples-late','12','--train-samples-refine','16',
        '--eval-samples','8','--chains','2','--burn','0','--eval-burn','0','--thin','1',
        '--sweep-size','1','--pair-samples','0','--chunk-size','8','--progress-interval','1',
        '--log-level','verbose']
    if total==4:
        cmd += ['--anchor-switch3','3','--cont-switch3','3','--train-samples-transition','14',
                '--anchor-shift-transition','.03','--cont-shift-transition','.02']
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    result = subprocess.run(cmd,env=env,cwd=ROOT,capture_output=True,text=True,check=True)
    assert 'Woodbury' in result.stdout and '[########################] 100.0%' in result.stdout
    paths = [tmp_path/f'V_{v}'/'pfaffian/random_0001/sr' for v in ('0p7','0p5')]
    for i,path in enumerate(paths):
        s = json.loads((path/'summary.json').read_text())
        assert s['phase_samples']==samples and s['steps_completed']==total
        if total==4:
            trace = list(csv.DictReader((path/'history.csv').open()))
            assert [r['stage'] for r in trace]==['early','late','transition','refine']
            assert float(trace[2]['sr_shift_requested'])==(.03 if i==0 else .02)
        assert s['point_role']==('anchor' if i==0 else 'continuation')
        assert 'CO_ps_xy_qmax' in s and s['variational_cell_sites']==72
        assert s['rng_seed']==branch_rng_seed(2026,'random_0001')
        assert (path/'variational_layout.npz').exists()
    np.testing.assert_array_equal(np.load(paths[0]/'final_params.npz')['theta'],
                                  np.load(paths[1]/'initial_params.npz')['theta'])
    expected = np.load(paths[1]/'final_params.npz')['theta'].copy()
    # A lost final summary re-evaluates the same iterate and recovers chains/RNG.
    (paths[1]/'summary.json').unlink()
    resumed = subprocess.run([sys.executable,str(script),'--output',str(tmp_path),'--resume'],
        env=env,cwd=ROOT,capture_output=True,text=True,check=True)
    assert f'final evaluation after {total} steps' in resumed.stdout
    np.testing.assert_array_equal(np.load(paths[1]/'final_params.npz')['theta'],expected)
