"""Physical regressions for the unrestricted historical ring3 geometry."""
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import FullSpaceTrial, ExactProblem, Metropolis
from run_unrestricted_vmc import geometry,make_trial
from unrestricted_observables import measure_orders,pair_matrix_samples,operator_coefficients
from geometry import make_ring3_supercell
from observables import op_sum,current_terms
from benchmark_observables import benchmark_observables
import observables


def config(l1=2,l2=2,ansatz='pfaffian'):
    return dict(geometry='ring3',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,
                filling='1/4',nf=None,ansatz=ansatz,backflow='bond',jastrow_shells=4)


def test_old_geometry_full_parameter_freedom_and_tiled_star():
    a = config()
    g,nf = geometry(a)
    ref = make_ring3_supercell(2,2,t=1.,t1=-.5,t2=.5)
    assert (g.Ns,nf)==(72,18)
    np.testing.assert_array_equal(g.M,ref.M)
    np.testing.assert_array_equal(g.positions,ref.positions)
    trial = make_trial(g,nf,a)
    assert trial.nparam == 72*71+7+8
    theta = trial.initialize('ps_co_even',jitter=0)
    # Every independent F_ij is editable; no k-block expansion/projection.
    changed = theta.copy(); changed[0] += .13
    f0,_,_ = trial.unpack(theta); f1,_,_ = trial.unpack(changed)
    assert np.count_nonzero(abs(f1-f0)>1e-12)==2
    from supercell_ansatz import ring3_periodic_star_formfactor
    np.testing.assert_array_equal(trial.star,ring3_periodic_star_formfactor(g,2,2))


def test_seed_families_and_random_pairing_at_zero_jitter():
    a = config(); g,nf = geometry(a); trial = make_trial(g,nf,a)
    for seed in ('normal','sd','isd','ps_co_even','ps_co_odd','lc_same',
                 'lc_opposite','sdw','pf_s','pf_dplus','pf_dxy','pf_dx2y2',
                 'random_normal','random_pair'):
        theta = trial.initialize(seed,jitter=0)
        assert np.all(np.isfinite(theta))
        f,_,_ = trial.unpack(theta)
        np.testing.assert_allclose(f,-f.T,atol=1e-14)
    normal,_,_ = trial.unpack(trial.initialize('random_normal',jitter=0))
    paired,_,_ = trial.unpack(trial.initialize('random_pair',jitter=0))
    assert np.linalg.matrix_rank(normal,tol=1e-9)==nf
    assert np.linalg.matrix_rank(paired,tol=1e-9)>nf
    assert np.linalg.norm(paired-normal)>.01
    with pytest.raises(ValueError,match='positive'):
        trial.initialize('random_pair',amplitude=0)
    with pytest.raises(ValueError,match='pfaffian'):
        FullSpaceTrial(g,nf,'slater').initialize('random_pair')
    odd = make_ring3_supercell(1,2)
    with pytest.raises(ValueError,match='even'):
        FullSpaceTrial(odd,4).initialize('sdw')


def test_fullpf_entry_and_real_d_channels():
    from run_fullpf_only_vscan import production_parser, PRESETS
    from ruby_did_vmc import form_factors
    a = production_parser().parse_args([])
    assert (a.geometry,a.ansatz,a.L1,a.L2,a.trial_kind)==('fullpf72','pfaffian',2,2,'fullpf_only')
    physical,nf=geometry(vars(a))
    original=make_ring3_supercell(4,4,t=1.,t1=-.5,t2=.5)
    assert (physical.Ns,nf,physical.num_cells)==(288,72,48)
    np.testing.assert_array_equal(physical.M,original.M)
    np.testing.assert_array_equal(physical.positions,original.positions)
    assert 'pf_dxy' in PRESETS and 'pf_dx2y2' in PRESETS and not any(s.startswith('pf_f') for s in PRESETS)
    for channel in ('s','d+','d-','dxy','dx2y2'):
        np.testing.assert_allclose(np.linalg.norm(form_factors(channel)/np.sqrt(3)),1,atol=1e-14)
    np.testing.assert_allclose(np.vdot(form_factors('dxy'),form_factors('dx2y2')),0,atol=1e-14)
    g = make_ring3_supercell(1,1,t1=-.5,t2=.5)
    trial = FullSpaceTrial(g,2,backflow=False,random_kind='mixed',random_amplitude=.4)
    from periodic72_ansatz import branch_rng_seed
    normal = trial.initialize('random_0000',jitter=0,rng_seed=branch_rng_seed(2026,'random_0000'))
    paired = trial.initialize('random_0001',jitter=0,rng_seed=branch_rng_seed(2026,'random_0001'))
    assert np.linalg.matrix_rank(trial.unpack(normal)[0],tol=1e-9)==2
    assert np.linalg.matrix_rank(trial.unpack(paired)[0],tol=1e-9)>2


def test_exact_correlations_pair_signs_and_nodes(tmp_path,monkeypatch):
    import unrestricted_observables as uo
    monkeypatch.setattr(uo,'plot_maps',lambda *args:None)
    g = make_ring3_supercell(1,1,t=1.,t1=-.5,t2=.5)
    trial = FullSpaceTrial(g,2,backflow=False)
    theta = trial.initialize('random_pair',jitter=.03)
    problem = ExactProblem(g,2,1.5)
    ev = problem.evaluate(trial,theta)
    result = measure_orders(trial,theta,ev,tmp_path,chunk=32,pair_samples=0)
    ref = benchmark_observables(g,problem.H.states,ev.psi,observables).as_dict()
    for key in ('CO_qmax','CO_qmax_connected','J_same_mean','J_opposite_mean',
                'S_LC_same','S_LC_opposite','S_LC_same_connected',
                'S_CO_E_over_Ntriangle','triangle_single_occupancy_probability'):
        np.testing.assert_allclose(result[key],ref[key],atol=2e-12,err_msg=key)
    # All 3x3 separated pair components against independent Fock operators.
    from unrestricted_observables import pair_bonds
    a,b = pair_bonds(g,0),pair_bonds(g,1)
    samples = pair_matrix_samples(trial,theta,ev.occ,0,1,chunk=32)
    measured = np.einsum('b,bij->ij',ev.weights,samples)
    for u in range(3):
        for v in range(3):
            terms = [(np.conj(ca)*cb,[('+',l),('+',k),('-',i),('-',j)])
                     for k,l,ca in a[u] for i,j,cb in b[v]]
            val = np.vdot(ev.psi,op_sum(ev.psi,problem.H.states,g.Ns,terms))
            np.testing.assert_allclose(measured[u,v],val,atol=2e-12)
    # Product state has exact nodes: the direct O|psi> norm must include them.
    f = np.zeros((g.Ns,g.Ns),complex); f[0,3]=1.; f[3,0]=-1.
    theta = trial.pack(f)
    ev = problem.evaluate(trial,theta)
    result = measure_orders(trial,theta,ev,tmp_path,chunk=32,pair_samples=0)
    ref = benchmark_observables(g,problem.H.states,ev.psi,observables).as_dict()
    np.testing.assert_allclose(result['S_LC_same'],ref['S_LC_same'],atol=1e-12)


def test_mc_measurements_above_64_sites(tmp_path,monkeypatch):
    import unrestricted_observables as uo
    monkeypatch.setattr(uo,'plot_maps',lambda *args:None)
    from unrestricted_ansatz import mc_evaluation
    g = make_ring3_supercell(2,2,t=1.,t1=-.5,t2=.5)
    trial = FullSpaceTrial(g,4,backflow=False)
    theta = trial.initialize('random_pair')
    sampler = Metropolis(trial,theta,rng_seed=81,chains=4)
    occ,_ = sampler.draw(theta,32,burn=2,thin=1)
    ev = mc_evaluation(trial,theta,occ,1.5,16,chains=4)
    summary = measure_orders(trial,theta,ev,tmp_path,chunk=16,chains=4,pair_samples=16,pair_origins=2)
    assert summary['pair_samples']==16 and summary['pair_origins']==2
    z = np.load(tmp_path/'correlations.npz')
    np.testing.assert_allclose(z['density'].sum(),4,atol=1e-12)
    np.testing.assert_allclose(z['charge_connected'].sum(axis=0),0,atol=1e-12)
    assert np.linalg.eigvalsh(z['triangle_current_second']).min()>-1e-10
    assert np.linalg.eigvalsh(z['pseudospin_second']).min()>-1e-10
    assert np.all(np.isfinite(z['rho_edge']))
