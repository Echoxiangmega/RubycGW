"""Independent sign, momentum, solver, and off-diagonal-order checks."""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import (FullSpaceTrial, Metropolis, energy_gradient,
                                  mc_evaluation, primitive_geometry, sr_direction)
from unrestricted_sr import diagonal_scaled_direction
from fullpf_sr import compact_gradient
from fullpf_seeds import K, KP, M, mixed_pair, periodic_star, spectrum, stratified
from fullpf_order import analyze, layout, reference_accumulate
from geometry import make_ring3_supercell
from periodic72_ansatz import branch_rng_seed, seed_candidates
from run_fullpf_only_vscan import PRESETS
from supercell_ansatz import ring3_periodic_star_formfactor
from ruby_did_vmc import hopping_matrix


def trial_data(backflow=True, backend='numpy'):
    t = FullSpaceTrial(primitive_geometry(2,2), 6, backflow=backflow, kernel_backend=backend)
    rng = np.random.default_rng(58)
    theta = t.initialize('random_pair', rng_seed=11)+rng.normal(size=t.nparam)*.04
    return t, theta


def test_stratified_starts_and_shell_matching():
    g = make_ring3_supercell(2,2,t1=-.5,t2=.5)
    t = FullSpaceTrial(g, 22, kernel_backend='numpy', random_kind='stratified')
    np.testing.assert_array_equal(periodic_star(g),ring3_periodic_star_formfactor(g,2,2))
    q, e, u, psi = spectrum(g)
    np.testing.assert_allclose(hopping_matrix(g,0)@psi,psi*e.ravel(),atol=1.e-12)
    assert t.norb == 72*71//2
    found, diag = [], {}
    for seed in seed_candidates(PRESETS,20):
        theta = t.initialize(seed, jitter=0., rng_seed=branch_rng_seed(2026,seed))
        d = diag[seed] = t.seed_diagnostics
        f = t.unpack(theta)[0]
        np.testing.assert_array_equal(f,-f.T)
        assert np.isfinite(theta).all()
        assert abs(sum(d['n_k'])-22)<1.e-10
        if 'virtual_pair_norm' in d:
            assert d['virtual_pair_norm'] > 1.e-6
        if seed.startswith('random_'):
            found.append(d['family'])
    for name in ('normal','lc_same','lc_opposite','ps_co_even','ps_co_odd','pf_s','pf_dplus'):
        assert diag[name]['matched_shell']
        np.testing.assert_allclose(diag[name]['n_k'],diag['normal']['reference_n_k'],atol=1.e-12)
    for i, target in ((9,(0.,0.)), (10,K), (11,KP)):
        np.testing.assert_allclose(diag[f'random_{i:04d}']['determinant_total_k'],target)
    for i,target in enumerate(M):
        for start in (3,6):
            np.testing.assert_allclose(diag[f'random_{start+i:04d}']['realized_q'],target)
    assert set(found) >= {'pair_E','pair_all','pair_nnn','CO','LC','CDW','two_ph','one_ph',
                          'normal_noise','pair_noise'}
    x, d = stratified(t, 'random_0013', .09,.01,112, shell_index=4)
    y, _ = stratified(t, 'random_0013', .09,.01,112, shell_index=4)
    np.testing.assert_array_equal(x,y)
    for target, name in ((K,'fs_k'),(KP,'fs_kprime')):
        _, d = stratified(t,name,.09,0.,3,shell_index=4)
        np.testing.assert_allclose(d['determinant_total_k'],target)
    assert not np.allclose(t.unpack(x)[0][np.ix_(g.translations()[0],g.translations()[0])],t.unpack(x)[0])


def test_incompatible_k_is_recorded_or_rejected():
    t,_ = trial_data()
    _, d = stratified(t,'random_0000',.09,0.,781)
    assert d['q_substituted'] and not np.allclose(d['realized_q'],K)
    with pytest.raises(ValueError,match='absent'):
        stratified(t,'fs_k',.09,0.,4)
    with pytest.raises(ValueError,match='Aliased'):
        layout(t.g,'extended')


@pytest.mark.parametrize('basis', ['pair_E','pair_all','pair_nnn'])
def test_mixed_sources_are_fermionic_and_have_the_requested_q(basis):
    g = primitive_geometry(3,3)
    f = mixed_pair(g,np.array(K),np.random.default_rng(42),basis)
    assert np.linalg.norm(f) > 1.
    np.testing.assert_array_equal(f,-f.T)
    for i,p in enumerate(g.translations()):
        np.testing.assert_allclose(f[np.ix_(p,p)],np.exp(2j*np.pi*K[i])*f,atol=1.e-12)


@pytest.mark.parametrize('bf',[False,True])
def test_identical_proposals_match_full_rebuild_and_dense_logs(bf):
    pytest.importorskip('numba')
    from fullpf_kernels import draw
    t,theta = trial_data(bf,'numba')
    results = []
    for dense,threads in ((False,1),(False,3),(True,1)):
        t.pf_threads = threads
        m = Metropolis(t,theta,1500,6,9)
        occ,acc = draw(m,theta,197,12,2,dense=dense)
        assert m.last_kernel_stats['global_attempted'] > 0
        assert m.last_kernel_stats['global_accepted'] > 0
        results.append((occ,m.occ,acc))
    for y in results[1:]:
        for a,b in zip(results[0],y):
            np.testing.assert_array_equal(a,b)
    x = occ[:20]
    t.fused_pf = True
    hops = []
    e = t.local_energies(x,theta,3.7,5,lambda _,n,h:hops.append(h))
    t.fused_pf = False
    t.amplitude_kernel = 'full'
    full = []
    ref = t.local_energies(x,theta,3.7,5,lambda _,n,h:full.append(h))
    np.testing.assert_allclose(e,ref,rtol=2.e-10,atol=2.e-10)
    np.testing.assert_allclose(np.concatenate(hops),np.concatenate(full),atol=2.e-10)


@pytest.mark.parametrize('backend',['numba','numpy'])
@pytest.mark.parametrize('bf',[False,True])
def test_compact_jacobian_and_sr_in_both_metrics(backend,bf):
    if backend == 'numba':
        pytest.importorskip('numba')
    t,theta = trial_data(bf,backend)
    x = Metropolis(t,theta,55,8).draw(theta,48,1,1)[0]
    ev = mc_evaluation(t,theta,x,4.,8,chains=8)
    grad,jac,alloc = energy_gradient(t,theta,ev,8,True,real_jacobian=True)
    a,design,meta = compact_gradient(t,theta,ev,8,512)
    assert 2*meta['jacobian_bytes'] == alloc['jacobian_bytes']
    with pytest.raises(MemoryError):
        compact_gradient(t,theta,ev,8,1.e-6)
    np.testing.assert_allclose(grad,a,atol=2.e-11)
    np.testing.assert_allclose(jac,design.columns(np.arange(t.nparam)),atol=2.e-11)
    np.testing.assert_allclose(jac@grad,design@grad,atol=2.e-10)
    for axis in (0,1):
        np.testing.assert_allclose((jac**2).sum(axis),design.norms(axis),atol=1.e-11)
    f = 2*np.sqrt(ev.weights)*(ev.local-ev.weights@ev.local)
    force = np.r_[f.real,f.imag]
    for solver in (sr_direction,diagonal_scaled_direction):
        ref,_ = solver(jac,grad,.075,solver='woodbury',sample_force=force,tol=1.e-9)
        for alg in ('woodbury','cg'):
            x,info = solver(design,a,.075,solver=alg,sample_force=force,tol=1.e-9,
                            preconditioner='sample-lowrank',precondition_rank=15)
            assert info['cg_relative_residual'] < 1.01e-9
            assert info['sr_solver_used']==alg
            np.testing.assert_allclose(x,ref,atol=3.e-7,rtol=3.e-7)
    np.testing.assert_allclose(jac,design.columns(np.arange(t.nparam)),atol=2.e-11)


def test_pair_contacts_exchange_and_hops_against_fock_actions():
    pytest.importorskip('numba')
    from fullpf_measure_kernels import accumulate
    from fullpf_kernels import parameters
    t,theta = trial_data(True,'numba')
    samples = np.array([[0,1,3,4,7,16],[0,2,5,12,14,21],[3,7,8,11,12,20]])
    origins = np.tile(np.arange(4),(len(samples),1))
    bonds,dr,_ = layout(t.g)
    p = t.prepare(theta)
    result = accumulate(parameters(p),samples,origins,bonds,dr)
    expected = reference_accumulate(p,samples,origins,bonds,dr)
    for x,y in zip(result,expected):
        np.testing.assert_allclose(x,y,atol=1.e-12)
    summary,tables,_ = analyze(t.g,*[np.tile(z[None],(6,1,1,1)) for z in result])
    assert abs(summary['nk_sum']-6)<1.e-12
    assert len(tables['pair_projections']) == 20*t.g.num_cells
    assert summary['sc_far_cv'] is None
    assert abs(sum(summary['sc_mode_weights'].values())-1)<1.e-10


def test_exact_number_projected_finite_q_condensate_and_slater():
    pytest.importorskip('numba')
    from fullpf_measure_kernels import accumulate
    from fullpf_kernels import parameters
    g = primitive_geometry(3,3)
    n, m = g.num_cells, 3
    t = FullSpaceTrial(g,2*m,backflow=False,kernel_backend='numba')
    bonds,dr,_ = layout(g)
    # (sum_R exp(i K.R) c^+_{RA0} c^+_{RB0})^m with uniform subset weights.
    f = np.zeros((g.Ns,g.Ns),complex)
    f[np.arange(n)*6,np.arange(n)*6+3] = np.exp(2j*np.pi*np.asarray(g.reps)@K)
    x = np.array([[6*i+s for i in cells for s in (0,3)] for cells in combinations(range(n),m)])
    ids = np.tile(np.arange(n),(len(x),1))
    pair,rho = accumulate(parameters(t.prepare(t.pack(f-f.T))),x,ids,bonds,dr)
    stack = lambda z: np.tile(z[None],(6,1,1,1))
    out,_,v = analyze(g,stack(pair),stack(rho))
    np.testing.assert_allclose([out['sc_q1'],out['sc_q2']],K)
    np.testing.assert_allclose(out['sc_lambda_cv'],m*(n-m+1)/n,atol=1.e-12)
    np.testing.assert_allclose(out['sc_far_cv'],m*(n-m)/(n*(n-1)),atol=1.e-12)
    assert abs(v[0]) > .99999 and out['sc_status']=='finite_size_only'
    # Saturated localized dimer Slater has a unit contact, no long-range tail.
    t = FullSpaceTrial(g,2*n,backflow=False,kernel_backend='numba')
    occupied = np.array([[6*i+s for i in range(n) for s in (0,3)]])
    pair,rho = accumulate(parameters(t.prepare(t.pack(f-f.T))),occupied,ids[:1],bonds,dr)
    out,_,_ = analyze(g,stack(pair),stack(rho))
    np.testing.assert_allclose(out['sc_lambda_cv'],1.,atol=1.e-12)
    np.testing.assert_allclose(out['sc_far_cv'],0.,atol=1.e-12)


def test_extrapolation_requires_matching_runs_and_both_proxies():
    from analyze_fullpf_order import screen
    def point(n, offset):
        return dict(model=[1., -.5, .5, 4., 'bond', 4],filling='11/36',basis='ab',
                    shape=np.eye(2), ns=n, q=np.zeros(2), mode=np.array([1.,0.]),
                    m2=offset+.01/n, m2_se=.001, far=offset+.012/n, far_se=.002)
    positive = [point(n,.05) for n in (72,216,288)]
    assert screen(positive)['status']=='positive_pair_order_trend'
    assert screen(positive[:2])['status']=='inconclusive'
    assert screen([point(n,0.) for n in (72,216,288)])['status']=='compatible_with_zero'
    positive[0]['q'] = np.array(K)
    assert 'different_discovery_momenta' in screen(positive)['warnings']
    positive[0]['filling'] = '13/36'
    with pytest.raises(ValueError):
        screen(positive)


def test_heldout_noise_never_selects_the_mode():
    t,_ = trial_data()
    g = t.g
    pair = np.zeros((6,4,27,27),complex)
    rho = np.zeros((6,4,6,6),complex)
    pair[:3,:,7,7] = 2.
    pair[3:,:,7,7] = .25
    pair[3:,:,12,12] = 100.
    report,_,mode = analyze(g,pair,rho)
    assert np.argmax(abs(mode)) == 7
    assert report['sc_lambda_cv'] == 1.
    assert report['sc_lambda_max'] > 100.
    assert report['sc_status'] == 'finite_size_only'


def test_nonzero_twist_free_open_shell_anchor_does_not_lock_training():
    g = primitive_geometry(6,6)
    q,e,_,_ = spectrum(g)
    from fullpf_seeds import _anchor
    for nf in (66,78):
        filled = _anchor(q,e,nf,0)
        np.testing.assert_allclose(np.sort(e.ravel()[filled]),np.sort(e.ravel())[:nf],atol=1.e-11)
        assert len(np.unique(filled))==nf
        assert _anchor(q,e,nf,9).shape==(nf,)
    assert layout(g,'extended')[0].shape == (36,87,2)


def test_chain_state_replay_and_effective_sampling_diagnostics():
    pytest.importorskip('numba')
    from fullpf_stats import energy_diagnostics
    t,theta = trial_data(True,'numba')
    t.fused_pf = True
    t.pf_threads = 2
    sampler = Metropolis(t,theta,421,8)
    sampler.draw(theta,32,2,1)
    other = Metropolis(t,theta,123,8)
    other.occ = sampler.occ.copy()
    other.rng.bit_generator.state = sampler.rng.bit_generator.state
    expected, rate = sampler.draw(theta,128,1,2)
    t.pf_threads = 1
    actual, rate2 = other.draw(theta,128,1,2)
    assert rate2 == rate
    np.testing.assert_array_equal(expected,actual)
    assert 0. < rate < 1.
    local = t.local_energies(actual,theta,4.)
    diag = energy_diagnostics(local,8)
    assert 0. < diag['energy_ess_estimate'] <= 128
    assert diag['energy_split_rhat'] > 0.
    assert energy_diagnostics(local,1) == {}


def test_all_q_observables_written_with_random_origins(tmp_path):
    pytest.importorskip('numba')
    from fullpf_order import measure
    t,theta = trial_data(True,'numba')
    t.pf_threads = 2
    x = Metropolis(t,theta,421,8).draw(theta,64,1,1)[0]
    result = measure(t,theta,x,tmp_path,8,1,123,'ab')
    np.testing.assert_allclose(result['nk_sum'],t.nf,atol=1.e-12)
    for file in ('pair_order.json','pair_blocks.npz','pair_spectrum.csv','pair_mode.csv',
                 'pair_distance.csv','momentum_occupation.csv'):
        assert (tmp_path/file).is_file()
    with np.load(tmp_path/'pair_blocks.npz',allow_pickle=False) as z:
        assert z['pair'].shape == (8,4,27,27)
        assert z['mode'].shape == (27,)


@pytest.mark.parametrize('size,nf',[(216,66),(216,78),(288,88),(288,104)])
def test_large_torus_free_fermion_zero_variance(size,nf):
    pytest.importorskip('numba')
    g = primitive_geometry(6,6) if size==216 else make_ring3_supercell(4,4,t1=-.5,t2=.5)
    t = FullSpaceTrial(g,nf,kernel_backend='numba',random_kind='stratified')
    t.fused_pf = True
    t.pf_threads = 2
    theta = t.initialize('normal',jitter=0.)
    d = t.seed_diagnostics
    assert d['matched_shell']
    eps = np.sort(np.array(d['bare_energies']).ravel())
    assert t.norb==size*(size-1)//2
    sampler = Metropolis(t,theta,73,4)
    occ,_ = sampler.draw(theta,16,2,1)
    actual = t.local_energies(occ,theta,0.,chunk=4)
    np.testing.assert_allclose(actual,eps[:nf].sum(),atol=2.e-8,rtol=0.)


def test_nondiagonal_pair_kinematics_near_singular_cache():
    pytest.importorskip('numba')
    from fullpf_kernels import parameters, _row_data, _matrix, _inverse
    t,_ = trial_data(False, 'numba')
    f = np.zeros((t.g.Ns,t.g.Ns),complex)
    f[0,1] = 1.e-12
    f[2,3] = f[4,5] = 1.
    dst = next(e.j if e.i == 0 else e.i for e in t.g.edges
               if 0 in (e.i,e.j) and max(e.i,e.j) >= 6)
    f[1,dst] = 2.j
    theta = t.pack(f-f.T)
    x = np.arange(6)[None,:]
    s = parameters(t.prepare(theta))
    a = _matrix(s,x[0],_row_data(s,x[0]))
    assert not _inverse(a)[1]
    t.fused_pf = True
    e = t.local_energies(x,theta,1.,1)
    assert abs(e[0].imag)>1.e10
    t.fused_pf = False
    t.amplitude_kernel = 'full'
    np.testing.assert_allclose(e,t.local_energies(x,theta,1.,1),rtol=1.e-10,atol=1.e-10)
