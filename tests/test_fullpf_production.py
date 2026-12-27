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
    a = np.zeros((t.g.Ns,t.g.Ns),complex)
    b = a.copy()
    result = accumulate(parameters(p),samples,origins,bonds,dr,a)
    expected = reference_accumulate(p,samples,origins,bonds,dr,b)
    np.testing.assert_allclose(a,b,atol=1.e-12)
    np.testing.assert_allclose(np.trace(a),len(samples)*t.nf)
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
        np.testing.assert_allclose(np.trace(z['spatial'],axis1=1,axis2=2),t.nf)
        np.testing.assert_allclose(z['spatial'],z['spatial'].conj().swapaxes(1,2))
    np.testing.assert_allclose(result['sc_vertex_m2_cv']+result['sc_wick_m2_cv'],result['sc_m2_cv'])
    assert result['sc_vertex_m2_cv_error'] is not None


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


@pytest.mark.parametrize('samples,expected',[(26,'woodbury'),(80,'compact_primal')])
@pytest.mark.parametrize('method',[sr_direction,diagonal_scaled_direction])
def test_auto_small_system_uses_smaller_factor_and_preserves_shift(samples,expected,method):
    from fullpf_sr import PfDesign
    rng = np.random.default_rng(545)
    z = rng.normal(size=(samples,52))+1j*rng.normal(size=(samples,52))
    z[:,1] = z[:,0]
    j = rng.normal(size=(samples,5))
    design = PfDesign(z,j,48)
    dense = design.columns(np.arange(design.shape[1]))
    force = rng.normal(size=2*samples)
    grad = dense.T@force
    x,info = method(design,grad,.05,solver='auto',tol=1.e-9,sample_force=force,dual_max_rows=128)
    assert info['sr_solver_used']==expected and info['sr_regularization_retries']==0
    metric = dense.T@dense
    damping = np.ones(len(grad)) if method==sr_direction else np.diag(metric)
    ref = np.linalg.solve(metric+.05*np.diag(damping),grad)
    np.testing.assert_allclose(x,ref,atol=1.e-9,rtol=1.e-9)
    assert info['cg_relative_residual']<1.e-9


def test_shell_catalog_exhausts_distinct_distributions_with_fixed_momentum():
    from fullpf_seeds import shell_occupations
    q = np.array([[0.,0.],K,KP])
    e = np.array([[-3.,0.,0.,1.,2.,3.],[-2.,0.,0.,1.,2.,3.],[-1.,0.,0.,1.,2.,3.]])
    for nf in (4,5,7,8,9):
        unique = set()
        for subset in combinations(np.flatnonzero(e.ravel()==0.),nf-3):
            counts = np.bincount(np.asarray(subset,dtype=int)//6,minlength=3)+1
            unique.add(tuple(counts))
        _, ways = shell_occupations(q,e,nf)
        assert ways['any'] == len(unique)
        assert ways['gamma']+ways['k']+ways['kprime'] == len(unique)
        for sector, target in [('any',None),('gamma',(0.,0.)),('k',K),('kprime',KP)]:
            seen = set()
            for i in range(ways[sector]):
                filled,_ = shell_occupations(q,e,nf,i,sector)
                counts = np.bincount(filled//6,minlength=3)
                if target is not None:
                    shift = counts@q-target
                    np.testing.assert_allclose(shift,np.rint(shift),atol=1.e-10)
                assert tuple(counts) not in seen
                assert tuple(counts) in unique
                seen.add(tuple(counts))
            with pytest.raises(ValueError,match='occupation counts'):
                shell_occupations(q,e,nf,ways[sector],sector)


def test_216_open_shell_gamma_controls():
    from fullpf_seeds import shell_occupations
    t = FullSpaceTrial(primitive_geometry(6,6),66,random_kind='stratified',kernel_backend='numpy')
    q,e,_,_ = spectrum(t.g)
    for nf in (66,78):
        _, ways = shell_occupations(q,e,nf)
        assert ways==dict(gamma=9,k=3,kprime=3,any=120)
        selected = [shell_occupations(q,e,nf,i,'gamma')[0] for i in range(9)]
        assert len({tuple(np.bincount(x//6,minlength=36)) for x in selected})==9
    t.shell_sector='gamma'
    t.shell_index=5
    t.initialize('lc_opposite',jitter=0.)
    lc = t.seed_diagnostics
    t.initialize('ps_co_even',jitter=0.)
    co = t.seed_diagnostics
    np.testing.assert_allclose(lc['n_k'],co['n_k'],atol=1.e-10)
    np.testing.assert_array_equal(co['determinant_total_k'],[0.,0.])


@pytest.mark.parametrize("seed", ["normal","lc_opposite","random_0010","random_0018"])
def test_determinant_wick_audit_against_fock_sum(seed):
    t = FullSpaceTrial(make_ring3_supercell(1,1,t1=-.5,t2=.5),4,
                       kernel_backend='numpy', random_kind='stratified')
    theta = t.initialize(seed,jitter=0.,rng_seed=675)
    d = t.seed_diagnostics
    states = list(combinations(range(t.g.Ns),t.nf))
    index = {state:i for i,state in enumerate(states)}
    amp = np.exp(t.logpsi(np.array(states),theta))
    kinetic, interaction = 0j, 0.
    for k, state in enumerate(states):
        for edge in t.g.edges:
            i,j = edge.i,edge.j
            if i in state and j in state:
                interaction += (edge.kind=='t')*abs(amp[k])**2
            elif (i in state)!=(j in state):
                sign = (-1)**sum(min(i,j)<p<max(i,j) for p in state)
                other = tuple(sorted(set(state)^{i,j}))
                kinetic += t.g.t[edge.kind]*sign*amp[index[other]].conjugate()*amp[k]
    np.testing.assert_allclose(np.vdot(amp,amp),1.,atol=1.e-11)
    np.testing.assert_allclose(d['determinant_kinetic'],kinetic,atol=1.e-11)
    np.testing.assert_allclose(d['determinant_interaction_per_V'],interaction,atol=1.e-11)
    if 'bare_excitation_energy' in d:
        naive = np.sort(d['bare_energies'].ravel())[:t.nf].sum()
        np.testing.assert_allclose(kinetic-naive,d['bare_excitation_energy'],atol=1.e-11)


def test_common_mode_uses_only_first_half_and_checks_momentum(tmp_path):
    from analyze_fullpf_order import common_mode,load_point
    import json
    for n in (3, 6):
        g = primitive_geometry(n,n)
        _,_,labels = layout(g,'ab')
        vec = np.eye(27)[7].astype(complex)
        pair = np.zeros((8,n*n,27,27),complex)
        phase = np.exp(-2j*np.pi*np.asarray(g.reps)@K)
        pair[:4,:,7,7] = .8*phase
        pair[4:,:,7,7] = np.array([.1,.2,.3,.4])[:,None]*phase
        # This much larger mode on the holdout is never used for selection.
        pair[4:,:,4,4] = 50.
        root = tmp_path/str(n)
        root.mkdir()
        np.savez(root/'pair_blocks.npz',torus=g.M,reps=g.reps,labels=labels,mode=vec,pair=pair)
        cfg = dict(t=1.,t1=-.5,t2=.5,V=4.,filling='1/3',backflow='bond',jastrow_shells=4,
                   geometry='primitive',L1=n,L2=n,seed='test',rng_seed=703+n)
        summary = dict(Ns=g.Ns,Nf=g.Ns//3,sc_basis='ab',sc_status='finite_size_only',
                       sc_discovery_chains=4,seed='test',
                       sc_q1=K[0],sc_q2=K[1],sc_m2_cv=0.,sc_m2_cv_error=0.,sc_far_cv=None,
                       sc_far_cv_error=None,sc_lambda_cv=0.,sc_lambda_cv_error=0.)
        for name,value in [('config',cfg),('summary',summary)]:
            (root/(name+'.json')).write_text(json.dumps(value))
    points = [load_point(tmp_path/str(n)) for n in (3,6)]
    for momentum in (None,K):
        out = common_mode(points,momentum)
        np.testing.assert_allclose(out['common_mode']['q'],K)
        assert out['status']=='inconclusive'
        for p in out['points']:
            np.testing.assert_allclose([p['m2'],p['far']],[.25,.25])
            np.testing.assert_allclose(p['m2_se'],np.std([.1,.2,.3,.4],ddof=1)/2)
    with pytest.raises(ValueError,match='absent'):
        common_mode(points,(.5,0.))
    # Add a purely local, much stronger competing mode to the training set.
    # Full and distance-selected fits should now choose different directions.
    for n in (3,6):
        g=primitive_geometry(n,n)
        path=tmp_path/str(n)/'pair_blocks.npz'
        with np.load(path) as data:
            raw={k:data[k] for k in data.files}
        raw['pair'][:4,g.reduce((0,0))[0],2,2]=100.
        np.savez(path,**raw)
    whole=common_mode(points,K)
    distant=common_mode(points,K,select_by='far')
    assert whole['common_mode']['components'][2]['real']==pytest.approx(1.)
    assert distant['common_mode']['components'][7]['real']==pytest.approx(1.)
    assert distant['common_mode']['training_eigenvalue']==pytest.approx(.8)
    for row in distant['points']:
        np.testing.assert_allclose([row['m2'],row['far']],[.25,.25])
    from project_fullpf_mode import project
    from run_unrestricted_vmc import write_json
    path=tmp_path/'report.json'
    write_json(path,distant)
    loaded=project(path,[tmp_path/'6'])
    assert loaded['projections'][0]['far']==pytest.approx(.25)
    with pytest.raises(ValueError,match='refit'):
        project(path,[tmp_path/'6'],fixed_q=K)
    target=tmp_path/'6'/'summary.json'
    updated=json.loads(target.read_text())
    updated.update(source_theta_sha256='new')
    write_json(target,updated)
    # Fresh RNG seed 709 differs from both original training evaluation seeds.
    assert project(path,[tmp_path/'6'],True)['projections'][0]['far']==pytest.approx(.525)
    cfgfile=tmp_path/'6'/'config.json'
    cfg=json.loads(cfgfile.read_text())
    cfg['rng_seed']=706+99173
    write_json(cfgfile,cfg)
    with pytest.raises(ValueError,match='fresh'):
        project(path,[tmp_path/'6'],True)
    distant['common_mode']['components'][7]['real']=-1.
    write_json(path,distant)
    with pytest.raises(ValueError,match='digest'):
        project(path,[tmp_path/'6'])


def test_global_move_probability_and_resume_guards():
    from run_unrestricted_vmc import make_trial,check_resume_settings
    from run_fullpf_only_vscan import production_parser
    g = primitive_geometry(2,2)
    a = vars(production_parser().parse_args(['--geometry','primitive','--seeds','normal',
                                           '--global-probability','.2','--kernel-backend','numpy']))
    t = make_trial(g,6,a)
    assert t.global_probability==.2
    for prob in (0.,1.,-1.,float("nan")):
        with pytest.raises(ValueError,match='probability'):
            make_trial(g,6,dict(a,global_probability=prob))
    old = dict(trial_kind='fullpf_only')
    check_resume_settings(old,dict(old,global_probability=.05))
    for changed in (dict(global_probability=.2),dict(shell_sector='k'),dict(pf_engine='fused')):
        with pytest.raises(ValueError,match='incompatible'):
            check_resume_settings(old,dict(old,**changed))
    pytest.importorskip('numba')
    from fullpf_kernels import proposals
    x = proposals(np.random.default_rng(379),16,500,24,6,.2)
    assert .18 < (x[2]>=0).mean() < .22
    assert len(x[3])==np.sum(x[2]>=0)


@pytest.mark.parametrize('basis',['ab','extended'])
def test_inhomogeneous_wick_projection_cross_chain_and_jackknife(basis):
    from fullpf_vertex import vertex
    g = primitive_geometry(3,3)
    bonds,dr,_ = layout(g,basis)
    n,nb = 4,bonds.shape[1]
    gen = np.random.default_rng(452)
    v = gen.normal(size=nb)+1j*gen.normal(size=nb)
    v /= np.linalg.norm(v)
    phi = np.exp(2j*np.pi*np.asarray(g.reps)@K)
    greens = []
    for _ in range(n):
        q,_ = np.linalg.qr(gen.normal(size=(g.Ns,16))+1j*gen.normal(size=(g.Ns,16)))
        greens.append(q@q.conj().T)
    greens = np.asarray(greens)
    obs = gen.normal(size=(n,len(bonds)))
    far = np.arange(len(bonds))>5
    out,normal,conn = vertex(greens,bonds,dr,v,phi,obs,far)
    # Direct four physical-site indices, all *distinct* replica pairs.
    values = np.zeros((n,n,len(bonds)),complex)
    for c, (k,l) in enumerate(bonds.transpose(0,2,1)):
        for t, (i,j) in enumerate(bonds.transpose(0,2,1)):
            x = greens[:,k[:,None],i]
            y = greens[:,l[:,None],j]
            m = greens[:,k[:,None],j]
            z = greens[:,l[:,None],i]
            # W(a,b) is symmetrized over a,b below.
            value = np.einsum('i,aij,bij,j->ab',v.conj(),x,y,v,optimize=True)
            value -= np.einsum('i,aij,bij,j->ab',v.conj(),m,z,v,optimize=True)
            values[:,:,dr[c,t]] += value*phi[dr[c,t]]/len(bonds)
    def corr(sub):
        return np.mean([values[a,b].real for a in sub for b in sub if a!=b],axis=0)
    np.testing.assert_allclose(normal,corr(range(n)),atol=1.e-12)
    np.testing.assert_allclose(conn,obs.mean(axis=0)-normal)
    leave = []
    for i in range(n):
        keep = np.delete(np.arange(n),i)
        leave.append((obs[keep].mean(0)-corr(keep))[far].mean())
    np.testing.assert_allclose(out['sc_vertex_far_cv_error'],np.std(leave)*np.sqrt(n-1),atol=1.e-12)
    # A spatially inhomogeneous determinant has exactly zero vertex.
    direct = values[0,0].real
    out,_,_ = vertex(np.repeat(greens[:1],n,axis=0),bonds,dr,v,phi,np.tile(direct,(n,1)),far)
    np.testing.assert_allclose([out['sc_vertex_far_cv'],out['sc_vertex_m2_cv']],0.,atol=1.e-12)


def test_transpose_does_not_retain_full_jacobian_between_steps():
    import gc
    import weakref
    from fullpf_sr import PfDesign
    # Force reference counting to release a completed solve without relying
    # on a future GC cycle. Two 288-site refresh pools could exceed 10 GiB.
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        op = PfDesign(np.ones((32,110),complex),np.ones((32,7)),106)
        ref = weakref.ref(op.z)
        vec = op.T@np.ones(64)
        assert np.isfinite(vec).all()
        del op
        assert ref() is None
    finally:
        if was_enabled:
            gc.enable()


def test_local_scratch_design_matches_ram_and_leaves_no_files(tmp_path):
    t,theta = trial_data()
    x = Metropolis(t,theta,55,8).draw(theta,48,1,1)[0]
    ev = mc_evaluation(t,theta,x,4.,8,chains=8)
    f = 2*np.sqrt(ev.weights)*(ev.local-ev.weights@ev.local)
    force = np.r_[f.real,f.imag]
    saved = []
    for scratch in [None,tmp_path]:
        grad,jac,alloc = compact_gradient(t,theta,ev,8,512,scratch=scratch)
        assert isinstance(jac.z,np.memmap) == (scratch is not None)
        assert alloc['jacobian_storage']==('ram' if scratch is None else 'mapped')
        d1,_ = sr_direction(jac,grad,.075,solver='woodbury',sample_force=force)
        d2,_ = diagonal_scaled_direction(jac,grad,.075,solver='cg',
                    sample_force=force,preconditioner='sample-lowrank',precondition_rank=5)
        saved.append((grad,d1,d2))
        del jac
    for a,b in zip(*saved):
        np.testing.assert_allclose(a,b,rtol=1.e-9,atol=1.e-10)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('background',['normal','lc_same','lc_opposite','ps_co_even','ps_co_odd'])
def test_coexistence_seed_keeps_same_reference_and_changes_pair_mode(background):
    g = make_ring3_supercell(2,2,t1=-.5,t2=.5)
    t = FullSpaceTrial(g,22,random_kind='stratified',kernel_backend='numpy')
    t.pair_background = background
    determinant = t.initialize(background,jitter=0.,rng_seed=495)
    ref = t.seed_diagnostics
    names = ('gamma','k','kprime','m1','m2','m3')
    for name,target in zip(names,((0.,0.),K,KP,*M)):
        theta = t.initialize('pair_e_'+name,jitter=0.,rng_seed=495)
        d = t.seed_diagnostics
        assert d['matched_shell'] and d['pair_background']==background
        assert d['virtual_pair_norm']>1.e-6
        np.testing.assert_allclose(d['determinant_kinetic'],ref['determinant_kinetic'])
        np.testing.assert_allclose(d['bare_band_weights'],ref['bare_band_weights'],atol=1.e-12)
        np.testing.assert_allclose(d['realized_q'],target)
        added = t.unpack(theta-determinant)[0]
        for i,p in enumerate(g.translations()):
            np.testing.assert_allclose(added[np.ix_(p,p)],np.exp(2j*np.pi*target[i])*added,atol=1.e-11)
    small,_ = trial_data()
    with pytest.raises(ValueError,match='absent'):
        stratified(small,'pair_e_k',.09,0.,4)


@pytest.mark.parametrize("bf",[False,True])
@pytest.mark.parametrize("mapped",[False,True])
def test_packed_sr_matches_full_design_without_cutoffs(bf,mapped,tmp_path):
    pytest.importorskip('numba')
    from fullpf_packed import packed_gradient
    t,theta = trial_data(bf,'numba')
    t.pf_threads = 2
    if bf:
        # Entries down to roundoff must stay active.
        theta[-1] = 1.e-16
    x = Metropolis(t,theta,927,6).draw(theta,42,1,1)[0]
    ev = mc_evaluation(t,theta,x,3.8,8,chains=6)
    # A nonuniform centered operator also supports reweighted pools.
    ev.weights[:] = np.arange(1,len(x)+1)
    ev.weights[:] /= ev.weights.sum()
    g,ref,_ = compact_gradient(t,theta,ev,8,512)
    p,j,meta = packed_gradient(t,theta,ev,8,512,scratch=tmp_path if mapped else None)
    assert j.finite() and 0. < meta['active_F_fraction'] <= 1.
    np.testing.assert_allclose(g,p,atol=1.e-10)
    ids = np.arange(t.nparam)
    np.testing.assert_allclose(j.columns(ids),ref.columns(ids),atol=1.e-11)
    for axis in (0,1):
        np.testing.assert_allclose(j.norms(axis),ref.norms(axis),atol=1.e-11)
    y = np.random.default_rng(25).standard_normal(t.nparam)
    np.testing.assert_allclose(j@y,ref@y,atol=1.e-10)
    np.testing.assert_allclose(j.T@(j@y),ref.T@(ref@y),atol=1.e-10)
    with pytest.raises(ValueError,match='CG'):
        sr_direction(j,p,.05,solver='woodbury')
    with pytest.raises(MemoryError):
        packed_gradient(t,theta,ev,8,1.e-6)
    z = 2*np.sqrt(ev.weights)*(ev.local-ev.weights@ev.local)
    force = np.r_[z.real,z.imag]
    for method in (sr_direction,diagonal_scaled_direction):
        exact,_ = method(ref,g,.1,solver='woodbury',sample_force=force)
        d,info = method(j,p,.1,solver='auto',sample_force=force,preconditioner='sample-lowrank',
                        precondition_rank=17,tol=1.e-8)
        assert info['cg_relative_residual']<1.01e-8
        assert info['sr_regularization_retries']==0
        np.testing.assert_allclose(d,exact,rtol=1.e-5,atol=1.e-6)
    np.testing.assert_allclose(j.columns(ids),ref.columns(ids),atol=1.e-11)


def test_bare_band_readout_keeps_k_and_kprime_distinct():
    g = primitive_geometry(3,3)
    q,e,u,psi = spectrum(g)
    _,dr,_ = layout(g)
    k = np.flatnonzero(np.all(np.isclose(q,K),axis=1))[0]
    partner = np.flatnonzero(np.all(np.isclose(q,KP),axis=1))[0]
    # Deliberately asymmetric occupations in k and band number. The first
    # density index is the creation site even for complex Bloch functions.
    selected = [6*k+2,6*k+4,6*partner+1,0]
    occ = psi[:,selected]
    green = occ.conj()@occ.T
    nc = g.num_cells
    r = np.zeros((nc,6,6),complex)
    np.add.at(r,dr,green.reshape(nc,6,nc,6).transpose(0,2,1,3)/nc)
    report,tables,_ = analyze(g,np.zeros((4,nc,27,27),complex),np.tile(r[None],(4,1,1,1)))
    observed = [[row[f'band_{b}'] for b in range(6)] for row in tables['momentum_occupation']]
    target = np.zeros(g.Ns)
    target[selected] = 1.
    np.testing.assert_allclose(observed,target.reshape(nc,6),atol=1.e-12)
    np.testing.assert_allclose(report['nk_sum'],4.,atol=1.e-12)


@pytest.mark.parametrize('size',[72,216,288])
def test_macroscopic_dimer_mode_or_localized_slater_at_equal_density(size):
    g = primitive_geometry(6,6) if size==216 else make_ring3_supercell(
         2 if size==72 else 4,2 if size==72 else 4,t1=-.5,t2=.5)
    n = g.num_cells
    m = n//2
    origin = g.reduce((0,0))[0]
    r = np.zeros((4,n,6,6),complex)
    r[:,origin,0,0]=r[:,origin,3,3]=m/n
    pair = np.zeros((4,n,27,27),complex)
    # Uniform equal-weight sum of all subsets of m occupied intracell
    # dimers, each with phase exp(+i K.R). Spectator bonds have only contact.
    coherence = m*(n-m)/(n*(n-1))
    pair[:,:,0,0] = coherence*np.exp(-2j*np.pi*np.asarray(g.reps)@K)
    pair[:,origin,0,0] = m/n
    pair[:,origin,9,9]=pair[:,origin,18,18]=m*(m-1)/(n*(n-1))
    diag = np.tile([m/n,0.,0.,m/n,0.,0.],n)
    spatial = np.tile(np.diag(diag)[None],(4,1,1))
    result,_,_ = analyze(g,pair,r,spatial=spatial)
    np.testing.assert_allclose([result['sc_q1'],result['sc_q2']],K)
    np.testing.assert_allclose(result['sc_m2_cv'],m*(n-m+1)/n**2,atol=1.e-12)
    np.testing.assert_allclose(result['sc_far_cv'],coherence,atol=1.e-12)
    np.testing.assert_allclose(result['sc_vertex_far_cv'],coherence,atol=1.e-12)
    # Localize m dimers instead. Evaluate the exact contact probabilities
    # using the actual torus and retain spatial inhomogeneity in G.
    pair.fill(0.)
    diag = np.zeros(g.Ns)
    diag[6*np.arange(m)]=diag[6*np.arange(m)+3]=1.
    bonds,_,_ = layout(g)
    contact = np.prod(diag[bonds],axis=2).mean(0)
    for block in pair[:,origin]:
        np.fill_diagonal(block,contact)
    result,_,_ = analyze(g,pair,r,spatial=np.tile(np.diag(diag)[None],(4,1,1)))
    np.testing.assert_allclose(result['sc_lambda_cv'],m/n,atol=1.e-12)
    np.testing.assert_allclose([result['sc_vertex_m2_cv'],result['sc_far_cv']],0.,atol=1.e-12)


def test_fixed_mode_projection_keeps_independent_chains_separate(tmp_path):
    from project_fullpf_mode import project
    import json
    g = primitive_geometry(3,3)
    _,_,labels = layout(g)
    phase = np.exp(-2j*np.pi*np.asarray(g.reps)@K)
    v = np.eye(27)[2].astype(complex)
    for name,rng in [('training',42),('measurement',43)]:
        cfg = dict(t=1.,t1=-.5,t2=.5,V=4.,filling='1/3',geometry='primitive',L1=3,L2=3,
                   rng_seed=rng)
        summary = dict(seed='pair_e_k',Ns=54,Nf=18,sc_status='finite_size_only',sc_q1=K[0],
                       sc_q2=K[1],sc_basis='ab',sc_discovery_chains=4)
        pair = np.zeros((8,9,27,27),complex)
        pair[:,:,2,2] = np.arange(8)[:,None]*phase
        if name=='measurement':
            summary['source_theta_sha256']='test'
            pair[:,:,3,3] = 200. # Larger target mode must not affect a fixed projection.
        root=tmp_path/name
        root.mkdir()
        for file,content in [('config',cfg),('summary',summary)]:
            (root/(file+'.json')).write_text(json.dumps(content))
        np.savez(root/'pair_blocks.npz',torus=g.M,reps=g.reps,labels=labels,mode=v,pair=pair)
    a,b = tmp_path/'training',tmp_path/'measurement'
    for independent,value in ((False,5.5),(True,3.5)):
        out = project(a,[b],independent)['projections'][0]
        np.testing.assert_allclose([out['m2'],out['far']],[value,value])
    with pytest.raises(ValueError,match='fresh'):
        project(a,[a],True)
    with pytest.raises(ValueError,match='fresh'):
        project(a,[b,b],True)

    # Prescribe Q. A larger competing eigenvalue in the reference holdout
    # must not affect the selected eigenvector.
    with np.load(a/'pair_blocks.npz') as f:
        raw={key:f[key] for key in f.files}
    raw['pair'][4:,:,5,5]=1000*phase
    raw['pair'][:,:,4,4]=np.arange(8)[:,None]+1.
    raw['mode']=np.eye(27)[0]
    np.savez(a/'pair_blocks.npz',**raw)
    z=project(a,[b],True,fixed_q=K)
    assert z['fixed_q']
    assert z['components'][2]['real']==pytest.approx(1.)
    assert z['projections'][0]['far']==pytest.approx(3.5)
    assert project(a,[a],fixed_q=(0,0))['projections'][0]['far']==pytest.approx(6.5)
    with pytest.raises(ValueError,match='reference torus'):
        project(a,[b],fixed_q=(.5,0))


@pytest.mark.parametrize('backend',['numpy','numba'])
def test_energy_only_matches_unweighted_evaluation_without_log_reweighting(backend):
    from measure_fullpf_order import measure_energy
    from fullpf_stats import energy_diagnostics
    t,theta=trial_data(backend=backend)
    rng=np.random.default_rng(133)
    x=np.stack([np.sort(rng.choice(t.g.Ns,t.nf,replace=False)) for _ in range(36)])
    expected=mc_evaluation(t,theta,x,4.,8,chains=6)
    result=measure_energy(t,theta,x,4.,8,6)
    assert result['energy_samples']==36
    for key,value in energy_diagnostics(expected.local,6).items():
        assert result[key]==pytest.approx(value,rel=1.e-13)
    assert result['E']==pytest.approx(expected.energy,rel=1.e-13)
    assert result['E_error']==pytest.approx(expected.error,rel=1.e-13)
    assert result['variance']==pytest.approx(expected.variance,rel=1.e-13)
    assert result['variance_per_site']==pytest.approx(expected.variance/t.g.Ns)
    assert result['E_per_site_chain_error']==pytest.approx(result['energy_chain_error']/t.g.Ns)
