"""Low-rank identities checked against independent full configuration matrices."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import FullSpaceTrial,Metropolis,primitive_geometry


def example(ansatz,backflow):
    rng = np.random.default_rng(823)
    trial = FullSpaceTrial(primitive_geometry(2,2),12,ansatz,backflow)
    matrix,_,_ = trial.unpack(trial.initialize(jitter=.1))
    theta = trial.pack(matrix,rng.normal(size=trial.nj)*.03,
                       (rng.normal(size=trial.nb)+1j*rng.normal(size=trial.nb))*.04)
    occ = np.array([np.sort(rng.choice(24,12,False)) for _ in range(8)])
    return rng,trial,theta,occ


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
@pytest.mark.parametrize('backflow',[False,True])
def test_cached_ratios_and_repeated_inverse_updates(ansatz,backflow):
    rng,t,theta,occ = example(ansatz,backflow)
    p = t.prepare(theta);cache = p.root_cache(occ)
    for step in range(80):
        src = cache.occ[:,step%t.nf]
        dst = np.array([rng.choice(np.setdiff1d(np.arange(24),x)) for x in cache.occ])
        u = cache.propose(np.arange(len(occ)),src,dst)
        # Independent dense R F R.T / R Q path, including Jastrow and BF.
        expected = np.exp(t.logpsi(u.target,theta)-t.logpsi(cache.occ,theta))
        np.testing.assert_allclose(u.ratio,expected,rtol=2e-8,atol=2e-8)
        canonical = np.sort(u.target,axis=1)
        between = ((cache.occ>np.minimum(src,dst)[:,None]) &
                   (cache.occ<np.maximum(src,dst)[:,None])).sum(axis=1)
        signed = (1-2*(between%2))*np.exp(t.logpsi(canonical,theta)-t.logpsi(cache.occ,theta))
        np.testing.assert_allclose(u.ratio,signed,rtol=2e-8,atol=2e-8)
        take = rng.random(len(occ)) < .85
        before = cache.occ.copy()
        cache.accept(u,take)
        np.testing.assert_array_equal(cache.occ[~take],before[~take])
    np.testing.assert_allclose(cache.a,p.matrix_rows(cache.occ),atol=2e-10)
    np.testing.assert_allclose(cache.inv,np.linalg.inv(cache.a),rtol=2e-8,atol=2e-8)
    np.testing.assert_allclose(np.exp(cache.logs-t.logpsi(cache.occ,theta)),1.,atol=2e-8)
    if cache.projected is not None:
        _,_,r,_,_,matrix = t._parts(cache.occ,theta)
        logical = np.take_along_axis(cache.projected,cache.column_order[:,None,:],axis=2)
        np.testing.assert_allclose(logical,matrix@r.swapaxes(1,2),atol=2e-11)
    assert cache.rebuild_count>len(occ)  # Periodic reconstruction was exercised.


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
def test_unsafe_roots_fallback_to_full_and_rebuild(ansatz):
    rng,t,theta,occ = example(ansatz,True)
    p = t.prepare(theta);cache = p.root_cache(occ)
    cache.safe[0] = False;cache.inv[0] = 0.
    src = occ[:2,0]
    dst = np.array([rng.choice(np.setdiff1d(np.arange(24),x)) for x in occ[:2]])
    u = cache.propose([0,1],src,dst)
    np.testing.assert_allclose(u.ratio,np.exp(t.logpsi(u.target,theta)-t.logpsi(occ[:2],theta)),atol=2e-10)
    assert cache.fallback_count==1
    cache.accept(u,np.ones(2,bool))
    assert cache.safe[0]
    np.testing.assert_allclose(cache.inv,np.linalg.inv(cache.a),atol=2e-9)


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
@pytest.mark.parametrize('backflow',[False,True])
def test_cached_sampler_preserves_full_chain_across_theta_changes(ansatz,backflow):
    rng,t,theta,_ = example(ansatz,backflow)
    t.amplitude_kernel = 'full'
    full = Metropolis(t,theta,42,chains=4,sweep_size=5)
    fast = Metropolis(t,theta,42,chains=4,sweep_size=5)
    for _ in range(2):
        t.amplitude_kernel = 'full';x,xa = full.draw(theta,24,burn=2,thin=2)
        t.amplitude_kernel = 'cached';y,ya = fast.draw(theta,24,burn=2,thin=2)
        np.testing.assert_array_equal(x,y)
        assert xa==ya and full.rng.bit_generator.state==fast.rng.bit_generator.state
        theta = theta+.0001*rng.normal(size=len(theta))


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
def test_energy_and_directed_observables_match_full_without_target_rebuild(monkeypatch,ansatz):
    _,t,theta,occ = example(ansatz,True)
    full_hops = [];fast_hops = []
    t.amplitude_kernel = 'full'
    expected = t.local_energies(occ,theta,1.7,4,hop_observer=lambda a,n,h:full_hops.append(h))
    t.amplitude_kernel = 'cached'
    p = t.prepare(theta)
    def forbidden(*args):raise AssertionError('A full target amplitude was evaluated')
    p.logpsi = forbidden
    monkeypatch.setattr(t,'prepare',lambda theta:p)
    actual = t.local_energies(occ,theta,1.7,4,hop_observer=lambda a,n,h:fast_hops.append(h))
    np.testing.assert_allclose(actual,expected,rtol=2e-10,atol=2e-10)
    np.testing.assert_allclose(fast_hops,full_hops,rtol=2e-10,atol=2e-10)


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
def test_exact_target_nodes_have_zero_ratio(ansatz):
    t = FullSpaceTrial(primitive_geometry(2,2),4,ansatz,False)
    m = np.zeros(t.shape,complex)
    if ansatz=='slater':m[:4] = np.eye(4)
    else:
        m[0,1]=m[2,3]=1.;m[1,0]=m[3,2]=-1.
    c = t.prepare(t.pack(m)).root_cache(np.array([[0,1,2,3]]))
    u = c.propose([0],[0],[8])
    assert u.ratio[0]==0
    c.accept(u,[False])
    np.testing.assert_array_equal(c.occ,[[0,1,2,3]])


def test_old_checkpoint_settings_default_to_cached_and_allow_kernel_switch(tmp_path):
    import json
    from run_unrestricted_vmc import parser,resolve_arguments,check_resume_settings
    saved = vars(parser().parse_args([]))
    saved.pop('amplitude_kernel');saved.pop('resume');saved.pop('worker_config')
    saved['output'] = str(tmp_path)
    (tmp_path/'settings.json').write_text(json.dumps(saved))
    actual = resolve_arguments(['--resume','--output',str(tmp_path)])
    assert actual['amplitude_kernel']=='cached'
    check_resume_settings(saved,dict(saved,amplitude_kernel='cached'))
    check_resume_settings(dict(saved,amplitude_kernel='full'),dict(saved,amplitude_kernel='cached'))


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
def test_ratio_only_skips_inverse_update_workspace_and_singular_root_isolated(ansatz):
    rng,t,theta,occ = example(ansatz,True)
    c = t.prepare(theta).root_cache(occ)
    src = occ[:,0]
    dst = np.array([rng.choice(np.setdiff1d(np.arange(24),x)) for x in occ])
    u = c.propose(np.arange(len(occ)),src,dst,need_update=False)
    assert u.inv_u is None
    expected = np.exp(t.logpsi(u.target,theta)-t.logpsi(occ,theta))
    np.testing.assert_allclose(u.ratio,expected,rtol=2e-9,atol=2e-9)
    t = FullSpaceTrial(primitive_geometry(2,2),4,ansatz,False)
    m = np.zeros(t.shape,complex)
    if ansatz=='slater':m[:4] = np.eye(4)
    else:m[0,1]=m[2,3]=1.;m[1,0]=m[3,2]=-1.
    c = t.prepare(t.pack(m)).root_cache(np.array([[0,1,2,3],[0,1,2,8]]))
    np.testing.assert_array_equal(c.safe,[True,False])
    np.testing.assert_array_equal(c.inv[1],0.)


def test_backflow_pfaffian_hops_reuse_projection_without_target_rows(monkeypatch):
    rng,t,theta,occ = example('pfaffian',True)
    p = t.prepare(theta); cache = p.root_cache(occ)
    assert cache.projected is not None
    src = occ[:,0]
    dst = np.array([rng.choice(np.setdiff1d(np.arange(t.g.Ns),x)) for x in occ])
    target = occ.copy(); target[:,0] = dst
    expected = np.exp(t.logpsi(target,theta)-t.logpsi(occ,theta))
    def forbidden(*args,**kwargs):
        raise AssertionError('Recomputed transformed target matrix rows')
    monkeypatch.setattr(p,'matrix_rows',forbidden)
    monkeypatch.setattr(p,'logpsi',forbidden)
    update = cache.propose(np.arange(len(occ)),src,dst,need_update=False)
    np.testing.assert_allclose(update.ratio,expected,rtol=2e-9,atol=2e-9)
    assert update.support is None and update.coefficients is None


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
def test_probability_only_magnitudes_preserve_complex_amplitudes(ansatz):
    _,t,theta,occ = example(ansatz,True)
    prepared = t.prepare(theta)
    np.testing.assert_allclose(prepared.logabspsi(occ),prepared.logpsi(occ).real,atol=2e-11)


def test_projected_cache_at_288_sites_and_72_particles():
    from geometry import make_ring3_supercell
    rng = np.random.default_rng(725)
    t = FullSpaceTrial(make_ring3_supercell(4,4,t1=-.5,t2=.5),72,backflow=True)
    f,_,_ = t.unpack(t.initialize('random_pair',jitter=.04))
    theta = t.pack(f,rng.normal(size=t.nj)*.02,
                   (rng.normal(size=t.nb)+1j*rng.normal(size=t.nb))*.015)
    p = t.prepare(theta)
    occ = np.array([np.sort(rng.choice(t.g.Ns,t.nf,replace=False)) for _ in range(3)])
    cache = p.root_cache(occ)
    for step in range(12):
        src = cache.occ[:,step%t.nf]
        dst = np.array([rng.choice(np.setdiff1d(np.arange(t.g.Ns),x)) for x in cache.occ])
        update = cache.propose(np.arange(len(occ)),src,dst)
        expected = np.exp(t.logpsi(update.target,theta)-t.logpsi(cache.occ,theta))
        np.testing.assert_allclose(update.ratio,expected,rtol=2e-8,atol=2e-8)
        cache.accept(update,np.ones(len(occ),bool))
    _,_,r,_,_,matrix = t._parts(cache.occ,theta)
    logical = np.take_along_axis(cache.projected,cache.column_order[:,None,:],axis=2)
    np.testing.assert_allclose(logical,matrix@r.swapaxes(1,2),atol=2e-11)
    np.testing.assert_allclose(cache.a,p.matrix_rows(cache.occ),atol=2e-10)
