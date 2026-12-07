"""Two-particle low-rank updates against full amplitudes and Fock operators."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import FullSpaceTrial,primitive_geometry
from unrestricted_observables import pair_matrices_samples,pair_matrix_samples,pair_bonds,transition
from unrestricted_pair_updates import PairCache,_operator_targets,pair_kernels


def example(ansatz='pfaffian',backflow=True,backend='numba',samples=11):
    if backend=='numba':pytest.importorskip('numba')
    rng=np.random.default_rng(113)
    t=FullSpaceTrial(primitive_geometry(2,2),6,ansatz,backflow,kernel_backend=backend)
    m,_,_=t.unpack(t.initialize('random',jitter=.1))
    theta=t.pack(m,rng.normal(size=t.nj)*.03,(rng.normal(size=t.nb)+1j*rng.normal(size=t.nb))*.025)
    occ=np.array([np.sort(rng.choice(t.g.Ns,t.nf,False)) for _ in range(samples)])
    return rng,t,theta,occ


@pytest.mark.parametrize('backend',['numpy','numba'])
@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
@pytest.mark.parametrize('backflow',[False,True])
def test_pair_estimators_match_full_for_overlap_far_and_diagonal(backend,ansatz,backflow):
    _,t,theta,occ=example(ansatz,backflow,backend)
    pairs=[(0,0),(0,1),(0,3)]
    expected=pair_matrices_samples(t,theta,occ,pairs,chunk=4,kernel='full')
    stats={};got=pair_matrices_samples(t,theta,occ,pairs,chunk=4,kernel='cached',stats=stats)
    np.testing.assert_allclose(got,expected,rtol=3e-10,atol=3e-10)
    assert stats['pair_cache_root_builds']==len(occ)
    assert stats['pair_ratio_count']>0 and stats['pair_full_fallbacks']==0
    np.testing.assert_allclose(pair_matrix_samples(t,theta,occ,0,1,4),got[1],atol=3e-10)


@pytest.mark.parametrize('form',['f_ab','f_nnn'])
def test_f_pair_operators_match_sources_and_exact_fock_expectations(form):
    from geometry import make_ring3_supercell
    from unrestricted_ansatz import ExactProblem
    from quarter_competing_vscan import pair_bonds_for_cell
    from observables import op_sum
    g=make_ring3_supercell(1,1,t1=-.5,t2=.5)
    trial=FullSpaceTrial(g,2,backflow=True,kernel_backend='numpy')
    theta=trial.initialize('random_pair',jitter=.05)
    for cell in range(g.num_cells):
        assert pair_bonds(g,cell,form)==pair_bonds_for_cell(g,cell,form)
    rng=np.random.default_rng(808)
    occ=np.array([np.sort(rng.choice(g.Ns,2,replace=False)) for _ in range(6)])
    fast=pair_matrix_samples(trial,theta,occ,0,1,chunk=5,kernel='cached',form=form)
    full=pair_matrix_samples(trial,theta,occ,0,1,chunk=5,kernel='full',form=form)
    np.testing.assert_allclose(fast,full,atol=2e-10)
    stats={}
    shared=pair_matrices_samples(trial,theta,occ,[(0,1)],chunk=5,kernel='cached',
                                 stats=stats,form=('s','f_ab','f_nnn'))
    np.testing.assert_allclose(shared[form][0],fast,atol=2e-10)
    assert stats['pair_cache_root_builds']==len(occ)
    exact=ExactProblem(g,2,1.5)
    ev=exact.evaluate(trial,theta)
    values=pair_matrix_samples(trial,theta,ev.occ,0,1,chunk=64,kernel='cached',form=form)
    a,b=pair_bonds(g,0,form),pair_bonds(g,1,form)
    terms=[(np.conj(ca)*cb,[('+',l),('+',k),('-',i),('-',j)])
           for k,l,ca in a[0] for i,j,cb in b[0]]
    reference=np.vdot(ev.psi,op_sum(ev.psi,exact.H.states,g.Ns,terms))
    np.testing.assert_allclose(ev.weights@values[:,0,0],reference,atol=2e-10)


@pytest.mark.parametrize('backend',['numpy','numba'])
def test_transition_generator_preserves_fock_and_replacement_parity(backend):
    if backend=='numba':pytest.importorskip('numba')
    rng=np.random.default_rng(52)
    occ=np.array([np.sort(rng.choice(12,6,False)) for _ in range(7)])
    terms=rng.integers(0,12,(200,4))
    generate=pair_kernels()[0] if backend=='numba' else _operator_targets
    targets,roots,ids,phases=generate(occ,terms,12)
    for term,(k,l,i,j) in enumerate(terms):
        x,sign,valid=transition(occ,[('+',l),('+',k),('-',i),('-',j)])
        selected=np.flatnonzero(ids==term)
        np.testing.assert_array_equal(roots[selected],np.flatnonzero(valid))
        np.testing.assert_array_equal(np.sort(targets[selected],axis=1),x[valid])
        inversions=(targets[selected,:,None]>targets[selected,None,:])
        parity=np.triu(inversions,k=1).sum(axis=(1,2))%2
        np.testing.assert_array_equal(phases[selected]*(1-2*parity),sign[valid])
        assert np.all((targets[selected]!=occ[roots[selected]]).sum(axis=1)<=2)


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
def test_simultaneous_ratio_skips_an_exact_intermediate_node(ansatz):
    t=FullSpaceTrial(primitive_geometry(2,2),4,ansatz,False,kernel_backend='numpy')
    m=np.zeros(t.shape,complex)
    if ansatz=='slater':
        m[:4]=np.eye(4);m[4,1]=1.;m[5,0]=1.
    else:
        m[0,1]=m[2,3]=1.;m[4,5]=.7;m-=m.T.copy()
    theta=t.pack(m);root=np.array([[0,1,2,3]])
    assert np.isneginf(t.logpsi(np.array([[4,1,2,3]]),theta).real[0])
    p=t.prepare(theta);cache=PairCache(p,root)
    target=np.array([[4,5,2,3],[0,1,2,3],[0,8,2,3]])
    before=cache.root.occ.copy()
    ratio=cache.ratios([0,0,0],target)
    expected=np.exp(t.logpsi(target,theta)-t.logpsi(root,theta))
    np.testing.assert_allclose(ratio,expected,atol=1e-13)
    assert abs(ratio[0])>0 and ratio[1]==1 and ratio[2]==0
    np.testing.assert_array_equal(cache.root.occ,before)


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
def test_unsafe_root_fallback_and_repeated_root_indices(ansatz):
    rng,t,theta,occ=example(ansatz,True,'numba')
    p=t.prepare(theta);cache=PairCache(p,occ)
    roots=np.array([0,0,1,1,2])
    target=occ[roots].copy()
    for b,r in enumerate(roots):target[b,:2]=rng.choice(np.setdiff1d(np.arange(t.g.Ns),occ[r]),2,False)
    expected=np.exp(t.logpsi(target,theta)-t.logpsi(occ[roots],theta))
    cache.root.safe[0]=False;cache.root.inv[0]=0.
    np.testing.assert_allclose(cache.ratios(roots,target),expected,rtol=3e-10,atol=3e-10)
    assert cache.fallback_count==2


def test_shared_origins_never_recompute_full_targets_and_bound_root_storage(monkeypatch):
    _,t,theta,occ=example(samples=17)
    pairs=[(0,0),(0,1),(0,3)]
    expected=pair_matrices_samples(t,theta,occ,pairs,5,kernel='full')
    p=t.prepare(theta);root_cache=p.root_cache;builds=[]
    def build(states):builds.append(len(states));return root_cache(states)
    def forbidden(*args,**kwargs):raise AssertionError('Full target amplitude was recomputed')
    monkeypatch.setattr(p,'root_cache',build)
    monkeypatch.setattr(p,'logpsi',forbidden)
    monkeypatch.setattr(t,'prepare',lambda theta:p)
    got=pair_matrices_samples(t,theta,occ,pairs,5)
    np.testing.assert_allclose(got,expected,rtol=3e-10,atol=3e-10)
    assert builds==[5,5,5,2]


def test_288_site_pair_ratios_include_complex_backflow_and_jastrow():
    pytest.importorskip('numba')
    from geometry import make_ring3_supercell
    rng=np.random.default_rng(21)
    t=FullSpaceTrial(make_ring3_supercell(4,4,t1=-.5,t2=.5),72,backflow=True,kernel_backend='numba')
    f,_,_=t.unpack(t.initialize('random_pair',jitter=.04))
    theta=t.pack(f,rng.normal(size=t.nj)*.02,(rng.normal(size=t.nb)+1j*rng.normal(size=t.nb))*.02)
    occ=np.array([np.sort(rng.choice(t.g.Ns,t.nf,False)) for _ in range(4)])
    expected=pair_matrices_samples(t,theta,occ,[(0,23),(7,31)],4,kernel='full')
    got=pair_matrices_samples(t,theta,occ,[(0,23),(7,31)],4,kernel='cached')
    np.testing.assert_allclose(got,expected,rtol=2e-8,atol=2e-9)


@pytest.mark.parametrize('family',['periodic72','slater72','embedded_slater'])
def test_shared_measurement_supports_translation_trials_and_exact_slater_pf(family):
    pytest.importorskip('numba')
    from geometry import make_ring3_supercell
    from periodic72_ansatz import Periodic72Trial
    from slater72_pretrain import seed_slater72,Slater72Trial,convert_to_full_pf
    rng=np.random.default_rng(311);g=make_ring3_supercell(4,2,t1=-.5,t2=.5);nf=6
    if family=='periodic72':
        t=Periodic72Trial(g,nf,2,1,kernel_backend='numba')
        f,_,_=t.unpack(t.initialize('random_pair',jitter=.05))
        theta=t.pack(f,rng.normal(size=t.nj)*.01,(rng.normal(size=t.nb)+1j*rng.normal(size=t.nb))*.02)
    else:
        q,counts,_=seed_slater72(g,nf,2,1,'random_0001',rng_seed=15)
        t=Slater72Trial(g,nf,2,1,counts,backflow=True,kernel_backend='numba')
        theta=t.pack(q,rng.normal(size=t.nj)*.01,(rng.normal(size=t.nb)+1j*rng.normal(size=t.nb))*.02)
        if family=='embedded_slater':
            full=FullSpaceTrial(g,nf,'pfaffian',True,kernel_backend='numba')
            _,theta,_=convert_to_full_pf(t,theta,full);t=full
    occ=np.array([np.sort(rng.choice(g.Ns,nf,False)) for _ in range(5)])
    pairs=[(0,17),(4,18)]
    expected=pair_matrices_samples(t,theta,occ,pairs,3,kernel='full')
    np.testing.assert_allclose(pair_matrices_samples(t,theta,occ,pairs,3),expected,rtol=2e-8,atol=2e-9)


def test_final_outputs_and_pair_subsampling_are_unchanged(tmp_path,monkeypatch):
    from unrestricted_ansatz import ExactProblem
    from geometry import make_ring3_supercell
    import unrestricted_observables as obs
    monkeypatch.setattr(obs,'plot_maps',lambda *args:None)
    t=FullSpaceTrial(make_ring3_supercell(1,1,t1=-.5,t2=.5),2,backflow=True,kernel_backend='numpy')
    rng=np.random.default_rng(9);f,_,_=t.unpack(t.initialize('random_pair',jitter=.04))
    theta=t.pack(f,rng.normal(size=t.nj)*.01,(rng.normal(size=t.nb)+1j*rng.normal(size=t.nb))*.015)
    ev=ExactProblem(t.g,2,3.5).evaluate(t,theta)
    output=[]
    for kernel in ('full','cached'):
        out=tmp_path/kernel;out.mkdir();t.amplitude_kernel=kernel
        output.append(obs.measure_orders(t,theta,ev,out,chunk=8,chains=1,pair_samples=32,pair_origins=3,rng_seed=17))
    for channel in ('s','dplus'):
        for field in ('real','imag','error'):
            key=f'pair_{channel}_far_{field}'
            np.testing.assert_allclose(output[0][key],output[1][key],atol=2e-11)
    with np.load(tmp_path/'full/pair_correlations.npz') as a,np.load(tmp_path/'cached/pair_correlations.npz') as b:
        np.testing.assert_array_equal(a['sample_indices'],b['sample_indices'])
        np.testing.assert_array_equal(a['origins'],b['origins'])
        np.testing.assert_allclose(a['channel_samples'],b['channel_samples'],atol=2e-11)
