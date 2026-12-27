"""Bare shell populations and broken-translation controls for spinless Pfaffians."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import primitive_geometry
from fullpf_fermi import characterize,_cross_power,_group_rows
from fullpf_seeds import spectrum


def test_open_shell_bloch_projector_and_degenerate_rotation():
    g=primitive_geometry(6,6)
    q,e,_,psi=spectrum(g)
    ids=np.argsort(e.ravel(),kind='stable')[:78]
    occupied=psi[:,ids]
    rho=occupied.conj()@occupied.T
    summary,tables=characterize(g,78,np.repeat(rho[None],4,axis=0))
    assert summary['nk_status']=='finite_size_only'
    assert summary['nk_open_shell']
    assert summary['nk_boundary_capacity']==30 and summary['nk_boundary_bare_particles']==2
    assert summary['nk_boundary_occupation']==pytest.approx(2.)
    assert summary['nk_contrast']==pytest.approx(1.)
    assert summary['nk_one_body_purity']==pytest.approx(1.)
    for row in tables['momentum_coherence']:
        np.testing.assert_allclose(row['coherence'],float(row['q1']==row['q2']==0.),atol=1.e-12)
    # A unitary rotation of a degenerate shell need not conserve individual k.
    # Its total occupation is unchanged.
    shell=np.flatnonzero(abs(e.ravel()-summary['nk_boundary_energy'])<1.e-10)
    x=psi[:,shell]
    rotated=occupied.copy()
    rotated[:,-2:]=x@np.linalg.qr(np.random.default_rng(825).normal(size=(len(shell),2)))[0]
    new=rotated.conj()@rotated.T
    report,_=characterize(g,78,np.repeat(new[None],5,axis=0))
    assert report['nk_boundary_occupation']==pytest.approx(2.)
    assert report['nk_contrast']==pytest.approx(1.)


def test_momentum_sign_and_broken_translation():
    g=primitive_geometry(3,3)
    q,e,_,psi=spectrum(g)
    k=np.flatnonzero(np.all(np.isclose(q,[1/3,1/3]),axis=1))[0]
    y=psi[:,6*k+1]
    z=psi[:,6*np.argmin(np.linalg.norm(q,axis=1))+2]
    x=(y+1j*z)/np.sqrt(2.)
    r=np.outer(x.conj(),x)
    summary,tables=characterize(g,1,np.repeat(r[None],5,axis=0))
    assert summary['nk_one_body_purity']==pytest.approx(1.)
    for row in tables['momentum_coherence']:
        a,b=row['q1'],row['q2']
        expect=.5 if a==b==0 else (.25 if a==b else 0.)
        assert row['coherence']==pytest.approx(expect,abs=1.e-12)
    for row in tables['momentum_subspaces']:
        k1,k2=row['k1'],row['k2']
        bands=list(map(int,row['bands'].split()))
        expected=.5 if ((k1==k2==0. and 2 in bands) or
                          (k1==k2==1/3 and 1 in bands)) else 0.
        assert row['occupation']==pytest.approx(expected,abs=1.e-12)


def test_cross_power_excludes_same_chain_and_preserves_covariance():
    rng=np.random.default_rng(215)
    z=rng.normal(size=(8,6,3))+1j*rng.normal(size=(8,6,3))
    def direct(a):
        return np.mean([np.vdot(x,y).real for i,x in enumerate(a)
                        for j,y in enumerate(a) if i!=j])
    jack=np.array([direct(np.delete(z,i,axis=0)) for i in range(len(z))])
    power,error=_cross_power(z)
    assert power==pytest.approx(direct(z))
    assert error==pytest.approx(np.std(jack)*np.sqrt(len(z)-1))


def test_closed_shell_contrast_uses_chain_differences():
    q=np.zeros((1,2))
    e=np.arange(6.)[None]
    z=np.array([0.,.25,.5,.75,1.])
    pop=np.stack((z,z,z,z,z,z),axis=1)[:,None,:]
    out,_,_=_group_rows(q,e,pop,3)
    assert not out['nk_open_shell']
    assert out['nk_contrast_error']==0.
    assert out['nk_contrast_delta_e']==1.
    g=primitive_geometry(2,2)
    with pytest.raises(ValueError,match='trace'):
        characterize(g,3,np.zeros((4,g.Ns,g.Ns)))


@pytest.mark.parametrize('sign',[-1,1])
def test_tilted_288_shells_match_explicit_site_hamiltonian(sign):
    from geometry import make_ring3_supercell
    from filling_diagnostics import noninteracting_filling_diagnostics
    from fullpf_seeds import shell_occupations

    g=make_ring3_supercell(4,4,t=1.,t1=.5*sign,t2=-.5*sign)
    h=np.zeros((g.Ns,g.Ns))
    for edge in g.edges:
        h[edge.i,edge.j]+=g.t[edge.kind]
        h[edge.j,edge.i]+=g.t[edge.kind]
    sites=np.linalg.eigvalsh(h)
    q,e,_,psi=spectrum(g)
    np.testing.assert_allclose(sites,np.sort(e.ravel()),atol=2.e-13,rtol=0.)
    np.testing.assert_allclose(h@psi,psi*e.ravel(),atol=2.e-13,rtol=0.)
    for nf,below,fill in ((88,80,8),(104,100,4)):
        diag=noninteracting_filling_diagnostics(g,nf,tolerance=1.e-11)
        assert diag['open_shell']
        assert diag['levels_below_shell']==below
        assert diag['shell_degeneracy']==12 and diag['occupied_in_shell']==fill
        tol=diag['energy_tolerance']
        assert np.count_nonzero(abs(sites-sites[nf-1])<=tol)==12
        occ,counts=shell_occupations(q,e,nf,sector='gamma')
        assert counts==dict(gamma=6,k=0,kprime=0,any=90)
        pop=np.zeros((4,g.Ns))
        pop[:,occ]=1.
        measured,_,_=_group_rows(q,e,pop.reshape(4,-1,6),nf)
        assert measured['nk_boundary_capacity']==12
        assert measured['nk_boundary_bare_particles']==fill
        assert measured['nk_boundary_occupation']==fill


def test_nearly_degenerate_fermi_group_is_anchored_at_occupied_edge():
    e=np.array([[-1.,-8.e-12,0.,8.e-12,.5,1.]])
    metadata,_,_=_group_rows(np.zeros((1,2)),e,np.zeros((3,1,6)),3)
    assert metadata['nk_boundary_capacity']==3
    assert metadata['nk_boundary_bare_particles']==2


@pytest.mark.parametrize('tilted',[False,True])
def test_fermi_streaming_cross_chain_errors(tilted):
    from geometry import make_ring3_supercell
    g = (make_ring3_supercell(1,2,t=1.,t1=-.5,t2=.5)
         if tilted else primitive_geometry(3,2))
    q,_,_,_ = spectrum(g)
    rng = np.random.default_rng(4388)
    nf = 8
    # Distinct projectors mix momenta. Errors of different Q are correlated.
    states = []
    for _ in range(7):
        a = rng.normal(size=(g.Ns,nf))+1j*rng.normal(size=(g.Ns,nf))
        basis,_ = np.linalg.qr(a)
        states.append(basis.conj()@basis.T)
    states = np.asarray(states)
    out,tables = characterize(g,nf,states)
    purity,error = _cross_power(states)
    assert out['nk_one_body_purity']==pytest.approx(purity/nf)
    assert out['nk_one_body_purity_error']==pytest.approx(error/nf)
    f = np.kron(np.exp(2j*np.pi*q@np.asarray(g.reps).T)/np.sqrt(len(q)),np.eye(6))
    z = f@states@f.conj().T
    for k,row in zip(q,tables['momentum_coherence']):
        diff = q[None,:,:]-q[:,None,:]-k
        mask = np.all(np.isclose(diff,np.rint(diff),atol=1.e-10),axis=2)
        mask = np.repeat(np.repeat(mask,6,axis=0),6,axis=1)
        p,se = _cross_power(z[:,mask])
        assert row['coherence']==pytest.approx(p/nf)
        assert row['error']==pytest.approx(se/nf)
    off = np.repeat(np.repeat(~np.eye(len(q),dtype=bool),6,axis=0),6,axis=1)
    p,se = _cross_power(z[:,off])
    assert out['nk_nonzero_q_coherence']==pytest.approx(p/nf)
    assert out['nk_nonzero_q_coherence_error']==pytest.approx(se/nf)
    with pytest.raises(ValueError,match='three'):
        _cross_power(states[:2])
