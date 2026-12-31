"""Fixed-population signed spatial projection against explicit wavefunctions."""
from dataclasses import replace
import numpy as np
import pytest

from fullpf_gauge_symmetry import gauge_projectors
from fullpf_sectors import random_sector
from fullpf_spin_projection import (check_hamiltonian, projected_spin_draw,
                                    projected_spin_draw_energy, projected_spin_energy,
                                    spin_maps)
from unrestricted_ansatz import FullSpaceTrial, primitive_geometry
from geometry import make_ring3_supercell


def model(g):
    l = g.Ns
    i, j = (np.array([getattr(e, k) for e in g.edges]) for k in ("i", "j"))
    v = np.array([g.t[e.kind] for e in g.edges])
    # Write each hopping in both orientations with conjugate amplitudes.
    # Duplicates must be merged before checking the spatial symmetry.
    a, b = np.r_[i, i+l], np.r_[j, j+l]
    w = np.r_[v, v]/2 + .075j
    hop = np.r_[a,b], np.r_[b,a], np.r_[w,w]
    onsite = np.arange(l), l+np.arange(l), np.full(l, 3.)
    h = np.zeros((l,l))
    np.add.at(h, (i,j), v)
    return hop, onsite, h+h.T


@pytest.mark.parametrize("nodes", [True, False])
def test_signed_spin_projection(nodes):
    """One up and one down. The parity acts on both triangle indices."""
    g = make_ring3_supercell(1,1,1.,-.5,.5)
    l = g.Ns
    rng = np.random.default_rng(632)
    sec = gauge_projectors(g,"gamma","sg_A1",2)
    assert sec.gauge_mask.any()
    pair = rng.normal(size=(l,l))+1j*rng.normal(size=(l,l))
    if nodes:
        pair[:6] = 0.
    zero = np.zeros_like(pair)
    f = np.block([[zero,pair],[-pair.T,zero]])
    s = (f,np.arange(2*l)[:,None],np.zeros((2*l,1),complex),1./l,
         np.zeros(f.shape),np.zeros(len(f)))
    hop, onsite, h = model(g)
    x = np.array([(i,l+j) for i in range(l) for j in range(l)])
    # Act forward on the two-particle ket, independent of image logs.
    parity = np.where(np.arange(l)%6>=3,-1,1)
    projected = np.zeros_like(pair)
    for p,c,sign in zip(sec.forward,sec.coeff,sec.gauge_mask):
        projected[np.ix_(p,p)] += c*pair*(np.outer(parity,parity) if sign else 1.)
    ref = h@projected+projected@h.T+3.*np.diag(np.diag(projected))
    live = abs(projected.ravel()) > 1.e-11
    assert live.sum() > l
    local = projected_spin_energy(s,x[live],1,sec,hop,onsite,threads=2,chunk=7)
    np.testing.assert_allclose(local*projected.ravel()[live],ref.ravel()[live],atol=1.e-11)
    wrong = replace(sec,gauge_mask=np.zeros(len(sec.coeff),bool))
    with pytest.raises(ValueError,match="coupling"):
        projected_spin_energy(s,x[live],1,wrong,hop,onsite)
    with pytest.raises(ValueError,match="coupling"):
        projected_spin_energy(s,x[live],1,sec,hop,tuple(v[:-1] for v in onsite))
    starts = x[live][rng.choice(live.sum(),6)]
    options = dict(burn=12,thin=2,threads=2,global_probability=.1,correction_span=2)
    actual, end, stats, energy = projected_spin_draw_energy(
        s,starts,1,sec,np.random.default_rng(428),1200,hop,onsite,chunk=8,**options)
    replay, last, counters = projected_spin_draw(
        s,starts,1,sec,np.random.default_rng(428),1200,**options)
    np.testing.assert_array_equal(actual,replay)
    np.testing.assert_array_equal(end,last)
    assert stats.pop("unique")==len(np.unique(actual,axis=0))
    assert stats==counters
    ids = actual[:,0]*l + actual[:,1]-l
    assert live[ids].all()
    np.testing.assert_allclose(energy*projected.ravel()[ids],ref.ravel()[ids],atol=1.e-11)
    prob = abs(projected.ravel())**2
    observed = np.bincount(ids,minlength=len(prob))/len(ids)
    assert .5*np.sum(abs(prob/prob.sum()-observed)) < .15


def test_joint_spin_energy():
    """Exercise joint image logs on the large-root path with spin mixing."""
    from fullpf_spin_projection import _spin_energy
    from fullpf_projected_sampler import _images,apply_gauge_logs
    from fullpf_kernels import parameters
    rng = np.random.default_rng(317)
    g = primitive_geometry(4,4)
    l,n = g.Ns,20
    t = FullSpaceTrial(g,n,backflow=True,kernel_backend="numba")
    f,sites,b,nu,j,rows = parameters(t.prepare(rng.normal(0,.02,t.nparam)))
    cross = rng.normal(size=f.shape)+1j*rng.normal(size=f.shape)
    s = (np.block([[f,cross],[-cross.T,f.conj()]]),np.vstack((sites,sites+l)),
         np.vstack((b,b.conj())),nu,np.kron(np.eye(2),j),np.tile(rows,2))
    sec = gauge_projectors(g,"gamma","sg_A1",2*n)
    hop,den,_ = model(g)
    maps = spin_maps(sec,l)
    hop,den = check_hamiltonian(maps,l,hop,den)
    x = random_sector(rng,3,l,n,n)
    logs = apply_gauge_logs(_images(s,0.,maps.inverse,x),maps,x)
    ref = _spin_energy(s,x,maps,hop,den,1,9,logs)
    actual = projected_spin_energy(s,x,n,sec,hop,den,threads=2,chunk=2)
    np.testing.assert_allclose(actual,ref,atol=2.e-10,rtol=2.e-10)
    # More images than rows. Include repeats across worker boundaries
    # and keep an unsorted set of slots in each fixed spin population.
    order = np.array([2,0,2,1,1,0,1])
    repeated = x[order].copy()
    repeated[:,[0,1]] = repeated[:,[1,0]]
    repeated[:,[n,n+2]] = repeated[:,[n+2,n]]
    actual = projected_spin_energy(s,repeated,n,sec,hop,den,threads=3,chunk=32)
    np.testing.assert_allclose(actual,ref[order],atol=2.e-10,rtol=2.e-10)
    np.testing.assert_array_equal(actual[[0,1,3]],actual[[2,5,4]])
    # One distinct configuration is a complete orbit. Test both
    # captured and precomputed log amplitudes with complex couplings.
    for cached in (None, logs[:1]):
        serial = _spin_energy(s,x[:1],maps,hop,den,1,7,cached)
        split = _spin_energy(s,x[:1],maps,hop,den,3,7,cached)
        np.testing.assert_array_equal(serial,split)
        np.testing.assert_allclose(split,ref[:1],atol=2.e-10,rtol=2.e-10)
