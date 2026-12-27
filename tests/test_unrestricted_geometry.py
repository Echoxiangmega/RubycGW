"""Cross-check torus distances and both Jastrow layouts."""
from pathlib import Path
from itertools import product
from types import SimpleNamespace
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import primitive_geometry
from geometry import make_ring3_supercell
from vmc_ansatz import _minimum_image_distances,jastrow_channels


@pytest.mark.parametrize('name',['72','216','288','tilted','oblong'])
def test_jastrow_matches_winding_enumeration(name):
    if name=='216':
        g=primitive_geometry(6,6)
    elif name in ('72','288'):
        d = 2 if name=='72' else 4
        g=make_ring3_supercell(d,d)
    elif name=='tilted':
        g=make_ring3_supercell(4,3)
    else:
        g=make_ring3_supercell(1,7)
    delta = g.positions[None,:,:]-g.positions[:,None,:]
    ds = np.full(delta.shape[:2],np.inf)
    # Iterate translations independently of the basis-reduction code.
    # A minimizer has |delta+B w|<=|delta|, hence |B w|<=2 |delta|.
    bound = np.ceil(2*np.linalg.norm(delta,axis=2).max()
                    *np.linalg.norm(np.linalg.inv(g.B),axis=1)).astype(int)
    for w in product(*(range(-n,n+1) for n in bound)):
        ds = np.minimum(ds,np.linalg.norm(delta+g.B@w,axis=2))
    np.testing.assert_allclose(ds,_minimum_image_distances(g),atol=1.e-12)
    for mode in ('distance','bond_aware'):
        labels,radii,mats,n = jastrow_channels(g,mode,4)
        ids = np.triu_indices(g.Ns,1)
        np.testing.assert_array_equal(mats[:,ids[0],ids[1]].sum(axis=1),n)
        mask = ~np.eye(g.Ns,dtype=bool)
        start = 3 if mode=='bond_aware' else 0
        if start:
            for z,kind in enumerate(('t','t1','t2')):
                expected = np.zeros_like(ds)
                for edge in g.edges:
                    if edge.kind==kind:
                        expected[edge.i,edge.j]=expected[edge.j,edge.i]=1
                np.testing.assert_array_equal(mats[z],expected)
                mask &= ~expected.astype(bool)
        assert len(labels)==len(n)==len(mats)==len(radii)
        for z in range(start,len(n)):
            d = ds[mask].min()
            take = mask & (abs(ds-d)<1.e-8)
            assert abs(radii[z]-d)<1.e-10
            np.testing.assert_array_equal(mats[z],take)
            mask &= ~take


def test_minimum_image_handles_large_shear_and_representative_translation():
    rng=np.random.default_rng(6834)
    points=rng.normal(size=(22,2))
    basis=np.array([[1.,91.],[0.,1.]])
    g=SimpleNamespace(Ns=len(points),B=basis,positions=points+rng.integers(-8,9,size=points.shape)@basis.T)
    delta=points[:,None]-points[None,:]
    actual=_minimum_image_distances(g)
    np.testing.assert_allclose(actual,np.linalg.norm(delta-np.rint(delta),axis=2),atol=5.e-12)
    g.B=np.ones((2,2))
    with pytest.raises(ValueError,match='nonsingular'):
        _minimum_image_distances(g)
