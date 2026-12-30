"""Exact conjugate Fock amplitudes including signed and odd ordinary sectors."""
import numpy as np
from unrestricted_ansatz import FullSpaceTrial,ExactProblem,primitive_geometry
from fullpf_sector_search import enumerate_sectors,conjugate_sector_pairs
from fullpf_symmetry import projectors
from slater_projected import image_logs
from fullpf_projected_sampler import coherent_logs
from slater_tr_partner import conjugate

def run(n,gauge):
    g=primitive_geometry(3,3 if gauge else 2,1.,-.5,.5);g._vmc_particle_number=n
    t=FullSpaceTrial(g,n,'slater',True,2)
    u=t.initialize('normal',.09,.5,2026)
    rng=np.random.default_rng(23);u+=.02*rng.normal(size=len(u))
    rows=enumerate_sectors(g,gauge,n);pairs=conjugate_sector_pairs(rows);lookup={r['id']:r for r in rows}
    x=np.array([np.sort(rng.choice(g.Ns,n,replace=False)) for _ in range(64)])
    assert any(k!=v for k,v in pairs.items())
    if gauge:assert any(r["projection"].get("gauge_signed_images") and r["id"]!=pairs[r["id"]] for r in rows)
    for row in rows:
        if row['id']==pairs[row['id']]:continue
        partner=lookup[pairs[row['id']]]
        p=projectors(g,row['momentum'],row['point'])
        z,proj=conjugate(t,u,p.description(),partner)
        sec=projectors(g,partner['momentum'],partner['point'])
        a=np.exp(coherent_logs(image_logs(t.prepare(u),p,x),p))
        b=np.exp(coherent_logs(image_logs(t.prepare(z),sec,x),sec))
        np.testing.assert_allclose(b,a.conj(),atol=1e-11,rtol=1e-8)
    print('PASS exact Slater TR partner',n,gauge,flush=True)
if __name__=='__main__':run(3,False);run(4,True)
