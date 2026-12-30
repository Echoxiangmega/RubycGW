"""Exact signed full LC/CO/bond/rho and two-particle transition tests."""
import numpy as np
from unrestricted_ansatz import FullSpaceTrial,ExactProblem,primitive_geometry
from slater_correlations import embedded
from fullpf_gauge_symmetry import gauge_sectors,gauge_projectors
from test_fullpf_gauge_symmetry import fock_projector
from fullpf_projected_sampler import coherent_logs,image_logs
from fullpf_projected_correlations import plans,expand_gram,_corr_kernel
from fullpf_projected_order import projected_accumulate
from fullpf_order import reference_accumulate,layout
from slater_projected import image_logs as slater_logs
from slater_correlations_native import _corr
from unrestricted_observables import OrderAccumulator, transition
from fullpf_kernels import parameters

class Reference:
    def __init__(self,p,lookup):self.p=p;self.lookup=lookup
    def logpsi(self,x):
        with np.errstate(divide='ignore',invalid='ignore'):
            return np.log(self.p[[self.lookup[tuple(y)] for y in x]].astype(complex))

def check(sparse=False,tr=False):
    nf=2;g=primitive_geometry(2,2,1.,-.5,.5);g._vmc_particle_number=nf
    problem=ExactProblem(g,nf,4.);occ=problem.occ;lookup={tuple(x):i for i,x in enumerate(occ)}
    t=FullSpaceTrial(g,nf,'slater',True,2);t.slater_shells=2;t.pf_threads=1
    u=t.initialize('normal',.09,.2,24)
    if sparse:
        Q=np.zeros((g.Ns,nf),complex);Q[0,0]=1;Q[3,1]=1;u=t.pack(Q)
    else:
        rr=np.random.default_rng(18)
        Q,_=np.linalg.qr(rr.normal(size=(g.Ns,nf))+1j*rr.normal(size=(g.Ns,nf)))
        u=t.pack(Q);u[2*t.norb:]+=rr.normal(size=t.nparam-2*t.norb)*.02
    raw=np.exp(t.logpsi(occ,u));P=None
    for row in gauge_sectors(g,nf):
        if row['momentum']!='0,0' or not row['point'].startswith('sg_'):continue
        sec=gauge_projectors(g,'gamma',row['point'],nf,tr,.37 if tr else 0.)
        P=fock_projector(sec,occ,lookup);p=P@raw
        if tr:p=p.real.astype(complex)
        if np.linalg.norm(p)>1e-7:break
    else:raise RuntimeError('No signed sector')
    assert np.any(sec.gauge_mask)
    ids=np.flatnonzero(abs(p)>1e-11*np.max(abs(p)))
    rng=np.random.default_rng(2026)
    # Pick active representatives in the actual projected support (at
    # n=2 some same-cell bond orbits are symmetry-forbidden).
    if sparse:
        base_bonds=np.asarray([(0,3),(0,1),(3,4),(1,4)])
    else:
        reps=[[] for _ in range(2)]
        for idx in ids:
            i,j=occ[idx]
            if i<6:
                parity=int((i%6>=3)!=(j%6>=3))
                reps[parity].append((i,j))
        assert all(reps), tuple(map(len,reps))
        base_bonds=np.asarray([reps[1][0],reps[0][0],reps[0][-1],reps[1][-1]])
    bonds=np.asarray([g.translate(r)[base_bonds] for r in g.reps],np.int64)
    support=set(ids.tolist())
    selected=[lookup[tuple(sorted(pair))] for pair in bonds.reshape(-1,2)
              if lookup[tuple(sorted(pair))] in support]
    ids=np.asarray(list(dict.fromkeys(selected+rng.choice(ids,size=min(24,len(ids)),replace=False).tolist())))
    x=occ[ids];weights=np.ones(len(x))/len(x)
    ref=Reference(p,lookup)
    pf,v=embedded(t,u);pf.pf_threads=1;prep=pf.prepare(v);s=parameters(prep);logs=image_logs(prep,sec,x)
    np.testing.assert_allclose(np.exp(coherent_logs(logs,sec)),p[ids],atol=1e-11,rtol=1e-7)
    acc=OrderAccumulator(pf,weights);sites,op,anchors,perms=plans(pf,acc,True)
    edges=np.asarray([(e.i,e.j) for e in g.edges],np.int64)
    _,dr,_=layout(g,'ab')
    origins=np.broadcast_to(np.arange(g.num_cells,dtype=np.int64),(len(x),g.num_cells)).copy()
    spatial=np.zeros((g.Ns,g.Ns),complex)
    ep,er=reference_accumulate(ref,x,origins,bonds,dr,spatial)
    actual_spatial=np.zeros_like(spatial)
    resolved=np.zeros((g.num_cells,4,g.num_cells,4),complex)
    ap,ar=projected_accumulate(s,x,origins,bonds,dr,actual_spatial,resolved,
                              logs,sec.inverse,sec.coeff,sec.real,prep.jconstant,0,
                              np.zeros(len(x)),sec.gauge_mask)
    np.testing.assert_allclose(ap,ep,atol=1e-8,rtol=1e-7)
    # AB (odd B count) to AA/BB (even) must be genuinely exercised.
    cross=np.max(abs(ep[:,[0,3]][:,:,[1,2]]))
    if not sparse: assert cross>1e-10, (cross,np.max(abs(ep)),len(selected))
    np.testing.assert_allclose(ar,er,atol=1e-8,rtol=1e-7)
    np.testing.assert_allclose(actual_spatial,spatial,atol=1e-7,rtol=1e-7)
    jspace=np.zeros_like(spatial);jp=np.zeros_like(ap);jr=np.zeros_like(ar)
    local,hops,gram,js=_corr_kernel(s,x,logs,sec.inverse,sec.coeff,sec.real,prep.jconstant,
             sites,op,anchors,edges,weights,0,np.zeros(len(x)),
             (origins,bonds,dr,jspace,jp,jr),None,False,sec.gauge_mask)
    np.testing.assert_allclose(jp/origins.size,ep,atol=1e-8,rtol=1e-7)
    np.testing.assert_allclose(jr/origins.size,er,atol=1e-8,rtol=1e-7)
    np.testing.assert_allclose(jspace,spatial,atol=1e-7,rtol=1e-7)
    # Compare every bond direction to exact sorted Fock operator action.
    for e,(a,b) in enumerate(edges):
        for d,(k,i) in enumerate(((a,b),(b,a))):
            y,sign,valid=transition(x,[('+',int(k)),('-',int(i))])
            expect=np.sum(weights[valid]*sign[valid]*
                          np.conj(p[[lookup[tuple(z)] for z in y[valid]]]/p[ids[valid]]))
            np.testing.assert_allclose(hops[e,d],expect,atol=1e-8,rtol=1e-7)
    from slater_projected import parameters as slater_parameters
    slprep=t.prepare(u);sl=slater_logs(slprep,sec,x)
    a,b,c,d=_corr(slater_parameters(slprep),x,sl,sec.inverse,sec.coeff,sec.real,slprep.jconstant,
                 sites,op,anchors,edges,weights,False,sec.gauge_mask)
    for xx,yy in [(a,local),(b,hops),(c,gram),(d,js)]:np.testing.assert_allclose(xx,yy,atol=1e-8,rtol=1e-7)
    print('PASS signed full bond/one-body/pair/joint/native vs direct Fock',sec.point,tr,sparse,
          'nodes',np.sum(~np.isfinite(logs.real)),'max pair',np.max(abs(ap-ep)), 'AB-even cross',cross,flush=True)

if __name__=='__main__':
    check();check(tr=True);check(sparse=True)
