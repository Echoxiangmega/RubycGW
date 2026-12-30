"""Exact signed-space-group central projectors in a small Fock space."""
from itertools import combinations
import numpy as np
from fullpf_gauge_symmetry import gauge_sectors,gauge_projectors,verified_group
from fullpf_symmetry import projectors
from fullpf_sector_search import enumerate_sectors
import run_unrestricted_vmc as r

def fock_projector(sec,occ,lookup):
    P=np.zeros((len(occ),len(occ)),complex);mask=getattr(sec,'gauge_mask',np.zeros(len(sec.coeff),bool))
    for p,c,g in zip(sec.forward,sec.coeff,mask):
        for j,x in enumerate(occ):
            y=p[x]
            inv=sum(int(y[i]>y[k]) for i in range(len(y)) for k in range(i+1,len(y)))
            if g:inv+=sum(int(i%6>=3) for i in x)
            P[lookup[tuple(sorted(y))],j]+=c*(-1)**inv
    return P

def hamiltonian(g,occ,lookup,V):
    H=np.zeros((len(occ),len(occ)))
    for j,x in enumerate(occ):
        xset=set(x);counts=np.bincount(np.asarray(x)//3,minlength=g.Ns//3)
        H[j,j]=V*np.sum(counts*(counts-1))/2
        for e in g.edges:
            if (e.i in xset)==(e.j in xset):continue
            src,dst=(e.i,e.j) if e.i in xset else (e.j,e.i)
            sign=(-1)**sum(min(src,dst)<z<max(src,dst) for z in x)
            y=tuple(sorted((xset-{src})|{dst}))
            H[lookup[y],j]+=sign*g.t[e.kind]
    return H

def exact(t1,t2,geom='ring3'):
    from pathlib import Path
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'native_ed'))
    from geometry import RubyPBC
    g=RubyPBC(geom,1.,t1,t2);nf=2
    occ=np.asarray(list(combinations(range(g.Ns),nf)),int);lookup={tuple(x):i for i,x in enumerate(occ)}
    H=hamiltonian(g,occ,lookup,4.)
    rows=gauge_sectors(g,nf)
    P=[];maxerr=0.
    for row in rows:
        sec=gauge_projectors(g,row['momentum'],row['point'],nf)
        x=fock_projector(sec,occ,lookup);P.append(x)
        err=max(np.max(abs(x-x.conj().T)),np.max(abs(x@x-x)),np.max(abs(H@x-x@H)))
        maxerr=max(maxerr,float(err));assert err<1e-10
    P=np.asarray(P);np.testing.assert_allclose(P.sum(0),np.eye(len(occ)),atol=1e-10)
    # Ordinary decomposition is also complete, but full gauge projectors
    # commute with the ordinary subgroup and can refine/mix its blocks.
    for row in enumerate_sectors(g):
        p=fock_projector(projectors(g,row['momentum'],row['point']),occ,lookup)
        for z in P:
            np.testing.assert_allclose(p@z,z@p,atol=1e-10)
    if t1==t2:
        for row,x in zip(rows,P):
            sec=projectors(g,row['momentum'],row['point'])
            np.testing.assert_allclose(x,fock_projector(sec,occ,lookup),atol=1e-10)
    try:verified_group(g,3)
    except ValueError:pass
    else:raise AssertionError('Odd Nf must not be passed to even representation')
    print('PASS signed Fock completeness, Hermiticity, idempotence, [H,P], ordinary compatibility',geom,t1,t2,len(rows),'max error',maxerr,flush=True)

def rosters():
    for l1,l2 in ((1,1),(2,1),(2,2)):
        g,nf=r.geometry(dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36'))
        rows=gauge_sectors(g,nf);plain=enumerate_sectors(g)
        def key(q):return tuple(np.round(np.mod(q,1.),10)%1)
        lookup={(key(x['q']),x['point']):x['id'] for x in rows};pairs=set()
        for row in rows:
            point=row['point'];q=key(-np.asarray(row['q']))
            if point.startswith(('sg_m','lg_m')):
                n=sum(x['point'].startswith(point[:4]) and key(x['q'])==key(row['q']) for x in rows)
                point=point[:4]+str((-int(point[4:]))%n)
            partner=lookup[(q,point)];pairs.add(tuple(sorted([row['id'],partner])))
        print('Gauge roster',g.Ns,nf,'plain',len(plain),'gauge',len(rows),'TR-distinct',len(pairs),flush=True)
if __name__=='__main__':exact(-.5,.5);exact(-.5,.5,'2x2');exact(.5,.5);rosters()
