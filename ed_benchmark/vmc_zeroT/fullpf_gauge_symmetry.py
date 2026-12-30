"""Gauge-compensated ordinary spatial group on an EVEN-N spinless Ruby sector.

For t1=-t2, a 60-degree rotation (or C2 on some tori) is a symmetry only
after multiplying B triangle orbitals by -1. Spatial composition then
agrees up to a global single-particle sign. On fixed EVEN particle number
that sign is +1, so the usual spatial little-group central projectors
apply with an additional configuration-dependent parity for signed maps.

Odd N uses a double group; deliberately not silently treated as even.
This module is independently testable without altering the legacy plain
projectors or their seed roster.
"""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np
from fullpf_symmetry import momentum_vector,translations
from fullpf_sector_search import momentum_label

@dataclass(frozen=True)
class GaugeSector:
    forward:np.ndarray
    inverse:np.ndarray
    coeff:np.ndarray
    gauge_mask:np.ndarray
    real:bool
    q:object
    point:str
    angle:float

    def description(self):
        result=dict(q=None if self.q is None else self.q.tolist(),point=self.point,
            time_reversal=self.real,phase=self.angle,images=len(self.coeff))
        if self.point.startswith('sg_') or self.gauge_mask.any():
            result.update(gauge_compensated=True,gauge_signed_images=int(self.gauge_mask.sum()))
        return result

    @property
    def one_dimensional(self):
        return not (self.point.startswith('sg_E') or self.point.startswith('lg_E'))

def parity_B(x):
    return 1-2*((np.asarray(x)%6>=3).sum(axis=-1)%2)

def verified_group(g,nf):
    if nf%2:raise ValueError('Gauge-compensated spatial irreps need even Nf; odd Nf requires a double group')
    pm=g.point_maps();sm=g.gauge_point_maps();eye=np.arange(g.Ns,dtype=np.int64)
    out={};B=np.where(eye%6<3,1,-1)
    for n in (6,3,2):
        key=f'C{n}'
        if pm[key] is not None:out[key]=(np.asarray(pm[key],dtype=np.int64),False)
        elif sm[key] is not None:
            p,z=sm[key]
            if not np.array_equal(z,B):raise ValueError('Unexpected gauge convention')
            out[key]=(np.asarray(p,dtype=np.int64),True)
    for angle in sorted(set(pm['mirrors'])|set(sm['mirrors']),key=int):
        if angle in pm['mirrors']:out['m'+angle]=(np.asarray(pm['mirrors'][angle],dtype=np.int64),False)
        else:
            p,z=sm['mirrors'][angle]
            if not np.array_equal(z,B):raise ValueError('Unexpected gauge convention')
            out['m'+angle]=(np.asarray(p,dtype=np.int64),True)
    # Build complete spatial operation dictionary from actual generators.
    n=next((n for n in (6,3,2) if f'C{n}' in out),1)
    rot=[(eye,False)]
    if n>1:
        gen,gs=out[f'C{n}']
        for k in range(n-1):
            p,s=rot[-1];rot.append((gen[p],gs^s))
        if not np.array_equal(gen[rot[-1][0]],eye) or (gs^rot[-1][1]):
            raise ValueError('Signed rotation does not close modulo global sign')
    mirrors=[v for k,v in out.items() if k.startswith('m')]
    expected=rot+mirrors
    lookup={tuple(p):s for p,s in expected}
    if len(lookup)!=len(expected):raise ValueError('Duplicate point operations')
    # Verify closure including the actual one-body signs, allowing only a
    # global minus (irrelevant on even N). Translation does not change B.
    for p,s in expected:
        for q,t in expected:
            key=tuple(p[q])
            if key not in lookup or lookup[key]!=(s^t):raise ValueError('Signed point coset is not closed')
            actual=(B if t else np.ones_like(B))*(B[q] if s else np.ones_like(B))
            canonical=B if lookup[key] else np.ones_like(B)
            if not (np.array_equal(actual,canonical) or np.array_equal(actual,-canonical)):
                raise ValueError('Nontrivial site-dependent projective cocycle')
    for p in translations(g):
        if not np.array_equal(B[p],B):raise ValueError('Translation changes sublattice gauge')
    return out,rot,mirrors

def little_group(g,q,nf):
    key=int(nf%2)
    if key:raise ValueError('Odd particle number needs double group')
    stamp=(g.Ns,np.asarray(g.M).tobytes(),tuple(g.t.items()))
    if getattr(g,'_gauge_point_stamp',None)!=stamp:
        out,rot,mir=verified_group(g,nf)
        shifts=translations(g);lookup={tuple(p):i for i,p in enumerate(shifts)}
        conjugations={}
        for p,s in [*rot,*mir]:
            inv=np.argsort(p)
            conjugations[tuple(p)]=np.asarray([lookup.get(tuple(p[t[inv]]),-1) for t in shifts])
        g._gauge_point_stamp=stamp;g._gauge_point_data=(out,rot,mir,conjugations,{})
    out,rot,mir,conjugations,cache=g._gauge_point_data
    key=tuple(np.round(np.mod(q,1.),10)%1)
    if key in cache:return cache[key]
    w=np.exp(2j*np.pi*(np.asarray(g.reps)@q))
    def compatible(p):
        ix=conjugations[tuple(p)]
        return np.all(ix>=0) and np.max(abs(w[ix]-w))<1e-9
    rr=[(p,s) for p,s in rot if compatible(p)]
    mm=[(p,s) for p,s in mir if compatible(p)]
    n=len(rr);m=mm[0] if mm else None
    if len(rr)<1 or (m is not None and len(mm)!=n):raise ValueError('Incorrect signed little-group enumeration')
    if m is not None and {tuple(p[m[0]]) for p,_ in rr}!={tuple(p) for p,_ in mm}:
        raise ValueError('Incomplete signed little-group mirrors')
    gauge=any(s for _,s in rr+mm)
    cache[key]=(rr,m,gauge)
    return cache[key]

def little_irreps(g,q,nf):
    rr,m,gauge=little_group(g,q,nf);n=len(rr);prefix='sg_' if gauge else 'lg_'
    if m is None:return ['none'] if n==1 else [f'{prefix}m{i}' for i in range(n)]
    return [prefix+'A1',prefix+'A2']+([prefix+'B1',prefix+'B2'] if n%2==0 else [])+[f'{prefix}E{i}' for i in range(1,(n+1)//2)]

def point_actions(g,q,name,nf):
    rr,m,gauge=little_group(g,q,nf)
    n=len(rr);rot=np.asarray([p for p,_ in rr]);mask=np.asarray([s for _,s in rr],bool)
    if name not in little_irreps(g,q,nf):raise ValueError('Invalid signed little-group irrep')
    if name=='none':return rot,np.ones(1,complex),mask
    label=name[3:];k=np.arange(n)
    if label.startswith('m'):return rot,np.exp(-2j*np.pi*int(label[1:])*k/n)/n,mask
    if label.startswith('E'):return rot,2*np.cos(2*np.pi*int(label[1:])*k/n)/n,mask
    mrot=0 if label[0]=='A' else n//2
    sign=1 if label[-1]=='1' else -1
    w=np.exp(-2j*np.pi*mrot*k/n).real/(2*n)
    return np.vstack([rot,rot[:,m[0]]]),np.r_[w,sign*w],np.r_[mask,mask^m[1]]

def gauge_projectors(g,momentum,point,nf,tr=False,angle=0.):
    q=momentum_vector(g,momentum)
    if q is None:
        if point!='none' or tr:raise ValueError('Gauge raw projector must be identity')
        eye=np.arange(g.Ns)[None]
        return GaugeSector(eye,eye.copy(),np.ones(1,complex),np.zeros(1,bool),False,None,'none',0.)
    points,pc,pm=point_actions(g,q,point,nf)
    shifts=translations(g);tc=np.exp(2j*np.pi*(np.asarray(g.reps)@q))/len(shifts)
    maps=np.ascontiguousarray(shifts[:,points].reshape(-1,g.Ns),dtype=np.int64)
    if len({p.tobytes() for p in maps})!=len(maps):raise ValueError('Duplicate signed space-group spatial actions')
    mask=np.tile(pm,len(shifts));coef=np.outer(tc,pc).ravel()
    if tr:
        if np.max(abs(coef.imag))>1e-12:raise ValueError('TR maps to a conjugate physical sector')
        coef=coef.real*np.exp(1j*angle)
    elif angle:raise ValueError('Phase requires real TR')
    return GaugeSector(maps,np.argsort(maps,axis=1),coef,mask,tr,q,point,angle)

def gauge_sectors(g,nf):
    rows=[]
    for q in g.permitted_momenta():
        label=momentum_label(g,q)
        for point in little_irreps(g,q,nf):
            sec=gauge_projectors(g,label,point,nf)
            rows.append(dict(id=f'g{len(rows):03d}',momentum=label,q=sec.q.tolist(),point=point,
             real_sector=bool(np.max(abs(sec.coeff.imag))<1e-12),projection=sec.description()))
    return rows

def signed_quotient(sec,chart,kind):
    """Lift legacy translation quotient of this fixed even-N representation."""
    if chart is None:return sec
    from fullpf_symmetry import Sector
    plain=Sector(sec.forward,sec.inverse,sec.coeff,sec.real,sec.q,sec.point,sec.angle)
    if kind=='slater':q=chart.quotient(plain)
    else:
        from fullpf_periodic_projection import quotient
        q=quotient(chart,plain)
    # Every right-coset member differs by a pure translation preserving
    # the same gauge mask. Verify that rather than infer it from labels.
    lookup={p.tobytes():s for p,s in zip(sec.forward,sec.gauge_mask)}
    if kind=='slater':maps=chart.maps
    else:
        from fullpf_periodic_projection import supercell_maps
        maps=supercell_maps(chart)
    masks=[]
    for p in q.forward:
        m=lookup[p.tobytes()]
        for h in maps:
            key=np.ascontiguousarray(p[h]).tobytes()
            if key in lookup and lookup[key]!=m:raise ValueError('Signed translation quotient has inconsistent gauge cosets')
        masks.append(m)
    return GaugeSector(q.forward,q.inverse,q.coeff,np.asarray(masks,bool),q.real,q.q,q.point,q.angle)


def ordinary_decomposition(g,nf):
    """Which ordinary central projectors split into signed central sectors.

    Check equality of the actual finite-group operator coefficients,
    including the gauge mask; do not infer branching just from irrep names.
    If a restricted ordinary projector requires matrix-element projectors
    inside an extended irrep, leave it unresolved rather than force a sum.
    """
    from fullpf_symmetry import projectors
    from fullpf_sector_search import enumerate_sectors
    plain=enumerate_sectors(g);signed=gauge_sectors(g,nf)
    out=[]
    def coefficients(sec):
        mask=getattr(sec,'gauge_mask',np.zeros(len(sec.coeff),bool))
        return {(m.tobytes(),bool(s)):c for m,c,s in zip(sec.forward,sec.coeff,mask) if abs(c)>1e-15}
    grouped={}
    for r in signed:grouped.setdefault(r['momentum'],[]).append(r)
    for row in plain:
        rr=grouped[row['momentum']]
        cc=[coefficients(gauge_projectors(g,r['momentum'],r['point'],nf)) for r in rr]
        b=coefficients(projectors(g,row['momentum'],row['point']))
        keys=set(b)
        for c in cc:keys.update(c)
        keys=sorted(keys)
        A=np.array([[c.get(k,0.) for c in cc] for k in keys])
        y=np.array([b.get(k,0.) for k in keys])
        x=np.linalg.lstsq(A,y,rcond=None)[0]
        binary=(x.real>.5).astype(float)
        residual=float(np.max(abs(A@binary-y)))
        if residual<1e-11 and np.max(abs(x-binary))<1e-10:
            children=[r['id'] for r,z in zip(rr,binary) if z]
        else:children=None
        out.append(dict(parent_id=row['id'],parent_momentum=row['momentum'],parent_point=row['point'],
                        children=children,coefficient_residual=residual))
    return out
