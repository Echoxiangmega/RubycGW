"""Partial-projector centered Hamiltonian residual for frozen energy control variates and research estimators.

For Hermitian P,Q with P Q=P and commuting with H,
< P psi | (H-Eref) Q psi >= < P psi | (H-Eref) P psi >,
and likewise replacing the bra by d(P psi). Q need not itself be a projector.  Thus under the projected
Markov distribution the mean and force use (H-Eref) Q psi/P psi.
All raw image nodes are handled by absolute Hpsi fallback. No derivative
is approximated here. Finite sample estimates can have higher variance,
and the usual projected-node caveat for wavefunction derivatives remains.
For self-conjugate TR real projections take the same intrinsic real phase
and interpret the identity in the real Hilbert space. Production training
remains the full exact projected Hamiltonian; only frozen CV is exposed.
"""
import numpy as np
from fullpf_symmetry import Sector,projectors,_points
from fullpf_gauge_symmetry import GaugeSector,point_actions
from fullpf_sector_search import momentum_label
from fullpf_projected_sampler import coherent_logs,intrinsic_log_and_coeff
from fullpf_projected import _fallback

def partial_projector(t,physical,mode,chart=None):
    """Use actual little group at Q, never a Gamma point-group substitute."""
    phase=physical.angle if physical.real else 0.
    if mode=='union':
        # Commuting translation and actual little-group projectors:
        # Q=P_q+P_point-I, so Q-P=-(I-P_q)(I-P_point).
        # Quotient each term first; merge identical spatial/gauge actions.
        entries={}
        for name,weight in [('translation',1.),('point',1.),('identity',-1.)]:
            part=partial_projector(t,physical,name,chart)
            mask=getattr(part,'gauge_mask',np.zeros(len(part.coeff),bool))
            for m,c,sg in zip(part.forward,part.coeff,mask):
                key=(m.tobytes(),bool(sg))
                if key not in entries:entries[key]=[m,0j,bool(sg)]
                entries[key][1]+=weight*c
        chosen=[v for v in entries.values() if abs(v[1])>1e-15]
        fw=np.stack([v[0] for v in chosen]);coeff=np.asarray([v[1] for v in chosen]);mask=np.asarray([v[2] for v in chosen])
        if mask.any():return GaugeSector(fw,np.argsort(fw,axis=1),coeff,mask,physical.real,None,'commuted_union',phase)
        return Sector(fw,np.argsort(fw,axis=1),coeff,physical.real,None,'commuted_union',phase)
    if mode=='identity':
        sec=projectors(t.g,'off','none',physical.real,phase)
    elif mode=='translation':
        mom='off' if physical.q is None else momentum_label(t.g,physical.q)
        sec=projectors(t.g,mom,'none',physical.real,phase)
    elif mode=='point':
        if physical.point.startswith('sg_'):
            fw,coeff,mask=point_actions(t.g,physical.q,physical.point,t.nf)
            if physical.real:coeff=coeff.real*np.exp(1j*phase)
            sec=GaugeSector(fw,np.argsort(fw,axis=1),coeff,mask,physical.real,None,physical.point,phase)
        else:
            fw,coeff=_points(t.g,physical.point,physical.q)
            if physical.real:coeff=coeff.real*np.exp(1j*phase)
            sec=Sector(fw,np.argsort(fw,axis=1),coeff,physical.real,None,physical.point,phase)
    elif mode=='full':sec=physical
    else:raise ValueError(f'Unknown commuted projector {mode}')
    if chart is not None:
        if t.ansatz=='slater':sec=chart.quotient(sec)
        else:
            from fullpf_periodic_projection import quotient
            sec=quotient(chart,sec)
    return sec

def commuted_energy(t,theta,projected,occ,projected_logs,V,Eref,partial,batch=64):
    """Return centered residual plus Eref, with ALL images of Q evaluated.

    The common denominator is the genuine projected amplitude (including
    signed Fock actions and real TR). The numerator uses the same phase
    and raw H psi even where an individual image has zero amplitude.
    """
    if t.ansatz=='slater':
        from slater_projected import image_energy_logs
        def image(p,q,x,V):return image_energy_logs(p,q,x,V)
    else:
        from fullpf_projected import image_energy_logs
        def image(p,q,x,V):return image_energy_logs(p,q,x,V,batch)
    prep=t.prepare(theta)
    qlog,local=image(prep,partial,occ,V)
    return commuted_from_images(t,theta,projected,occ,projected_logs,V,Eref,partial,qlog,local,prep)

def commuted_from_images(t,theta,projected,occ,projected_logs,V,Eref,partial,qlog,local,prep=None):
    """Reuse exact image H/log values when several Q are subsets of one sweep."""
    if prep is None:prep=t.prepare(theta)
    phi=coherent_logs(projected_logs,projected)
    if not np.isfinite(phi).all():raise ValueError('Projected pool includes a node')
    if qlog.shape!=local.shape or qlog.shape!=(len(occ),len(partial.coeff)):raise ValueError('Invalid partial image-energy arrays')
    out=np.zeros(len(occ),complex)
    for i in range(len(occ)):
        scale=phi[i].real;z=0j
        for h in range(len(partial.coeff)):
            c=partial.coeff[h]
            if c==0:continue
            amp=np.exp(qlog[i,h]-scale)
            if np.isfinite(local[i,h]):
                z+=c*amp*(local[i,h]-Eref)
            else:
                log0,c0=intrinsic_log_and_coeff(partial,occ[i],h,qlog[i,h])
                hv,_=_fallback(t,theta,prep,partial.inverse[h,occ[i]],log0,c0,scale,V,False)
                z+=hv-Eref*c*amp
        if partial.real:z=complex(z.real,0.)
        out[i]=Eref+z*np.exp(-1j*phi[i].imag)
    if not np.isfinite(out).all():raise FloatingPointError('Nonfinite commuted projected energy')
    return out


def invariant_translation_subgroups(g,physical,nf):
    """Enumerate exact little-group-invariant subgroups of finite translations.

    Work with actual permutation multiplication/conjugation, not assuming
    a rectangular torus or a particular C3 rotation origin.
    """
    from fullpf_symmetry import translations
    shifts=translations(g);n=len(shifts);lookup={tuple(m):i for i,m in enumerate(shifts)}
    identity=lookup[tuple(np.arange(g.Ns))]
    if physical.point.startswith('sg_'):
        points,pc,pm=point_actions(g,physical.q,physical.point,nf)
    else:
        points,pc=_points(g,physical.point,physical.q);pm=np.zeros(len(pc),bool)
    multiplication=np.array([[lookup[tuple(a[b])] for b in shifts] for a in shifts],np.int64)
    conjugation=np.array([[lookup[tuple(p[s[np.argsort(p)]])] for s in shifts] for p in points],np.int64)
    def close(elements):
        group=set(elements);group.add(identity)
        while True:
            old=len(group);ii=np.asarray(sorted(group),np.int64)
            group.update(conjugation[:,ii].ravel().tolist())
            group.update(multiplication[ii[:,None],ii].ravel().tolist())
            if len(group)==old:return tuple(sorted(group))
    first=(identity,);seen={first};work=[first]
    while work:
        h=work.pop()
        for k in range(n):
            if k in h:continue
            group=close(h+(k,))
            if group not in seen:seen.add(group);work.append(group)
    return [(np.array(h,np.int64),shifts,points,pc,pm) for h in sorted(seen,key=lambda h:(len(h),h))]

def subgroup_projectors(t,physical,chart=None):
    """All exact Q_H=P_H(q) P_little, with P Q_H=P; distinct computed actions."""
    if physical.q is None:raise ValueError('Subgroup hierarchy needs physical momentum')
    rows=[];representations=set()
    for inds,shifts,points,pc,pm in invariant_translation_subgroups(t.g,physical,t.nf):
        tc=np.exp(2j*np.pi*(np.asarray(t.g.reps)[inds]@physical.q))/len(inds)
        fw=np.ascontiguousarray(shifts[inds][:,points].reshape(-1,t.g.Ns))
        coeff=np.outer(tc,pc).ravel();mask=np.tile(pm,len(inds))
        if physical.real:
            if np.max(abs(coeff.imag))>1.e-11:raise ValueError('TR subgroup character not real')
            coeff=coeff.real*np.exp(1j*physical.angle)
        if mask.any():q=GaugeSector(fw,np.argsort(fw,axis=1),coeff,mask,physical.real,physical.q,physical.point,physical.angle)
        else:q=Sector(fw,np.argsort(fw,axis=1),coeff,physical.real,physical.q,physical.point,physical.angle)
        if chart is not None:
            if t.ansatz=='slater':q=chart.quotient(q)
            else:
                from fullpf_periodic_projection import quotient
                q=quotient(chart,q)
        # Different physical subgroups can act identically after exact chart
        # quotient. Do not repeatedly evaluate the same reduced operation.
        sig=tuple(sorted([(m.tobytes(),bool(sg),round(c.real,13),round(c.imag,13)) for m,c,sg in
             zip(q.forward,q.coeff,getattr(q,'gauge_mask',np.zeros(len(q.coeff),bool))) if abs(c)>1.e-14]))
        if sig in representations:continue
        representations.add(sig)
        rows.append(dict(subgroup_size=len(inds),translation_indices=inds.tolist(),images=len(q.coeff),projector=q))
    return rows

def subgroup_pilot(t,theta,physical,computed,occ,logs,weights,chart=None):
    """Cheap wavefunction leakage on a fixed projected pilot; no H calls.

    This ranking does NOT bound finite-sample force variance: the energy
    content of discarded components matters. Test actual residual/forces
    before choosing an optimization route.
    """
    if t.ansatz=='slater':from slater_projected import image_logs
    else:from fullpf_projected_sampler import image_logs
    phi=coherent_logs(logs,computed);weights=np.asarray(weights,float)
    if not np.isfinite(phi).all() or weights.shape!=(len(occ),) or np.any(weights<0) or not np.isclose(weights.sum(),1.):
        raise ValueError('Need a normalized projected pilot without nodes')
    tags={(m.tobytes(),bool(sg)):i for i,(m,sg) in enumerate(zip(computed.forward,getattr(computed,'gauge_mask',np.zeros(len(computed.coeff),bool))))}
    prep=t.prepare(theta);out=[]
    for row in subgroup_projectors(t,physical,chart):
        q=row['projector'];keys=[(m.tobytes(),bool(sg)) for m,sg in zip(q.forward,getattr(q,'gauge_mask',np.zeros(len(q.coeff),bool)))]
        reused=all(k in tags for k in keys)
        ell=logs[:,[tags[k] for k in keys]] if reused else image_logs(prep,q,occ)
        qphi=coherent_logs(ell,q)
        ratio=np.exp(qphi-phi)
        leak=float(weights@abs(ratio-1.)**2)
        out.append(dict(row,leakage=leak,reused_full_logs=reused))
    return sorted(out,key=lambda r:(r['images'],r['leakage'],r['subgroup_size']))
