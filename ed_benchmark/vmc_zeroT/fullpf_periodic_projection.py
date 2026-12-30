"""Exact subgroup quotient and lifting of a periodic72 Pfaffian.

A quotient is valid only while the intrinsic base lies in the trivial
representation of the supercell translation subgroup. Never use it after
untying the pairing matrix.
"""
import numpy as np
from fullpf_symmetry import Sector


def periodic_trial(full,cfg):
    from run_unrestricted_vmc import make_trial
    opt=dict(cfg,geometry='periodic72',trial_kind='periodic72',random_kind=cfg.get('periodic_random_kind','pair'))
    p=make_trial(full.g,full.nf,opt)
    if not np.array_equal(p.jmats,full.jmats) or not np.array_equal(p.bmats,full.bmats):
        raise ValueError('Periodic and full Jastrow/backflow layouts differ')
    return p


def lift(full,p,theta):
    return full.pack(*p.unpack(theta))


def restrict(full,p,theta,tol=1.e-11):
    """Recover tied coordinates and refuse a nonperiodic expanded state."""
    tp=p.pack(*full.unpack(theta))
    rebuilt=lift(full,p,tp)
    err=np.linalg.norm(rebuilt-theta)/max(np.linalg.norm(theta),1.e-300)
    if err>tol:
        raise ValueError(f'Expanded PF violates 72-site translations: relative error {err:g}')
    return tp


def supercell_maps(p):
    return [p.g.translate((2*a+2*b,-2*a+4*b)) for a in range(p.l1) for b in range(p.l2)]


def quotient(p,sec):
    """Reduce by right cosets in the actual projector's group of actions.

    Use only the intersection with H (identity for an unprojected raw
    state). H has trivial character on the tied wavefunction. A character
    incompatible with H kills the projected state and is rejected.
    """
    if getattr(sec,'gauge_mask',None) is not None:
        from fullpf_gauge_symmetry import signed_quotient
        return signed_quotient(sec,p,'pfaffian')
    g=p.g
    lookup={tuple(m):i for i,m in enumerate(sec.forward)}
    H=[]
    for h in supercell_maps(p):
        if tuple(h) in lookup:
            H.append(h)
    if not H or len({tuple(h) for h in H})!=len(H):
        raise ValueError('Invalid supercell subgroup intersection')
    if len(H)==1:
        return sec
    selected=[];coeff=[];seen=set()
    for i,m in enumerate(sec.forward):
        if i in seen:
            continue
        orbit=sorted({lookup[tuple(m[h])] for h in H})
        if len(orbit)!=len(H) or i not in orbit or seen.intersection(orbit):
            raise ValueError('Non-disjoint symmetry cosets')
        if not np.allclose(sec.coeff[orbit],sec.coeff[i],rtol=1.e-11,atol=1.e-13):
            raise ValueError('Requested momentum/character is incompatible with zero supercell momentum')
        seen.update(orbit);selected.append(i);coeff.append(sec.coeff[orbit].sum())
    if len(seen)!=len(sec.coeff):
        raise ValueError('Incomplete quotient')
    return Sector(sec.forward[selected].copy(),sec.inverse[selected].copy(),np.asarray(coeff),
                  sec.real,sec.q,sec.point,sec.angle)


def release_perturbation(full,p,theta,amplitude,seed):
    """Lift exactly, then perturb only directions perpendicular to tied F.

    No changes to Jastrow/backflow. Reproducible relative norm of the pairing
    matrix perturbation. An exactly symmetric starting point otherwise has
    no first-order projected gradient in the broken-supercell directions.
    """
    if not np.isfinite(amplitude) or amplitude<0:
        raise ValueError('Release jitter must be finite and nonnegative')
    restrict(full,p,theta)
    if not amplitude or p.norb==full.norb:
        return theta.copy(),0.
    rng=np.random.default_rng(seed)
    noise=rng.normal(size=full.norb)+1j*rng.normal(size=full.norb)
    noise-=p.expand@((p.expand.T@noise)/p.orbit_counts)
    f,v,eta=full.unpack(theta)
    norm=np.linalg.norm(f[full.upper])
    noise*=amplitude*norm/max(np.linalg.norm(noise),1.e-300)
    f[full.upper]+=noise
    f[full.upper[1],full.upper[0]]=-f[full.upper]
    return full.pack(f,v,eta),float(np.linalg.norm(noise)/max(norm,1.e-300))
