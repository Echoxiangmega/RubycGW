"""Physical quantum-number labels and independent symmetry-overlap checks."""
import numpy as np
from fullpf_projected_sampler import image_logs, coherent_logs
from unrestricted_ansatz import block_error


def diagnose(t,theta,sector,occ,logs,chains):
    g = t.g
    prep = t.prepare(theta)
    base = coherent_logs(logs,sector)
    result = dict(particle_number=t.nf,fermion_parity=(-1)**t.nf,
                  sector=sector.description(),unitary_checks={})
    q = sector.q
    result['momentum_q'] = None if q is None else q.tolist()
    result['point_irrep'] = sector.point
    diagnostics = result['unitary_checks']
    # Independently re-evaluate each distinct transformed orbit. If two
    # checks visit the SAME permutations in a different order, the signed
    # amplitudes can be shared. Never replace a check by its target phase.
    distinct,restore = np.unique(occ,axis=0,return_inverse=True)
    restore = restore.reshape(-1)
    previous = {}
    def check(name,p,target=None,signs=None):
        # Pull back in original particle slots, never sort: Fock sign included.
        keys = [m.tobytes() for m in np.asarray(p[sector.forward],np.int64)]
        if previous and all(k in previous['index'] for k in keys):
            order = [previous['index'][key] for key in keys]
            transformed = np.empty(len(distinct),complex)
            for start in range(0,len(distinct),256):
                sl = slice(start,start+256)
                transformed[sl] = coherent_logs(
                    np.ascontiguousarray(previous['logs'][sl][:,order]),sector)
        else:
            previous.clear()
            fresh = image_logs(prep,sector,np.argsort(p)[distinct])
            previous.update(index={key:i for i,key in enumerate(keys)},logs=fresh)
            transformed = coherent_logs(fresh,sector)
        ratios = np.exp(transformed[restore]-base)
        if signs is not None:
            ratios *= np.prod(signs[np.argsort(p)[occ]],axis=1)
        z = ratios.mean()
        info = dict(overlap_real=float(z.real),overlap_imag=float(z.imag),
                    overlap_real_error=block_error(ratios.real,chains),
                    overlap_imag_error=block_error(ratios.imag,chains))
        if target is not None:
            info.update(target_real=float(target.real),target_imag=float(target.imag),
                        sampled_residual_rms=float(np.sqrt(np.mean(abs(ratios-target)**2))),
                        # The overlap identity includes any weight outside the sampled support.
                        norm_residual_squared_estimate=float(2-2*np.real(np.conj(target)*z)))
        diagnostics[name] = info
        return z
    def imposed_character(p):
        # Use the actual operator coefficients instead of guessing the
        # meaning of an irrep label at a generic momentum. A central
        # multidimensional projector need not have a scalar character.
        lookup={tuple(m):c for m,c in zip(sector.forward,sector.coeff)}
        qcoeff=np.array([lookup.get(tuple(p[m]),0.) for m in sector.forward])
        coeff=np.asarray(sector.coeff)
        active=abs(coeff)>1e-12
        if not np.any(active):return None
        # U_p P = lambda P iff its support is closed and the ratio is constant.
        if any(tuple(p[m]) not in lookup for m,c in zip(sector.forward,coeff) if abs(c)>1e-12):return None
        ratios=coeff[active]/qcoeff[active] if np.all(abs(qcoeff[active])>1e-12) else None
        if ratios is None or np.max(abs(ratios-ratios[0]))>1e-9:return None
        return complex(ratios[0])
    for a in range(2):
        dr = np.eye(2,dtype=int)[a]
        check('T'+str(a+1),g.translate(dr),None if q is None else np.exp(-2j*np.pi*q[a]))
    r = g.symmetry(g._rotation(120))
    if r is not None:
        target=imposed_character(r)
        m=next((i for i in (-1,0,1) if target is not None and abs(target-np.exp(2j*np.pi*i/3))<1e-9),None)
        z = check('C3',r,None if m is None else np.exp(2j*np.pi*m/3))
        zz = check('C3_squared',r[r],None if m is None else np.exp(4j*np.pi*m/3))
        result['C3_weights'] = {str(k):float((1+np.exp(-2j*np.pi*k/3)*z+
                                              np.exp(-4j*np.pi*k/3)*zz).real/3)
                                for k in (-1,0,1)}
        result['C3_m'] = m
    mirror = g.symmetry(g._mirror(0))
    if mirror is not None:
        target=imposed_character(mirror)
        parity=next((i for i in (1,-1) if target is not None and abs(target-i)<1e-9),None)
        check('mirror0',mirror,None if parity is None else complex(parity))
        result['mirror0_parity'] = parity
    # C6/C2 are ordinary symmetries for equal hoppings, or may be
    # gauge-compensated symmetries for opposite signs. These are diagnostics,
    # not quantum numbers imposed by this projector.
    for order in (6,2):
        label = 'C'+str(order)
        rotation = g._rotation(360/order)
        p = g.symmetry(rotation)
        signs = None
        if p is None and np.isclose(g.t['t1'],-g.t['t2']):
            gauge = g.signed_symmetry(rotation)
            if gauge is not None:
                p,signs = gauge
                label = 'gauge_'+label
        if p is None:
            continue
        z = check(label,p,signs=signs)
        power = np.ones(g.Ns,int)
        perm = np.arange(g.Ns)
        for _ in range(order):
            if signs is not None:
                power *= signs[perm]
            perm = p[perm]
        if np.array_equal(perm,np.arange(g.Ns)) and np.all(power==power[0]):
            phase = int(power[0])**t.nf
            values = np.exp(1j*(2*np.pi*np.arange(order)+(0 if phase==1 else np.pi))/order)
            best = values[np.argmin(abs(values-z))]
            diagnostics[label].update(power_phase=phase,
                closest_eigenvalue_real=float(best.real),closest_eigenvalue_imag=float(best.imag),
                distance_to_closest_eigenvalue=float(abs(z-best)),
                note='Measured, not imposed by the selected projector')
    # Spinless TR is antiunitary (T^2=+1), not a unitary +/- quantum number.
    tr = np.exp(base.conj()-base)
    z = tr.mean()
    result['time_reversal'] = dict(projected=sector.real,T_squared=1,
        overlap_real=float(z.real),overlap_imag=float(z.imag),overlap_abs=float(abs(z)),
        real_gauge_residual_rms=float(np.sqrt(np.mean(abs(tr-1)**2))) if sector.real else None,
        note='Overlap phase is gauge dependent; modulus 1 means invariant up to phase. No spin quantum number in spinless model.')
    return result
