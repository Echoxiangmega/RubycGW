"""Finite-torus occupation and k-to-k+Q coherence without translation assumptions.

Usage: python fullpf_fermi.py RUN --output NEW_DIRECTORY
RUN is a saved spinless Pfaffian measurement including the per-chain
one-body matrix 'spatial'. All energies below refer to the bare spectrum.
"""
import argparse
import json
from pathlib import Path

import numpy as np



def _error(v):
    return float(np.std(v,ddof=1)/np.sqrt(len(v)))


def _group_rows(q,e,band,nf):
    """Trace each degenerate eigenspace before estimating errors.

    The global grouping uses all k and includes valley degeneracies. Only
    the local traces carry a momentum label. At a partial shell the bare
    reference fixes its total population, not how the levels are filled.
    """
    eps = e.ravel()
    values = band.reshape(len(band),-1)
    tol = 1.e-11*max(1.,np.max(abs(eps)))
    mu = np.sort(eps)[nf-1]
    # Prioritize the Fermi shell, using the same tolerance as seed construction.
    groups = []
    for region,mask in enumerate((eps<mu-tol,np.abs(eps-mu)<=tol,eps>mu+tol)):
        ids = np.flatnonzero(mask)
        ids = ids[np.argsort(eps[ids],kind='stable')]
        if region==1:
            # Both extremes may lie within tol of mu but >tol apart.
            groups.append(ids)
            continue
        while len(ids):
            n = int(np.searchsorted(eps[ids],eps[ids[0]]+tol,side='right'))
            groups.append(ids[:n])
            ids = ids[n:]
    rows,local,per_level = [],[],[]
    count = 0
    lower,upper,edge = None,None,None
    for j,ids in enumerate(groups):
        pop = values[:,ids].sum(1)
        n = len(ids)
        ref = min(n,max(0,nf-count))
        if ref==n:
            lower = j
        elif ref==0 and upper is None:
            upper = j
        if count<nf<=count+n:
            edge = j
        count += n
        per_level.append(pop/n)
        energy = float(np.mean(eps[ids]))
        rows.append(dict(shell=j,energy=energy,degeneracy=n,bare_particles=ref,
                         occupation=float(pop.mean()),error=_error(pop),
                         per_level=float(pop.mean()/n),per_level_error=_error(pop)/n))
        for k in np.unique(ids//6):
            sub = ids[ids//6==k]
            projected = values[:,sub].sum(1)
            local.append(dict(shell=j,k1=q[k,0],k2=q[k,1],energy=energy,
                              bands=' '.join(str(b) for b in sorted(sub%6)),degeneracy=len(sub),
                              occupation=float(projected.mean()),error=_error(projected)))
    start = rows[edge]
    out = dict(nk_open_shell=start['bare_particles']<start['degeneracy'],
               nk_boundary_shell=edge,nk_boundary_energy=start['energy'],
               nk_boundary_capacity=start['degeneracy'],nk_boundary_bare_particles=start['bare_particles'],
               nk_boundary_occupation=start['occupation'],nk_boundary_error=start['error'],
               nk_full_shell=lower,nk_empty_shell=upper,nk_contrast=None,nk_contrast_error=None,
               nk_contrast_delta_e=None)
    if lower is not None and upper is not None:
        # Joint errors retain the covariance due to fixed total number.
        diff = per_level[lower]-per_level[upper]
        out.update(nk_contrast=float(diff.mean()),nk_contrast_error=_error(diff),
                   nk_contrast_delta_e=rows[upper]['energy']-rows[lower]['energy'])
    return out,rows,local


def _jack_error(deleted):
    """Delete one whole chain. Sum correlated channels before this call."""
    return np.std(deleted,axis=0)*np.sqrt(len(deleted)-1)


def _cross_stats(incident):
    """incident[i] sums Re <chain i, chain j> over all j != i."""
    m = len(incident)
    if m<3:
        raise ValueError('Need at least three chains for the jackknife')
    total = incident.sum(axis=0)
    deleted = (total-2.*incident)/((m-1)*(m-2))
    return total/(m*(m-1)),deleted


def _cross_power(samples):
    """Unbiased norm squared of the mean via cross-chain inner products."""
    z = samples.reshape(len(samples),-1)
    diag = np.einsum('ij,ij->i',z.real,z.real)+np.einsum('ij,ij->i',z.imag,z.imag)
    power,deleted = _cross_stats((z@z.sum(0).conj()).real-diag)
    return float(power),float(_jack_error(deleted))


def _transform(site,phase):
    """Transform the two cell indices, leaving both orbital indices intact."""
    nc = len(phase)
    first = (phase@site.reshape(nc,-1)).reshape(nc,6,nc,6)
    return np.einsum('iajb,kj->iakb',first,phase.conj(),optimize=True)


def characterize(g,nf,spatial):
    """G_ij=<c_i^dagger c_j>. Work in the original six-site primitive basis."""
    m,nc = len(spatial),g.num_cells
    if m<3 or spatial.shape!=(m,g.Ns,g.Ns) or not 0<nf<g.Ns:
        raise ValueError('Need at least three one-body chain matrices and 0 < Nf < Ns')
    if not np.allclose(spatial.trace(axis1=1,axis2=2),nf,atol=1.e-8,rtol=0.):
        raise ValueError('Invalid one-body matrix or fixed-particle-number trace')
    from fullpf_seeds import spectrum
    q,e,u,_ = spectrum(g)
    phase = np.exp(2j*np.pi*q@np.asarray(g.reps).T)/np.sqrt(nc)
    keys = np.rint(q*nc).astype(int)%nc
    index = {tuple(x):i for i,x in enumerate(keys)}
    targets = np.array([[index[tuple(y)] for y in (keys+key)%nc] for key in keys])
    # Transform the chain sum once. Only a single chain matrix, its diagonal
    # k blocks and the cross-chain sums for each Q are needed at a time.
    summed = _transform(spatial.sum(0,dtype=np.complex128),phase)
    diagonal = np.empty((m,nc,6,6),complex)
    incident = np.empty((m,nc))
    for i,site in enumerate(spatial):
        if not np.isfinite(site).all():
            raise ValueError('Invalid one-body matrix or fixed-particle-number trace')
        if not np.allclose(site,site.conj().T,atol=1.e-10,rtol=1.e-10):
            raise ValueError('Non-Hermitian one-body matrix')
        block = _transform(site,phase)
        diagonal[i] = np.einsum('kikj->kij',block)
        other = summed-block
        by_pair = (np.einsum('iajb,iajb->ij',block.real,other.real)
                   +np.einsum('iajb,iajb->ij',block.imag,other.imag))
        incident[i] = by_pair[np.arange(nc),targets].sum(1)
    band = np.einsum('kib,ckij,kjb->ckb',u,diagonal,u.conj(),optimize=True).real
    if not np.allclose(band.sum((1,2)),nf,atol=1.e-8,rtol=0.):
        raise FloatingPointError('Band trace failed')
    out,rows,local = _group_rows(q,e,band,nf)
    power,deleted = _cross_stats(incident/nf)
    errors = _jack_error(deleted)
    transfers = [dict(q1=k[0],q2=k[1],coherence=float(value),error=float(error))
                 for k,value,error in zip(q,power,errors)]
    nonzero = np.any(keys!=0,axis=1)
    out.update(nk_one_body_purity=float(power.sum()),
               nk_one_body_purity_error=float(_jack_error(deleted.sum(1))),
               nk_nonzero_q_coherence=float(power[nonzero].sum()),
               nk_nonzero_q_coherence_error=float(_jack_error(deleted[:,nonzero].sum(1))),
               nk_status='finite_size_only')
    return out,dict(fermi_shells=rows,momentum_subspaces=local,momentum_coherence=transfers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    from run_unrestricted_vmc import geometry,write_json,write_csv
    cfg = json.loads((a.run/'config.json').read_text())
    g,nf = geometry(cfg)
    with np.load(a.run/'pair_blocks.npz',allow_pickle=False) as z:
        if ('spatial' not in z or not np.array_equal(z['reps'],g.reps)
                or not np.array_equal(z['torus'],g.M)):
            p.error('Need spatial matrices on the same torus. Remeasure from the saved parameters.')
        summary,tables = characterize(g,nf,z['spatial'])
    a.output.mkdir(parents=True,exist_ok=False)
    for name,rows in tables.items():
        write_csv(a.output/(name+'.csv'),rows)
    write_json(a.output/'fermi_summary.json',dict(summary,Ns=g.Ns,Nf=nf,V=cfg['V'],
               t=cfg['t'],t1=cfg['t1'],t2=cfg['t2'],seed=cfg['seed']))
    print((a.output/'fermi_summary.json').read_text())


if __name__=='__main__':
    main()
