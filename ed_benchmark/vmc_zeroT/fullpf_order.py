"""Number-conserving pairing and momentum diagnostics for the full Pfaffian.

The measured operator subspace is explicit. Each Q block is a variational
compression of the two-particle density matrix, even for an inhomogeneous
state. No translation symmetry of the wavefunction is assumed.
"""
from pathlib import Path
import time
import numpy as np
from fullpf_seeds import AB, NNN, spectrum
from quarter_sdw_vmc import W, SY


def layout(g, basis='ab'):
    """Orthonormal unordered physical bonds with a unique orientation."""
    if basis not in ('ab', 'extended'):
        raise ValueError('Unknown pair basis')
    labels = [(a, b, dx, dy) for dx,dy in AB for a in range(3) for b in range(3,6)]
    if basis == 'extended':
        labels += [(sub+i, sub+j, 0, 0) for sub in (0,3) for i in range(3) for j in range(i+1,3)]
        labels += [(sub+i, sub+j, dx, dy) for sub in (0,3) for dx,dy in NNN
                   for i in range(3) for j in range(3)]
    # Integer quotient keys avoid floating point equivalence tests.
    m = g.M
    adj = np.array([[m[1,1], -m[0,1]], [-m[1,0], m[0,0]]])
    nc = g.num_cells
    def key(r):
        return tuple((adj@r) % nc)
    cells = {key(r):i for i,r in enumerate(g.reps)}
    dr = np.array([[cells[key(np.subtract(r, t))] for t in g.reps] for r in g.reps])
    bonds = np.array([[(6*i+a, 6*cells[key(np.add(r, (dx,dy)))]+b) for a,b,dx,dy in labels]
                      for i,r in enumerate(g.reps)], dtype=np.int64)
    flat = np.sort(bonds.reshape(-1, 2), axis=1)
    if np.any(flat[:,0] == flat[:,1]) or len(np.unique(flat, axis=0)) != len(flat):
        raise ValueError('Aliased pair bonds on this torus. Use ab or a larger torus.')
    return bonds, dr, labels


def distances(g, bonds):
    """Exact minimum image in the torus basis. Exclude overlapping supports."""
    a = g.B@np.linalg.inv(g.M)
    origin = g.reduce((0,0))[0]
    radial, far = [], []
    inv = np.linalg.inv(g.B)
    for i, rep in enumerate(g.reps):
        x = a@rep
        y = inv@x
        best = np.linalg.norm(x-g.B@np.rint(y))
        # All windings with smaller residual lie in this bounded box.
        bound = np.ceil(best*np.linalg.norm(inv, axis=1)+1).astype(int)
        ij = np.mgrid[-bound[0]:bound[0]+1, -bound[1]:bound[1]+1].reshape(2,-1)
        radial.append(np.linalg.norm(x[:,None]-g.B@(ij+np.rint(y)[:,None]), axis=0).min())
        far.append(not np.intersect1d(bonds[i], bonds[origin]).size)
    radial = np.asarray(radial)
    return radial, np.asarray(far) & (radial >= .75*radial.max()-1.e-10)


def reference_accumulate(p, samples, origins, bonds, differences, spatial=None):
    """Independent slow path. Use explicit sorted Fock operators and full logs."""
    from unrestricted_observables import transition
    nc, nb = bonds.shape[:2]
    rho, pair = np.zeros((nc,6,6),complex), np.zeros((nc,nb,nb),complex)
    for b, x in enumerate(samples):
        base = p.logpsi(x[None])[0]
        filled = set(x.tolist())
        targets, coeff, entries = [], [], []
        def flush():
            if targets:
                values = np.exp((p.logpsi(np.array(targets))-base).conj())*coeff
                for value, (out, idx, site_indices) in zip(values, entries):
                    out[idx] += value
                    if spatial is not None and site_indices is not None:
                        spatial[site_indices] += value
                targets.clear()
                entries.clear()
                coeff.clear()
        def update(ops, out, idx, site_indices=None):
            y, sign, valid = transition(x[None], ops)
            if valid[0]:
                targets.append(y[0])
                coeff.append(sign[0])
                entries.append((out, idx, site_indices))
            if len(targets) >= 128:
                flush()
        for t in origins[b]:
            for c in range(nc):
                d = differences[c,t]
                for col in range(6):
                    if 6*t+col in filled:
                        for row in range(6):
                            update([('+',6*c+row),('-',6*t+col)], rho, (d,row,col), (6*c+row,6*t+col))
                for col, (i,j) in enumerate(bonds[t]):
                    if i in filled and j in filled:
                        for row, (k,l) in enumerate(bonds[c]):
                            update([('+',l),('+',k),('-',i),('-',j)], pair, (d,row,col))
        flush()
    return pair/origins.size, rho/origins.size


def _fourier(phases, blocks):
    n = blocks.shape[-1]
    a = (phases@blocks.reshape(len(phases), -1)).reshape(-1,n,n)
    return .5*(a+a.conj().swapaxes(-2,-1))


def _errors(x):
    return np.std(x, axis=0, ddof=1)/np.sqrt(len(x))


def _flavors(v):
    # Coefficients of P=sum v_ij c_i c_j in the aligned E basis. The
    # transpose on the left is intentional for annihilator coefficients.
    blocks = v[:27].reshape(3,3,3)
    a = W.T@blocks@(W@SY)
    weights = np.array([np.linalg.norm((a[:,0,1]-a[:,1,0])/np.sqrt(2))**2,
                        np.linalg.norm((a[:,0,1]+a[:,1,0])/np.sqrt(2))**2,
                        np.linalg.norm(a[:,0,0])**2, np.linalg.norm(a[:,1,1])**2])
    return dict(zip(('aligned_antisymmetric','aligned_symmetric_0','aligned_pp','aligned_mm'),
                    weights.tolist()), ab_high_orbital=float(max(0.,np.linalg.norm(blocks)**2-weights.sum())),
                outside_ab=float(np.linalg.norm(v[27:])**2))


def fixed_projections(pair, phases, q, far):
    """Predeclared A-B channels, with no eigenvector selection or new sampling."""
    from ruby_did_vmc import form_factors
    matrices = {'antisymmetric': np.array([[0,1],[-1,0]])/np.sqrt(2),
                'symmetric_0': np.array([[0,1],[1,0]])/np.sqrt(2),
                'pp': np.diag([1.,0.]), 'mm': np.diag([0.,1.])}
    vectors, labels = [], []
    for flavor, matrix in matrices.items():
        site = W.conj()@matrix@(W@SY).conj().T
        for direction in ('s','d+','d-','dxy','dx2y2'):
            f = form_factors(direction)/np.sqrt(3)
            vectors.append((f[:,None,None]*site).ravel())
            labels.append((flavor,direction))
    waves = np.asarray(vectors)
    projected = np.einsum('ai,cdij,aj->cda', waves.conj(), pair[:,:,:27,:27], waves, optimize=True)
    lambdas = (phases@projected).real
    means, errors = lambdas.mean(0), _errors(lambdas)
    if np.any(far):
        tail = (phases[:,far]@projected[:,far,:]).real/np.sum(far)
        tail_mean, tail_error = tail.mean(0), _errors(tail)
    return [dict(q1=k[0],q2=k[1],flavor=flavor,direction=direction,
                 projected_expectation=means[i,j],m2=means[i,j]/len(q),m2_error=errors[i,j]/len(q),
                 far=tail_mean[i,j] if far.any() else None,
                 far_error=tail_error[i,j] if far.any() else None)
            for i,k in enumerate(q) for j,(flavor,direction) in enumerate(labels)]


def analyze(g, pair, rho, basis='ab', spatial=None):
    """Fit on whole independent chains, then evaluate the same (Q,v) on holdout.

    pair[c,d,a,b] averages over sampled ket origins T, with R=T+d. No
    multiple-testing correction is needed for the one prespecified holdout
    statistic as long as the holdout is never used in choosing the mode.
    """
    if len(pair) < 4 or len(pair) != len(rho):
        raise ValueError('Pair diagnostics need at least four independent chains')
    if not np.isfinite(pair).all() or not np.isfinite(rho).all():
        raise FloatingPointError('Nonfinite pair or one-body estimator')
    bonds, dr, labels = layout(g, basis)
    q, e, u, _ = spectrum(g)
    nc = g.num_cells
    phases = np.exp(2j*np.pi*q@np.asarray(g.reps).T)
    split = len(pair)//2
    train = _fourier(phases, pair[:split].mean(0))
    all_q = _fourier(phases, pair.mean(0))
    values, vectors = np.linalg.eigh(train)
    peak = int(np.argmax(values[:,-1]))
    v = vectors[peak,:,-1].copy()
    v *= np.exp(-1j*np.angle(v[np.argmax(abs(v))]))
    lam = np.linalg.eigvalsh(all_q)
    modes = vectors[:,:,-1]
    # One evaluation per independent chain. Do not use samples as iid.
    test = np.array([np.einsum('qi,qij,qj->q',modes.conj(),_fourier(phases,b),modes).real
                     for b in pair[split:]])
    checked, errors = test.mean(0), _errors(test)
    radius, far = distances(g, bonds)
    tail = np.einsum('i,cdij,j->cd', v.conj(), pair[split:], v)*phases[peak]
    # The real part of the symmetrized shell average is the physical statistic.
    tail_mean = tail.real[:,far].mean(1) if far.any() else None
    spectrum_rows = [dict(q1=k[0],q2=k[1],lambda1=lam[i,-1],lambda2=lam[i,-2],
                          lambda1_per_cell=lam[i,-1]/nc,lambda1_train=values[i,-1],
                          heldout=test[:,i].mean(),heldout_error=errors[i],selected=i==peak)
                     for i,k in enumerate(q)]
    radial_rows = [dict(d1=r[0],d2=r[1],distance=radius[i],far=far[i],
                        demodulated_real=tail[:,i].real.mean(),error=_errors(tail[:,i].real),
                        demodulated_imag=tail[:,i].imag.mean()) for i,r in enumerate(g.reps)]
    mode_rows = [dict(site_a=a,site_b=b,dx=dx,dy=dy,real=z.real,imag=z.imag,weight=abs(z)**2)
                 for (a,b,dx,dy),z in zip(labels,v)]
    rhok = np.array([_fourier(phases, r) for r in rho])
    nk = np.trace(rhok,axis1=-1,axis2=-2).real
    band = np.einsum('kib,ckij,kjb->ckb', u, rhok, u.conj()).real
    k_rows = [dict(k1=k[0],k2=k[1],n_k=nk[:,i].mean(),error=_errors(nk[:,i]),
                   **{f'band_{b}':band[:,i,b].mean() for b in range(6)},
                   **{f'band_{b}_error':_errors(band[:,i,b]) for b in range(6)},
                   **{f'epsilon_{b}':e[i,b] for b in range(6)}) for i,k in enumerate(q)]
    summary = dict(sc_basis=basis,sc_modes=len(labels),sc_q1=q[peak,0],sc_q2=q[peak,1],
                   sc_heldout_chains=len(test),sc_discovery_chains=split,
                   sc_lambda_max=float(lam[:,-1].max()),sc_lambda_per_cell=float(lam[:,-1].max()/nc),
                   sc_lambda_cv=checked[peak],sc_lambda_cv_error=errors[peak],
                   sc_m2_cv=checked[peak]/nc,sc_m2_cv_error=errors[peak]/nc,
                   sc_far_cv=None if tail_mean is None else tail_mean.mean(),
                   sc_far_cv_error=None if tail_mean is None else _errors(tail_mean),
                   sc_far_displacements=int(far.sum()),sc_mode_weights=_flavors(v),
                   sc_status='finite_size_only',nk_sum=nk.sum(1).mean(),nk_sum_error=_errors(nk.sum(1)))
    if spatial is not None:
        from fullpf_vertex import vertex
        values,normal,connected = vertex(spatial[split:],bonds,dr,v,phases[peak],tail,far)
        summary.update(values)
        for row,norm,conn in zip(radial_rows,normal,connected):
            row.update(wick_real=norm,vertex_real=conn)
    projections = fixed_projections(pair, phases, q, far)
    return summary, dict(pair_spectrum=spectrum_rows,pair_mode=mode_rows,pair_projections=projections,
                         pair_distance=radial_rows,momentum_occupation=k_rows), v


def _inputs(trial,occ,chains,origins,rng_seed,basis):
    if len(occ) % chains or chains < 4 or origins < 1:
        raise ValueError('Use whole frames, >=4 independent chains and >=1 pair origin')
    g = trial.g
    bonds, dr, labels = layout(g, basis)
    rng = np.random.default_rng(rng_seed)
    count = min(origins, g.num_cells)
    ids = np.array([rng.choice(g.num_cells,count,replace=False) for _ in occ])
    spatial = np.zeros((chains,g.Ns,g.Ns),complex)
    return bonds,dr,labels,count,ids,spatial


class JointOrder:
    """Chain-private destinations for exact, simultaneous pair and LC/CO data."""
    def __init__(self,trial,occ,chains,origins,rng_seed,basis):
        self.inputs = _inputs(trial,occ,chains,origins,rng_seed,basis)
        nc,nb = self.inputs[0].shape[:2]
        self.pair = np.zeros((chains,nc,nb,nb),complex)
        self.rho = np.zeros((chains,nc,6,6),complex)
        self.ready = False

    def buffers(self,i):
        if self.ready:
            raise ValueError('Joint measurements already finalized')
        bonds,dr,_,_,ids,spatial = self.inputs
        return (ids[i::len(self.pair)].copy(),bonds,dr,spatial[i],self.pair[i],self.rho[i])

    def finish(self):
        if self.ready:
            raise ValueError('Joint measurements already finalized')
        size = self.inputs[4].size//len(self.pair)
        self.pair /= size
        self.rho /= size
        self.ready = True


def measure(trial, theta, occ, out, chains, origins, rng_seed, basis, progress=None, mixed=None, projection=None, joint=None):
    if projection is not None and getattr(projection.sector,'gauge_mask',None) is not None and np.any(projection.sector.gauge_mask):
        raise ValueError('Gauge-compensated pair and intertriangle maps are not yet implemented; use LC/CO/CDW competition-only')
    """Each random origin is uniform. Every relative displacement is retained."""
    from run_unrestricted_vmc import write_csv, write_json
    tic = time.perf_counter()
    g = trial.g
    if joint is not None:
        if mixed is not None or projection is None or projection.probes or not joint.ready:
            raise ValueError('Require completed, exact projected joint measurements')
        bonds,dr,labels,count,ids,spatial = joint.inputs
        pair,rho = joint.pair,joint.rho
    else:
        bonds,dr,labels,count,ids,spatial = _inputs(trial,occ,chains,origins,rng_seed,basis)
        p = trial.prepare(theta)
        if trial.kernel_backend == 'numba' and trial.amplitude_kernel == 'cached':
            from fullpf_kernels import parameters, _map
            from fullpf_measure_kernels import accumulate
            s = parameters(p)
            def run(i,raw=None):
                chain_ids = ids[i::chains].copy()
                args = (s,occ[i::chains].copy(),chain_ids,bonds,dr,spatial[i],raw)
                result = (accumulate(*args) if projection is None else
                          projection.accumulate(i,p.jconstant,*args))
                if raw is not None:
                    raw /= chain_ids.size
                return result
            if mixed is None:
                blocks = _map(run,list(range(chains)),trial.pf_threads)
            else:
                from fullpf_mixed import MixedOrder
                mixed = MixedOrder(g,bonds,dr,labels,chains,trial.pf_threads,mixed)
                blocks = mixed.accumulate(run,chains)
        else:
            if projection is not None:
                raise ValueError('Projected order measurements require compiled kernels')
            if mixed is not None:
                raise ValueError('Origin-resolved pair measurement needs the compiled kernel')
            blocks = [reference_accumulate(p, occ[i::chains], ids[i::chains], bonds, dr, spatial[i])
                      for i in range(chains)]
        pair, rho = map(np.stack, zip(*blocks))
        del blocks
    # The diagonal onsite occupations are available for all origins at no
    # additional wavefunction cost. Enforce the canonical number sum rule.
    origin = g.reduce((0,0))[0]
    spatial *= g.num_cells*chains/ids.size
    for i in range(chains):
        x = occ[i::chains]
        diag = np.bincount((x % 6).ravel(), minlength=6)/(len(x)*g.num_cells)
        np.fill_diagonal(rho[i,origin], diag)
        spatial[i] = .5*(spatial[i]+spatial[i].conj().T)
        np.fill_diagonal(spatial[i],np.bincount(x.ravel(),minlength=g.Ns)/len(x))
    summary, tables, v = analyze(g, pair, rho, basis,spatial)
    if not np.isclose(summary['nk_sum'],trial.nf,atol=1.e-8,rtol=0.):
        raise FloatingPointError('Momentum occupation sum rule failed')
    from fullpf_fermi import characterize
    fermi,shell_tables = characterize(g,trial.nf,spatial)
    summary.update(fermi)
    tables.update(shell_tables)
    if mixed is not None:
        summary.update(mixed.write(out,spatial))
    if projection is not None:
        summary.update(projection=projection.sector.description(),
                       order_image_probes=projection.probes)
    if joint is not None:
        # Shared matrix work is timed once, in the correlation phase.
        summary['shared_correlation_images'] = True
    summary.update(sc_samples=len(occ), sc_origins_per_sample=count,
                   sc_measurement_seconds=time.perf_counter()-tic)
    for name, rows in tables.items():
        write_csv(Path(out)/(name+'.csv'), rows)
    np.savez_compressed(Path(out)/'pair_blocks.npz', pair=pair, rho=rho, spatial=spatial, reps=g.reps, mode=v,
                        labels=labels, basis=basis, origins=ids, torus=g.M)
    write_json(Path(out)/'pair_order.json',summary)
    if progress:
        progress(len(occ),len(occ),'mixed pair spectrum and momentum occupations')
    return summary
