"""Common normalized LC/CO/CDW diagnostics for raw and symmetry-restored VMC."""
import numpy as np
from pseudospin_co_observables import charge_pseudospin_vertices
from unrestricted_ansatz import block_error


def competition(trial, density, nn, triangles, jm, jj, out, ev=None,
                accumulator=None, chains=1):
    from run_unrestricted_vmc import write_csv
    g = trial.g
    nt = 2*g.num_cells
    # The current operator is the three-bond average, eigenvalues +/-t/sqrt(3)
    # in the triangle E doublet. The density Pauli vertices have +/-1 there.
    t = abs(g.t['t'])
    if t == 0:
        return {'competition_status':'undefined dimensionless LC for t=0'}
    order = np.argsort([min(lp) for lp in triangles])
    jscale = t/np.sqrt(3.)
    jmean = jm[order]/jscale
    jmat = jj[np.ix_(order,order)]/jscale**2
    co = charge_pseudospin_vertices(g).reshape(2*nt,g.Ns)
    co_mean = co@density
    co_mat = co@nn@co.T
    nvert = np.zeros((nt,g.Ns))
    for h in range(nt):
        nvert[h,3*h:3*h+3] = 1
    nbar = trial.nf/nt
    nmean = nvert@density-nbar
    nmat = nvert@nn@nvert.T-nbar*(nmean[:,None]+nmean[None,:])-nbar**2
    rows = []
    mc = ev is not None and ev.psi is None and chains>=2 and len(ev.occ)%chains==0
    if mc:
        # Diagonal density observables are exact on each configuration.
        n = np.zeros((len(ev.occ),g.Ns))
        np.put_along_axis(n,ev.occ,1.,axis=1)
        co_samples = (n@co.T).reshape(len(n),nt,2)
        n_samples = (n@nvert.T-nbar)[:,:,None]
        cjj = getattr(accumulator,'chain_jj',None)
        if cjj is None:
            j_samples = np.concatenate(accumulator.jsamples)[:,order,None]/jscale
        else:
            cjj = cjj[:,order][:,:,order]/jscale**2
            cjm = accumulator.chain_jm[:,order]/jscale

    def block(mat,mean,phase,dim,sign,channel):
        v = np.zeros((nt*dim,dim if sign else 2*dim),complex)
        for a in range(dim):
            v[a::2*dim,a] = phase/nt*(1 if sign else np.sqrt(2))
            if sign:
                v[a+dim::2*dim,a] = sign*phase/nt
            else:
                v[a+dim::2*dim,a+dim] = np.sqrt(2)*phase/nt
        labels = np.repeat(np.arange(nt),dim)
        mask = labels[:,None] != labels[None,:]
        c = v.conj().T@mat@v
        c = (c+c.conj().T)*.5
        val,U = np.linalg.eigh(c)
        z = v@U[:,-1]
        inter = v.conj().T@(mat*mask)@v
        result = {'':float(val[-1]),
                  '_intertriangle':float(np.vdot(z,(mat*mask)@z).real),
                  '_intertriangle_opt':float(np.linalg.eigvalsh((inter+inter.conj().T)*.5)[-1]),
                  '_connected':float((val[-1]-abs(z@mean)**2).real)}
        if mc:
            # Freeze the full-sample mode when estimating sampling uncertainty
            # (do not optimize a separate noisy mode in each chain).
            if channel=='LC' and cjj is not None:
                raw = np.einsum('i,bij,j->b',z.conj(),cjj,z).real
                interraw = np.einsum('i,bij,j->b',z.conj(),cjj*mask,z).real
                meanloc=cjm@z
                connected=raw-2*np.real(meanloc*np.conj(z@mean))+abs(z@mean)**2
                sem=lambda a:float(np.std(a,ddof=1)/np.sqrt(chains))
            else:
                samples = {'CO':co_samples,'CDW':n_samples}.get(channel)
                if channel=='LC':
                    samples=j_samples
                # Existing raw MC uses bra-over-ket hop estimators; covariance
                # convention agrees with its Gram (complex conjugate left).
                components = np.einsum('bta,ta->bt',samples,z.reshape(nt,dim))
                m = components.sum(axis=1)
                raw=abs(m)**2
                interraw=raw-(abs(components)**2).sum(axis=1)
                connected=abs(m-z@mean)**2
                sem=lambda a:block_error(a,chains)
            result.update(_error=sem(raw),_intertriangle_error=sem(interraw),
                          _connected_error=sem(connected))
        return result

    channels = ('LC_same','LC_opposite','LC_full','CO_even','CO_odd','CO_full',
                'CDW_even','CDW_odd','CDW_full')
    for q in g.permitted_momenta():
        phase = np.exp(2j*np.pi*(np.asarray(g.reps)@q))
        row = dict(q1=float(q[0]),q2=float(q[1]))
        for channel,mat,mean,dim,labels in (
                ('LC',jmat,jmean,1,('same','opposite','full')),
                ('CO',co_mat,co_mean,2,('even','odd','full')),
                ('CDW',nmat,nmean,1,('even','odd','full'))):
            for name,sign in zip(labels,(1,-1,0)):
                key = channel+'_'+name
                row.update({key+suffix:value for suffix,value in block(mat,mean,phase,dim,sign,channel).items()})
        rows.append(row)
    write_csv(out/'competition_structure.csv',rows)
    summary = dict(competition_normalization='LC=J/(abs(t)/sqrt(3)), CO=density Pauli vertices, CDW=triangle number minus filling; Fourier amplitudes divided by Ntriangle, squared; full uses both sublattices with unit mode norm; intertriangle excludes same triangle',
                   competition_error_note='Fixed-mode chain errors, do not include q/mode selection uncertainty; intertriangle_opt reoptimizes after removing local terms. CDW unit is one electron, not a universal energy comparison.')
    for key in channels:
        for suffix in ('','_intertriangle','_intertriangle_opt','_connected'):
            field = key+suffix
            best = max(rows,key=lambda r:r[field])
            summary['competition_'+field+'_qmax'] = best[field]
            summary['competition_'+field+'_q'] = [best['q1'],best['q2']]
            if field+'_error' in best:
                summary['competition_'+field+'_qmax_error'] = best[field+'_error']
    return summary
