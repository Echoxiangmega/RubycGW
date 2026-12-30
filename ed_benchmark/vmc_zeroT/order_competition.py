"""Common normalized LC/CO/CDW diagnostics for raw and symmetry-restored VMC."""
import numpy as np
from pseudospin_co_observables import charge_pseudospin_vertices
from unrestricted_ansatz import block_error
from fullpf_stats import energy_diagnostics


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
    unweighted=mc and np.allclose(ev.weights,1./len(ev.occ),rtol=0.,atol=1.e-13)
    def diagnostics(values):
        values=np.asarray(values).real
        if not unweighted or not np.isfinite(values).all():return {}
        d=energy_diagnostics(values,chains)
        return {'_ess':d.get('energy_ess_estimate'),'_rhat':d.get('energy_split_rhat')} if 'energy_chain_error' in d else {}
    def checked_diagnostics(result,prefix,values):
        if not unweighted:return
        observed=float(np.asarray(values).real.mean());expected=result[prefix]
        if not np.isclose(observed,expected,rtol=1.e-8,atol=1.e-10):
            # Never label a different estimator as this measured mode.
            result[prefix+'_mixing_mean_mismatch']=float(abs(observed-expected))
            return
        result.update({prefix+k:v for k,v in diagnostics(values).items()})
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
        second_frames=getattr(accumulator,'jsecondsamples',None)
        if second_frames is not None:second_frames=np.asarray(second_frames)/jscale**2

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
            # Fixed-mode CO/CDW are exact diagonal estimators per frame.
            # LC in the coherent kernel has exact per-frame Q=0 same/opposite
            # operator products and the on-triangle contribution, not the
            # square of a local hopping estimator. Arbitrary-q LC only has
            # chain-resolved aggregates, and must not invent frame R-hat.
            if channel in ('CO','CDW'):
                for prefix,a in (('',raw),('_intertriangle',interraw),('_connected',connected)):
                    checked_diagnostics(result,prefix,a)
            elif (cjj is not None and sign and np.allclose(phase,1.,rtol=0.,atol=1.e-12)
                    and second_frames is not None and second_frames.shape==(len(ev.occ),3)
                    and not getattr(accumulator,'correlation_image_probes',0)):
                rawf=second_frames[:,0 if sign==1 else 1]
                interf=rawf-second_frames[:,2]
                jloc=np.concatenate(accumulator.jsamples)[:,order]/jscale
                meanloc=jloc@z
                connf=rawf-2*np.real(meanloc*np.conj(z@mean))+abs(z@mean)**2
                for prefix,a in (('',rawf),('_intertriangle',interf),('_connected',connf)):
                    checked_diagnostics(result,prefix,a)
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
    summary['competition_mixing_note']='Variance-ratio ESS and split R-hat of unweighted fixed-mode frame estimators. CO/CDW are exact diagonal products at the reported mode. LC same/opposite at Gamma uses exact coherent two-current products with/without same-triangle terms; no arbitrary-q LC frame diagnostic.'
    gamma=next((r for r in rows if np.allclose([r['q1'],r['q2']],0.,rtol=0.,atol=1.e-12)),None)
    if gamma is not None:
        for key in ('LC_same','LC_opposite'):
            for suffix in ('','_intertriangle','_connected'):
                field=key+suffix
                if field+'_ess' in gamma:
                    for label in ('','_ess','_rhat'):
                        summary['competition_'+field+'_gamma'+label]=gamma[field+label]
    for key in channels:
        for suffix in ('','_intertriangle','_intertriangle_opt','_connected'):
            field = key+suffix
            best = max(rows,key=lambda r:r[field])
            summary['competition_'+field+'_qmax'] = best[field]
            summary['competition_'+field+'_q'] = [best['q1'],best['q2']]
            for label in ('error','ess','rhat'):
                if field+'_'+label in best:
                    summary['competition_'+field+'_qmax_'+label]=best[field+'_'+label]
    return summary


def competition_only_summary(trial,ev,acc,out,chains):
    """Same LC/CO/CDW operators and normalization, without unrequested
    orbital-pseudospin Gram, bond map, pair order or full plotting.
    The exact LC Gram and exact density products are retained.
    """
    from run_unrestricted_vmc import write_csv,write_json
    from benchmark_observables import charge_momenta
    from pseudospin_co_observables import measure_charge_pseudospin
    g=trial.g
    density,nn,jm,jj=acc.density,acc.nn,acc.jm,acc.jj
    nt=len(acc.triangles);nbar=trial.nf/g.Ns
    conn=nn-np.outer(density,density)
    raw=nn-nbar*(density[:,None]+density[None,:])+nbar**2
    prob=acc.triangle_probs
    qraw=charge_momenta(raw,g.reps,g.permitted_momenta())
    qconn=charge_momenta(conn,g.reps,g.permitted_momenta())
    qrows=[dict(q1=r['k'][0],q2=r['k'][1],CO=r['value'],CO_connected=c['value']) for r,c in zip(qraw,qconn)]
    peak=max(qrows,key=lambda r:r['CO'])
    summary=dict(competition_only=True,observable_samples=len(ev.occ),observable_source='independent_MC',
        hopping_measurement='exact_LC_products_and_diagonal_charge_only',
        CO_qmax=peak['CO'],CO_q1=peak['q1'],CO_q2=peak['q2'],CO_qmax_connected=max(x['CO_connected'] for x in qrows),
        triangle_number_mean=float(np.arange(4)@prob),
        triangle_number_deviation_from_one=float((np.arange(4)-1)**2@prob),
        triangle_single_occupancy_probability=float(prob[1]))
    local=float(np.trace(jj).real)/nt**2;summary['S_LC_local']=local
    signs=np.array([1. if lp[0]%6 < 3 else -1. for lp in acc.triangles])
    jloc=np.concatenate(acc.jsamples)
    for col,(label,sign) in enumerate((('same',np.ones(nt)),('opposite',signs))):
        v=sign/nt;mean=complex(v@jm);second=float(np.vdot(v,jj@v).real)
        summary.update({f'J_{label}_mean':mean.real,f'S_LC_{label}':second,
            f'S_LC_{label}_connected':second-abs(mean)**2,f'S_LC_{label}_intertriangle':second-local,
            f'J_{label}_mean_error':block_error(jloc@v,chains),
            f'S_LC_{label}_error':block_error(acc.jsecondsamples[:,col],chains)})
    summary.update(measure_charge_pseudospin(g,density,nn,out))
    summary.update(competition(trial,density,nn,acc.triangles,jm,jj,out,ev,acc,chains))
    write_csv(out/'site_density.csv',[dict(site=i,x=g.positions[i,0],y=g.positions[i,1],density=d) for i,d in enumerate(density)])
    write_csv(out/'triangle_observables.csv',[dict(triangle=k,site0=lp[0],site1=lp[1],site2=lp[2],
        current=jm[k].real,number=float(density[np.asarray(lp)].sum())) for k,lp in enumerate(acc.triangles)])
    write_csv(out/'charge_structure.csv',qrows)
    np.savez_compressed(out/'correlations.npz',density=density,nn=nn,charge_connected=conn,charge_delta=raw,
        triangle_current_mean=jm,triangle_current_second=jj,
        triangle_current_connected=jj-np.outer(jm.conj(),jm),positions=g.positions,torus_matrix=g.M,
        reps=g.reps,triangle_number_probabilities=prob)
    write_json(out/'observables.json',summary)
    return summary
