"""Final equal-time measurements without imposing spatial symmetry.

All amplitudes include the current Jastrow and backflow parameters. Spatial
maps retain every site/bond/triangle. Fourier transforms are diagnostics of
the measured matrices, never constraints on the state.
"""
from __future__ import annotations

import numpy as np
import time

from benchmark_observables import charge_momenta
from unrestricted_ansatz import block_error
from quarter_sdw_vmc import W, PAULI, SY
from ruby_did_vmc import orbital_pair_matrix, form_factors


def hop_estimators(trial, theta, occ, chunk=64):
    """Two directed c^dag_i c_j local estimators for every physical edge."""
    # Share the exact hopping kernel and bound inverse storage by root chunk.
    density = np.empty((len(occ),trial.g.Ns))
    values = np.empty((len(occ),len(trial.g.edges),2),complex)
    def consume(start,n,hops):
        density[start:start+len(n)] = n
        values[start:start+len(n)] = hops
    trial.local_energies(occ,theta,0.,chunk,hop_observer=consume)
    return density,values


def operator_coefficients(trial):
    """J_triangle and aligned E-orbital sigma_a operators (no 1/2)."""
    g = trial.g
    from observables import current_terms
    triangles = [lp for lp in g.cycles() if len(lp) == 3]
    lookup = {(e.i,e.j):(k,0) for k,e in enumerate(g.edges)}
    lookup.update({(e.j,e.i):(k,1) for k,e in enumerate(g.edges)})
    jc = np.zeros((len(triangles),len(g.edges),2),complex)
    for t,lp in enumerate(triangles):
        for coef,ops in current_terms(g,lp):
            k,d = lookup[(ops[0][1],ops[1][1])]
            jc[t,k,d] += coef
    pc = np.zeros((g.Ns,len(g.edges),2),complex)
    pd = np.zeros((g.Ns,g.Ns),complex)
    pterms = []
    for cell in range(g.num_cells):
        for sub in range(2):
            rotate = np.eye(2) if sub == 0 else SY
            for axis,p in enumerate(PAULI):
                h = W@rotate@p@rotate@W.conj().T
                row = 6*cell+3*sub+axis
                terms = []
                for i in range(3):
                    for j in range(3):
                        si,sj = 6*cell+3*sub+i,6*cell+3*sub+j
                        terms.append((h[i,j],[('+',si),('-',sj)]))
                        if i == j:
                            pd[row,si] = h[i,j]
                        else:
                            k,d = lookup[(si,sj)]
                            pc[row,k,d] = h[i,j]
                pterms.append(terms)
    return triangles,jc,pc,pd,pterms


def transition(occ, ops):
    """Apply an operator to kets, with signs from lower occupied sites.

    Supports arbitrary Ns, including Ns>64; no packed-integer restriction.
    """
    state = np.asarray(occ, int).copy()
    sign = np.ones(len(state))
    valid = np.ones(len(state),bool)
    for what,site in reversed(ops):
        equal = state == site
        filled = equal.any(axis=1)
        valid &= ~filled if what == '+' else filled
        sign *= 1-2*((state < site).sum(axis=1) % 2)
        if what == '-':
            state[equal] = -1
            state.sort(axis=1)
            state = state[:,1:]
        else:
            state = np.sort(np.column_stack([state,np.full(len(state),site)]),axis=1)
    return state, sign, valid


def pair_bonds(g,cell,form='s'):
    if form not in ('s','f_ab','f_nnn'):
        raise ValueError(f'Unknown pair-bond channel: {form}')
    m = orbital_pair_matrix('singlet' if form=='s' else form)
    x,y = g.reps[cell]
    out = []
    directions = ((1,0),(0,1),(-1,-1)) if form=='f_nnn' else ((0,0),(0,1),(-1,0))
    for dx,dy in directions:
        c,_ = g.reduce((x+dx,y+dy))
        if form=='f_nnn':
            out.append([(6*cell+sub+i,6*c+sub+j,m[i,j]) for sub in (0,3)
                        for i in range(3) for j in range(3) if abs(m[i,j])>1e-12])
        else:
            out.append([(6*cell+i,6*c+3+j,m[i,j]) for i in range(3) for j in range(3)
                        if abs(m[i,j]) > 1e-12])
    return out


def _pair_matrix_samples_full(trial,theta,occ,cell_a,cell_b,chunk=64,form='s'):
    """Per-sample <P_(a,u)^dag P_(b,v)> using the historical pair convention.

    P_(R,u)=sum_ij M_ij c_i c_j. Apply O to the sampled ket and
    multiply by the conjugate amplitude ratio, rather than assuming O=O^dag.
    """
    a,b = pair_bonds(trial.g,cell_a,form),pair_bonds(trial.g,cell_b,form)
    prepared = trial.prepare(theta)
    base = prepared.logpsi(occ)
    out = np.zeros((len(occ),3,3),complex)
    targets, rows, coeffs, us, vs = [],[],[],[],[]
    def flush():
        if not targets:
            return
        x,r,c,u,v = (np.concatenate(z) for z in (targets,rows,coeffs,us,vs))
        for start in range(0,len(x),chunk):
            s = slice(start,start+chunk)
            ratio = np.exp(np.conj(prepared.logpsi(x[s])-base[r[s]]))
            np.add.at(out,(r[s],u[s],v[s]),c[s]*ratio)
        for z in (targets,rows,coeffs,us,vs):
            z.clear()
    for u,aa in enumerate(a):
        for v,bb in enumerate(b):
            for k,l,ca in aa:
                for i,j,cb in bb:
                    target,sign,valid = transition(occ,[('+',l),('+',k),('-',i),('-',j)])
                    r = np.flatnonzero(valid)
                    if len(r):
                        targets.append(target[r]); rows.append(r)
                        coeffs.append(np.conj(ca)*cb*sign[r])
                        us.append(np.full(len(r),u)); vs.append(np.full(len(r),v))
                    if sum(len(x) for x in rows) >= 8*chunk:
                        flush()
    flush()
    return out


def pair_matrices_samples(trial,theta,occ,cell_pairs,chunk=64,kernel=None,stats=None,progress=None,form='s'):
    """Share root inverses/projections across origins and pair forms.

    The full path is the original independent four-operator calculation.
    Cached measurements replace both particles simultaneously, including all
    density-backflow/Jastrow changes and exact Fock/permutation signs. A single
    form returns its original array; multiple forms return a form-to-array dict.
    """
    from unrestricted_pair_updates import PairCache,pair_kernels,_operator_targets
    occ=np.asarray(occ,int);cell_pairs=list(cell_pairs)
    if occ.ndim!=2 or occ.shape[1]!=trial.nf or np.any(np.diff(occ,axis=1)<=0):
        raise ValueError('Pair roots must contain sorted distinct occupied sites')
    kernel=trial.amplitude_kernel if kernel is None else kernel
    if kernel not in ('cached','full'):raise ValueError('Unknown pair amplitude kernel')
    if chunk<1:raise ValueError('Pair chunk must be positive')
    forms=(form,) if isinstance(form,str) else tuple(form)
    if not forms or len(set(forms))!=len(forms) or any(f not in ('s','f_ab','f_nnn') for f in forms):
        raise ValueError('Pair forms must be distinct and supported')
    started=time.perf_counter()
    out={f:np.zeros((len(cell_pairs),len(occ),3,3),complex) for f in forms}
    ratios=fallbacks=builds=0
    if kernel=='full':
        for f in forms:
            for index,(a,b) in enumerate(cell_pairs):
                out[f][index]=_pair_matrix_samples_full(trial,theta,occ,a,b,chunk,f)
    elif len(cell_pairs) and len(occ):
        prepared=trial.prepare(theta)
        generate=pair_kernels()[0] if trial.kernel_backend=='numba' else _operator_targets
        plans=[]
        for f in forms:
            for index,(cell_a,cell_b) in enumerate(cell_pairs):
                terms=[];coeffs=[];us=[];vs=[]
                for u,aa in enumerate(pair_bonds(trial.g,cell_a,f)):
                    for v,bb in enumerate(pair_bonds(trial.g,cell_b,f)):
                        for k,l,ca in aa:
                            for i,j,cb in bb:
                                terms.append((k,l,i,j));coeffs.append(np.conj(ca)*cb);us.append(u);vs.append(v)
                plans.append((f,index,np.asarray(terms,int),np.asarray(coeffs),
                              np.asarray(us,int),np.asarray(vs,int)))
        for start in range(0,len(occ),chunk):
            stop=min(start+chunk,len(occ));cache=PairCache(prepared,occ[start:stop]);builds+=stop-start
            for f,index,terms,coeffs,us,vs in plans:
                target,roots,ids,phases=generate(occ[start:stop],terms,trial.g.Ns)
                block=out[f][index,start:stop]
                for offset in range(0,len(target),chunk):
                    sl=slice(offset,offset+chunk)
                    ratio=cache.ratios(roots[sl],target[sl]).conj()
                    values=coeffs[ids[sl]]*phases[sl]*ratio
                    np.add.at(block,(roots[sl],us[ids[sl]],vs[ids[sl]]),values)
            ratios+=cache.ratio_count;fallbacks+=cache.fallback_count
            if progress:progress(stop,len(occ),f'pair correlations: {len(cell_pairs)} origins, {len(forms)} forms')
    if stats is not None:
        stats.update(pair_measurement_kernel=kernel,pair_ratio_count=ratios,pair_full_fallbacks=fallbacks,
            pair_cache_root_builds=builds,pair_measurement_seconds=time.perf_counter()-started)
    return out[forms[0]] if len(forms)==1 else out


def pair_matrix_samples(trial,theta,occ,cell_a,cell_b,chunk=64,kernel=None,form='s'):
    return pair_matrices_samples(trial,theta,occ,[(cell_a,cell_b)],chunk,kernel,form=form)[0]


class OrderAccumulator:
    """Streaming observables from the energy pass; no samples*edges cache."""
    def __init__(self,trial,weights):
        self.trial,self.weights = trial,np.asarray(weights)
        self.triangles,self.jc,self.pc,self.pd,self.pterms = operator_coefficients(trial)
        ns,nt = trial.g.Ns,len(self.triangles)
        self.density,self.nn = np.zeros(ns),np.zeros((ns,ns))
        self.rho = np.zeros((len(trial.g.edges),2),complex)
        self.jm,self.jj = np.zeros(nt,complex),np.zeros((nt,nt),complex)
        self.pm,self.pp = np.zeros(ns,complex),np.zeros((ns,ns),complex)
        self.bm,self.b2 = 0j,0.
        self.triangle_probs = np.zeros(4)
        self.jsamples = []
        self.consumed = 0

    def consume(self,start,n,hop):
        self.add(n,hop,self.weights[start:start+len(n)])

    def add(self,n,hop,ww):
        trial = self.trial
        jl = np.einsum('bed,ted->bt',hop,self.jc,optimize=True)
        pl = np.einsum('bed,ped->bp',hop,self.pc,optimize=True)+n@self.pd.T
        bl = ((hop[:,:,0]+hop[:,:,1])*trial.star).sum(axis=1)/len(trial.g.edges)
        self.density += ww@n
        self.nn += n.T@(ww[:,None]*n)
        self.rho += np.einsum('b,bed->ed',ww,hop)
        self.jm += ww@jl; self.jj += jl.conj().T@(ww[:,None]*jl)
        self.pm += ww@pl; self.pp += pl.conj().T@(ww[:,None]*pl)
        self.bm += ww@bl; self.b2 += float(ww@abs(bl)**2)
        number = n.reshape(len(n),-1,3).sum(axis=2)
        for k in range(4):
            self.triangle_probs[k] += float(ww@(number == k).mean(axis=1))
        self.jsamples.append(jl)
        self.consumed += len(n)


def measure_orders(trial,theta,ev,out,chunk=64,chains=16,pair_samples=128,
                   pair_origins=4,rng_seed=2026,accumulated=None,progress=None,
                   pair_basis='off',sc_origins=1,legacy_pairs=True):
    from run_unrestricted_vmc import write_csv, write_json
    from order_diagnostics import _peak
    g,nf = trial.g,trial.nf
    w = ev.weights
    fused = accumulated is not None
    if accumulated is None:
        accumulated = OrderAccumulator(trial,w)
        support = np.flatnonzero(w > 0)
        for start in range(0,len(support),chunk):
            ids = support[start:start+chunk]
            n,hop = hop_estimators(trial,theta,ev.occ[ids],chunk)
            accumulated.add(n,hop,w[ids])
            if progress: progress(min(start+chunk,len(support)),len(support),'hopping observables')
    elif (accumulated.trial is not trial or accumulated.consumed != len(ev.occ)
          or not np.array_equal(accumulated.weights,w)):
        raise ValueError('Fused measurement accumulator does not match final samples/weights')
    triangles,pterms = accumulated.triangles,accumulated.pterms
    nt,ns = len(triangles),g.Ns
    density,nn,rho = accumulated.density,accumulated.nn,accumulated.rho
    jm,jj,pm,pp = accumulated.jm,accumulated.jj,accumulated.pm,accumulated.pp
    bm,b2 = accumulated.bm,accumulated.b2
    triangle_probs,jsamples = accumulated.triangle_probs,accumulated.jsamples
    if progress: progress(0,1,'structure factors from accumulated matrices; no new hopping evaluations')
    if ev.psi is not None:
        # Independent sparse action also covers exact wavefunction nodes.
        from observables import op_sum, current_terms
        states = np.array([sum(1 << (ns-1-int(i)) for i in o) for o in ev.occ],dtype=np.uint64)
        jvec = np.column_stack([op_sum(ev.psi,states,ns,current_terms(g,lp)) for lp in triangles])
        jm,jj = ev.psi.conj()@jvec,jvec.conj().T@jvec
        pvec = np.column_stack([op_sum(ev.psi,states,ns,terms) for terms in pterms])
        pm,pp = ev.psi.conj()@pvec,pvec.conj().T@pvec
        terms = []
        for f,e in zip(trial.star,g.edges):
            terms.extend([(f/len(g.edges),[('+',e.i),('-',e.j)]),
                          (f/len(g.edges),[('+',e.j),('-',e.i)])])
        bv = op_sum(ev.psi,states,ns,terms)
        bm,b2 = np.vdot(ev.psi,bv),float(np.vdot(bv,bv).real)
    conn = nn-np.outer(density,density)
    nbar = nf/ns
    raw = nn-nbar*(density[:,None]+density[None,:])+nbar**2
    qraw = charge_momenta(raw,g.reps,g.permitted_momenta())
    qconn = charge_momenta(conn,g.reps,g.permitted_momenta())
    qrows = [dict(q1=r['k'][0],q2=r['k'][1],CO=r['value'],CO_connected=c['value'])
             for r,c in zip(qraw,qconn)]
    peak = max(qrows,key=lambda x:x['CO'])
    summary = dict(CO_qmax=peak['CO'],CO_q1=peak['q1'],CO_q2=peak['q2'],
                   CO_qmax_connected=max(x['CO_connected'] for x in qrows),
                   B_star_mean=float(bm.real),
                   triangle_number_mean=float(np.arange(4)@triangle_probs),
                   triangle_number_deviation_from_one=float((np.arange(4)-1)**2@triangle_probs),
                   triangle_single_occupancy_probability=float(triangle_probs[1]),
                   observable_samples=len(ev.occ),observable_source='exact' if ev.psi is not None else 'independent_MC',
                   hopping_measurement=getattr(accumulated,'measurement_name',
                       'fused_energy_and_orders' if fused else 'standalone_orders'))
    if b2 is not None:
        summary.update(S_BOW_star=b2,S_BOW_star_connected=float(b2-abs(bm)**2))
    # Historical CO_E/CO_N and intertriangle diagnostics.
    E,N = np.zeros((6,4)),np.zeros((6,2))
    for sub in range(2):
        E[3*sub:3*sub+3,2*sub] = np.array([2,-1,-1])/np.sqrt(6)
        E[3*sub:3*sub+3,2*sub+1] = np.array([0,-1,1])/np.sqrt(2)
        N[3*sub:3*sub+3,sub] = 1/np.sqrt(3)
    inter = np.arange(ns)[:,None]//3 != np.arange(ns)[None,:]//3
    for label,basis in (('CO',np.eye(6)),('CO_E',E),('CO_N',N)):
        p = _peak(raw,g.reps,g.permitted_momenta(),basis)
        ip = _peak(raw*inter,g.reps,g.permitted_momenta(),basis)
        u = p['mode']
        val,ival = float(p['value']/nt),float(np.vdot(u,(raw*inter)@u).real/nt)
        summary.update({f'S_{label}_over_Ntriangle':val,f'S_{label}_local':val-ival,
                        f'S_{label}_intertriangle':ival,
                        f'S_{label}_intertriangle_qmax':float(ip['value']/nt),
                        f'{label}_intertriangle_q1':ip['q'][0],f'{label}_intertriangle_q2':ip['q'][1],
                        f'{label}_q1_diagnostic':p['q'][0],f'{label}_q2_diagnostic':p['q'][1]})
    ab = np.array([1. if lp[0]%6 < 3 else -1. for lp in triangles])
    summary['S_LC_local'] = float(np.trace(jj).real)/nt**2
    jloc = np.concatenate(jsamples)
    for label,sign in (('same',np.ones(nt)),('opposite',ab)):
        v = sign/nt
        mean,second = complex(v@jm),float(np.vdot(v,jj@v).real)
        summary.update({f'J_{label}_mean':mean.real,f'S_LC_{label}':second,
                        f'S_LC_{label}_connected':second-abs(mean)**2,
                        f'S_LC_{label}_intertriangle':second-float(np.trace(jj).real)/nt**2})
        if ev.psi is None:
            summary[f'J_{label}_mean_error'] = block_error(jloc@v,chains)
            second_samples = getattr(accumulated,'jsecondsamples',None)
            summary[f'S_LC_{label}_error'] = block_error(
                abs(jloc@v)**2 if second_samples is None else second_samples[:,0 if label=='same' else 1],chains)
    # Aligned pseudospin six-component structure factors at every allowed q.
    pqrows = []
    for q in g.permitted_momenta():
        phase = np.exp(2j*np.pi*(np.asarray(g.reps)@q))
        row = dict(q1=float(q[0]),q2=float(q[1]))
        for label,sign in (('even',1),('odd',-1)):
            for axis in range(3):
                v = np.zeros(ns,complex)
                v[axis::6] = phase/nt; v[axis+3::6] = sign*phase/nt
                mean,second = complex(v@pm),float(np.vdot(v,pp@v).real)
                row[f'S_ps_{label}_{"xyz"[axis]}'] = second
                row[f'S_ps_{label}_{"xyz"[axis]}_connected'] = second-abs(mean)**2
        pqrows.append(row)
    for axis,name in enumerate('xyz'):
        row = max(pqrows,key=lambda r:r[f'S_ps_even_{name}'])
        summary[f'S_ps_even_{name}_qmax'] = row[f'S_ps_even_{name}']
        summary[f'ps_even_{name}_q1'] = row['q1']; summary[f'ps_even_{name}_q2'] = row['q2']
        summary[f'S_ps_odd_{name}_qmax'] = max(r[f'S_ps_odd_{name}'] for r in pqrows)
    if not np.any(g.M % 2):
        # Same three M textures used by the SDW auxiliary seed.
        x,y = np.asarray(g.reps).T
        for axis,pattern in enumerate(((-1.)**x,(-1.)**y,(-1.)**(x+y))):
            v = np.zeros(ns)
            v[axis::6] = pattern/nt; v[axis+3::6] = pattern/nt
            summary[f'M_pseudospin_{"xyz"[axis]}'] = float((v@pm).real)
            summary[f'S_M_pseudospin_{"xyz"[axis]}'] = float(np.vdot(v,pp@v).real)
    # Symmetrize the two independent directed MC estimates only in output maps.
    rho_edge = .5*(rho[:,0]+rho[:,1].conj())
    write_csv(out/'site_density.csv',[dict(site=i,x=g.positions[i,0],y=g.positions[i,1],density=d)
                                      for i,d in enumerate(density)])
    write_csv(out/'bond_observables.csv',[dict(edge=k,i=e.i,j=e.j,kind=e.kind,
        winding1=e.winding[0],winding2=e.winding[1],rho_real=rho_edge[k].real,
        rho_imag=rho_edge[k].imag,bond=2*rho_edge[k].real,current=-2*g.t[e.kind]*rho_edge[k].imag)
        for k,e in enumerate(g.edges)])
    write_csv(out/'triangle_observables.csv',[dict(triangle=k,site0=lp[0],site1=lp[1],site2=lp[2],
        current=jm[k].real,number=float(density[np.asarray(lp)].sum())) for k,lp in enumerate(triangles)])
    write_csv(out/'pseudospin_map.csv',[dict(cell=c,sublattice=sub,
        x=float(pm[6*c+3*sub].real),y=float(pm[6*c+3*sub+1].real),z=float(pm[6*c+3*sub+2].real))
        for c in range(g.num_cells) for sub in range(2)])
    write_csv(out/'charge_structure.csv',qrows); write_csv(out/'pseudospin_structure.csv',pqrows)
    # TR-even density pseudospin CO is distinct from the projected E-orbital
    # bilinears above. No extra amplitude evaluations: reuse the exact nn data.
    from pseudospin_co_observables import measure_charge_pseudospin
    summary.update(measure_charge_pseudospin(g,density,nn,out,progress=progress))
    from order_competition import competition
    summary.update(competition(trial,density,nn,triangles,jm,jj,out,ev,accumulated,chains))
    np.savez_compressed(out/'correlations.npz',density=density,nn=nn,charge_connected=conn,
        charge_delta=raw,triangle_current_mean=jm,triangle_current_second=jj,
        triangle_current_connected=jj-np.outer(jm.conj(),jm),
        pseudospin_mean=pm,pseudospin_second=pp,pseudospin_connected=pp-np.outer(pm.conj(),pm),
        rho_edge=rho_edge,positions=g.positions,torus_matrix=g.M,reps=g.reps,
        triangle_number_probabilities=triangle_probs)
    if pair_samples:
        # Exact evaluations draw weighted samples; MC uses whole frames from
        # the final independent chain, preserving chain/block layout.
        rng = np.random.default_rng(rng_seed)
        if ev.psi is not None:
            count = pair_samples
            ids = rng.choice(len(w),size=count,p=w)
            pair_chains = 1
        else:
            count = min(pair_samples,len(ev.occ))
            if count < chains:
                raise ValueError('pair-samples must be 0 or >= chains')
            count = count//chains*chains
            frames = len(ev.occ)//chains
            chosen = np.linspace(0,frames-1,count//chains,dtype=int)
            ids = (chosen[:,None]*chains+np.arange(chains)).ravel()
            pair_chains = chains
        if pair_basis != 'off':
            from fullpf_order import measure
            keep = len(ids)//chains*chains
            summary.update(measure(trial,theta,ev.occ[ids[:keep]],out,chains,sc_origins,
                                   rng_seed+1,pair_basis,progress))
        pair_rows = []
    if pair_samples and legacy_pairs:
        matrices,channel_samples = [],[]
        origins = np.linspace(0,g.num_cells-1,min(pair_origins,g.num_cells),dtype=int)
        shifts = np.array([g.B@np.array([i,j]) for i in range(-2,3) for j in range(-2,3)])
        centers = g.positions.reshape(-1,6,2)[:,:3].mean(axis=1)
        partners=[];distances=[]
        for ci in origins:
            dist = np.linalg.norm(centers[None,:,:]-centers[ci]+shifts[:,None,:],axis=2).min(axis=0)
            cj = int(np.argmax(dist))
            partners.append(cj);distances.append(float(dist[cj]))
        pair_stats={}
        cell_pairs=list(zip(origins,partners))
        all_measured=pair_matrices_samples(trial,theta,ev.occ[ids],cell_pairs,chunk,
            stats=pair_stats,progress=progress,form=('s','f_ab','f_nnn'))
        measured=all_measured['s']
        f_measured={form:all_measured[form] for form in ('f_ab','f_nnn')}
        summary.update(pair_stats)
        for index,(ci,cj,distance) in enumerate(zip(origins,partners,distances)):
            samples=measured[index]
            matrices.append(samples.mean(axis=0))
            channels = []
            for form,key in (('s','s'),('d+','dplus'),('d-','dminus'),
                             ('dxy','dxy'),('dx2y2','dx2y2')):
                f = form_factors(form)/np.sqrt(3)
                values = np.einsum('i,bij,j->b',f.conj(),samples,f)
                channels.append(values)
                pair_rows.append(dict(origin=int(ci),partner=cj,distance=distance,channel=key,
                    real=float(values.real.mean()),imag=float(values.imag.mean()),
                    real_error=block_error(values.real,pair_chains),imag_error=block_error(values.imag,pair_chains),samples=count))
            for form,normalization in (('f_ab',3.),('f_nnn',6.)):
                # Same physical operators as pairing_source: f_nnn contains
                # both A-A and B-B bonds, hence twice the bond normalization.
                f_values=f_measured[form][index].sum(axis=(1,2))/normalization
                channels.append(f_values)
                pair_rows.append(dict(origin=int(ci),partner=cj,distance=distance,channel=form,
                    real=float(f_values.real.mean()),imag=float(f_values.imag.mean()),
                    real_error=block_error(f_values.real,pair_chains),
                    imag_error=block_error(f_values.imag,pair_chains),samples=count))
            channel_samples.append(channels)
        avg = np.mean(channel_samples,axis=0)
        channel_names=('s','dplus','dminus','dxy','dx2y2','f_ab','f_nnn')
        for values,key in zip(avg,channel_names):
            summary[f'pair_{key}_far_real'] = float(values.real.mean())
            summary[f'pair_{key}_far_imag'] = float(values.imag.mean())
            summary[f'pair_{key}_far_error'] = block_error(values.real,pair_chains)
        summary.update(pair_samples=count,pair_origins=len(origins),pair_channel_names=list(channel_names),
            pair_measurement='MC of P(a)^dag P(b); s/d unit-norm 3-direction forms, f_ab /3, f_nnn /6; fixed N spinless projected E orbital')
        write_csv(out/'pair_correlations.csv',pair_rows)
        np.savez_compressed(out/'pair_correlations.npz',matrices=np.array(matrices),origins=origins,
                            channel_samples=np.asarray(channel_samples),
                            f_ab_matrices=f_measured['f_ab'].mean(axis=1),
                            f_nnn_matrices=f_measured['f_nnn'].mean(axis=1),sample_indices=ids)
    write_json(out/'observables.json',summary)
    plot_maps(out,g,density,rho_edge,jm,pm,pair_rows if pair_samples else [])
    if progress: progress(1,1,'observables and plots complete')
    return summary


def plot_maps(out,g,density,rho,jm,pm,pair_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import TwoSlopeNorm
    fig,axes = plt.subplots(1,3 if not pair_rows else 2,figsize=(16 if not pair_rows else 11,5))
    segments = [(g.positions[e.i],g.positions[e.j]+g.B@np.asarray(e.winding)) for e in g.edges]
    currents = np.array([-2*g.t[e.kind]*rho[k].imag for k,e in enumerate(g.edges)])
    scale = max(np.max(abs(currents)),1e-12)
    for ax in axes[:2]:
        ax.add_collection(LineCollection(segments,colors='.75',linewidths=.6))
        ax.set_aspect('equal'); ax.autoscale(); ax.set(xlabel='x',ylabel='y')
    # Match the historical Slater maps: white at the mean filling, blue/red
    # below/above it; bond current uses the historical blue-white-red palette.
    nbar = float(np.mean(density))
    dev = max(float(np.max(abs(density-nbar))),1e-12)
    dots = axes[0].scatter(*g.positions.T,c=density,s=22,cmap='coolwarm',
        norm=TwoSlopeNorm(vmin=nbar-dev,vcenter=nbar,vmax=nbar+dev),zorder=3)
    fig.colorbar(dots,ax=axes[0],label='<n_i>')
    axes[0].set_title('Site density')
    lines = LineCollection(segments,array=currents,cmap='RdBu_r',
                           linewidths=.5+2*abs(currents)/scale)
    lines.set_clim(-scale,scale); axes[1].add_collection(lines)
    for (a,b),val in zip(segments,currents):
        if abs(val) > scale*.03:
            center = (a+b)/2; delta = .25*(b-a)*np.sign(val)
            axes[1].annotate('',xy=center+delta,xytext=center-delta,
                arrowprops=dict(arrowstyle='->',color=plt.cm.RdBu_r(.5+.5*val/scale),lw=.6+abs(val)/scale))
    fig.colorbar(lines,ax=axes[1],label='i to j: -2t Im <c_i^dag c_j>')
    axes[1].set_title('All physical bond currents')
    if not pair_rows:
        for axis,name in enumerate('xyz'):
            axes[2].plot(pm.reshape(-1,3)[:,axis].real,label=name)
        axes[2].set(xlabel='Triangle',ylabel='Aligned pseudospin',title='Pseudospin map'); axes[2].legend()
    fig.tight_layout(); fig.savefig(out/'spatial_observables.png',dpi=170); plt.close(fig)
    if pair_rows:
        fig,ax = plt.subplots(figsize=(8,5))
        for key,label in (('s','s'),('dplus','d+id'),('dminus','d-id'),
                          ('dxy','dxy'),('dx2y2','d(x²-y²)'),
                          ('f_ab','f A–B'),('f_nnn','f same-sublattice')):
            rows = [r for r in pair_rows if r['channel']==key]
            if rows:
                ax.errorbar([r['origin'] for r in rows],[r['real'] for r in rows],
                    yerr=[r['real_error'] for r in rows],fmt='o',capsize=2,label=label)
        ax.axhline(0,color='.5',lw=.7)
        ax.set(xlabel='Primitive-cell origin',ylabel='Re <P(a)† P(b)>',
               title='Long-distance pair correlations')
        ax.legend(ncol=2,fontsize=9);fig.tight_layout()
        fig.savefig(out/'pair_correlations.png',dpi=170);plt.close(fig)


def plot_scan(out,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,4,figsize=(19,4))
    def group(r):
        return r['seed'],r.get('optimizer','bfgs'),r.get('direction','up'),r.get('scan_mode','independent')
    groups = dict.fromkeys(group(r) for r in rows)
    for seed,optimizer,direction,mode in groups:
        rr = sorted([r for r in rows if group(r)==(seed,optimizer,direction,mode)],key=lambda r:r['V'])
        x = [r['V'] for r in rr]
        for ax,key in zip(axes,('E_per_site','S_CO_E_over_Ntriangle','S_LC_opposite','CO_ps_xy_qmax')):
            if all(key in r for r in rr):
                ax.plot(x,[r[key] for r in rr],'o-' if direction=='up' else 's--',
                        label=f'{seed}/{optimizer}/{mode}/{direction}',ms=3)
    for ax,title in zip(axes,('Energy / site','CO E / triangle','LC opposite','In-plane pseudospin CO')):
        ax.set(xlabel='V',ylabel=title); ax.grid(alpha=.2)
    axes[0].legend(fontsize=6,ncol=2)
    fig.tight_layout(); fig.savefig(out/'branch_scan.png',dpi=170); plt.close(fig)
    channels = ('s','dplus','dminus','dxy','dx2y2','f_ab','f_nnn')
    if any('pair_s_far_real' in row for row in rows):
        fig,ax = plt.subplots(figsize=(8,5))
        for key,label in zip(channels,('s','d+id','d-id','dxy','d(x²-y²)',
                                       'f A–B','f same-sublattice')):
            for seed,optimizer,direction,mode in groups:
                rr = sorted((r for r in rows if group(r)==(seed,optimizer,direction,mode)
                             and f'pair_{key}_far_real' in r),key=lambda r:r['V'])
                if rr:
                    ax.errorbar([r['V'] for r in rr],[r[f'pair_{key}_far_real'] for r in rr],
                        yerr=[r.get(f'pair_{key}_far_error',0) for r in rr],
                        marker='o',ms=3,label=f'{seed}: {label}')
        ax.axhline(0,color='.5',lw=.7)
        ax.set(xlabel='V',ylabel='Re <P(a)† P(b)>',title='Long-distance pair correlations')
        ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2)
        fig.tight_layout();fig.savefig(out/'pair_scan.png',dpi=170);plt.close(fig)
