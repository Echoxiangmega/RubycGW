"""Paired full projected samples: old local pair/rho vs conditional PSD RDM.

The holdout momentum/mode is fixed using only the original estimator's
discovery chains. Both methods use exactly the same projected samples;
independent stochastic source choices are used for the measurements.
"""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare
from fullpf_kernels import parameters,_map
from fullpf_projected_sampler import ProjectedSampler
from fullpf_projected_order import projected_accumulate
from fullpf_conditional_rdm import conditional_rdm
from fullpf_conditional_rdm_multi import conditional_rdm_multi
from fullpf_order import layout,distances,_fourier,spectrum
from fullpf_vertex import vertex

def stats(x):
    x=np.asarray(x,float)
    return dict(mean=float(x.mean()),se=float(x.std(ddof=1)/np.sqrt(len(x))),chains=len(x))

def production_diags(t,x,rho,spatial,chains):
    g=t.g;origin=g.reduce((0,0))[0]
    for i in range(chains):
        roots=x[i::chains]
        diag=np.bincount((roots%6).ravel(),minlength=6)/(len(roots)*g.num_cells)
        np.fill_diagonal(rho[i,origin],diag)
        spatial[i]=.5*(spatial[i]+spatial[i].conj().T)
        np.fill_diagonal(spatial[i],np.bincount(roots.ravel(),minlength=g.Ns)/len(roots))

def old_rdm(t,theta,sec,x,logs,chains,seed,bonds,dr,norig):
    prep=t.prepare(theta);s=parameters(prep);nc=t.g.num_cells
    rng=np.random.default_rng(seed);origins=np.array([rng.choice(nc,norig,replace=False) for _ in x])
    def run(i):
        roots=x[i::chains].copy();o=origins[i::chains].copy();l=logs[i::chains].copy()
        spatial=np.zeros((t.g.Ns,t.g.Ns),complex)
        p,r=projected_accumulate(s,roots,o,bonds,dr,spatial,None,l,sec.inverse,sec.coeff,sec.real,
                   prep.jconstant,0,np.zeros(len(roots)),getattr(sec,'gauge_mask',None))
        spatial*=nc/o.size
        return p,r,spatial
    return tuple(np.stack(v) for v in zip(*_map(run,list(range(chains)),t.pf_threads)))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sources',type=Path,nargs='+')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--samples',type=int,default=512)
    p.add_argument('--chains',type=int,default=32);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--origins',type=int,default=2);p.add_argument('--seed',type=int,default=910513)
    p.add_argument('--removals',type=int,nargs='+',default=[1])
    p.add_argument('--save-blocks',type=Path,default=None);p.add_argument('--use-multi',action='store_true')
    p.add_argument('--sectors',nargs='+',required=True,help='Explicit prior-supported momentum:point for each raw fixture')
    p.add_argument('--fixed-mode-json',type=Path,default=None,help='Use independently selected prior fixed mode, evaluate ALL chains')
    a=p.parse_args();rows=[];assert all(n>=1 for n in a.removals)
    if len(a.sectors)!=len(a.sources):raise ValueError('Need one explicit sector per source')
    if a.save_blocks is not None:a.save_blocks.mkdir(parents=True,exist_ok=True)
    for path,requested in zip(a.sources,a.sectors):
        d=json.loads((path/'summary.json').read_text());c=source(dict(run_dir=str(path),V=d['V'],E_per_site=d['E_per_site']))
        t,theta,rawsec,_=prepare(c,a.threads);g=t.g;nc=g.num_cells
        if c['ansatz']!='pfaffian' or c['projection'] is not None:raise ValueError('Expected tracked raw PF checkpoint')
        from fullpf_symmetry import projectors
        from fullpf_periodic_projection import periodic_trial,restrict,quotient
        from fullpf_projected_sampler import image_logs,_parts
        mom,point=requested.split(':');sec=projectors(g,mom,point);physical=sec.description()
        if c['restricted_periodic72']:
            cfg=json.loads((path/'config.json').read_text())
            chart=periodic_trial(t,cfg);restrict(t,chart,theta);sec=quotient(chart,sec)
        # Independent raw support diagnostic, not a sector ranking.
        xr,lr,_=ProjectedSampler(t,rawsec,a.seed+920,a.chains,124,False,.01,.4).draw(theta,128,32,2)
        lp=image_logs(t.prepare(theta),sec,xr)
        w=[]
        for root,v in zip(lr,lp):
            amp,den,scale,_=_parts(v,sec.coeff,sec.real)
            w.append(0. if den==0. else float(np.exp(2*(np.log(abs(den))+scale-root[0].real))))
        w=np.array(w);support=stats(w.reshape(-1,a.chains).mean(0))
        if support['mean']<=0.:raise ValueError('Requested projector has no observed support')
        print('raw projected norm diagnostic',c['seed'],physical,'computed images',len(sec.coeff),support,flush=True)
        # Warm the sampler on a separate chain seed; counted timing below
        # excludes compilation and first-use loading of the sampler kernel.
        ProjectedSampler(t,sec,a.seed+991,a.chains,124,False,.01,.4).draw(theta,a.chains,2,1)
        st,pc=time.perf_counter(),time.process_time()
        x,logs,sampler=ProjectedSampler(t,sec,a.seed,a.chains,124,False,.01,.4).draw(theta,a.samples,64,2)
        sample_wall,sample_cpu=time.perf_counter()-st,time.process_time()-pc
        bonds,dr,_=layout(g,'ab');q,_,_,_=spectrum(g);phases=np.exp(2j*np.pi*q@np.asarray(g.reps).T)
        # Warm both signatures on one independent projected frame (excluded).
        # The warmup still uses >=4 chains for the chain-oriented API.
        old_rdm(t,theta,sec,x[:a.chains],logs[:a.chains],a.chains,a.seed+1,bonds,dr,a.origins)
        conditional_rdm(t,theta,sec,x[:a.chains],logs[:a.chains],a.chains,a.seed+2,bonds)
        st,pc=time.perf_counter(),time.process_time()
        old=old_rdm(t,theta,sec,x,logs,a.chains,a.seed+11,bonds,dr,a.origins)
        oldwall,oldcpu=time.perf_counter()-st,time.process_time()-pc
        print('old done',c['seed'],oldcpu,oldwall,flush=True)
        variants={}
        for n in a.removals:
            if n>1 or a.use_multi:
                conditional_rdm_multi(t,theta,sec,x[:a.chains],logs[:a.chains],a.chains,a.seed+2,bonds,r1=1,r2=n)
            st,pc=time.perf_counter(),time.process_time()
            if n==1 and not a.use_multi:
                pp,rr,ss,diag=conditional_rdm(t,theta,sec,x,logs,a.chains,a.seed+12,bonds)
            else:
                pp,rr,ss,diag=conditional_rdm_multi(t,theta,sec,x,logs,a.chains,a.seed+12,bonds,r1=1,r2=n)
            new=(pp,rr,ss);newwall,newcpu=time.perf_counter()-st,time.process_time()-pc
            if n>1:
                ids=diag['pair_sources'];good=ids[:,0]>=0
                repeated=float(np.mean(ids[good,0]==ids[good,1])) if np.any(good) else 0.
                print('same-frame r2 duplicate fraction',repeated,flush=True)
                diag['same_frame_pair_repeat_fraction']=repeated
            variants[n]=(new,newcpu,newwall,diag)
            print('new done',c['seed'],n,newcpu,newwall,flush=True)
        new,newcpu,newwall,diag=variants[a.removals[0]]
        if a.save_blocks is not None:
            arrays={'x':x,'logs':logs,'old_pair':old[0],'old_rho':old[1],'old_spatial':old[2]}
            for n,(data,_,_,_) in variants.items():
                for suffix,z in zip(('pair','rho','spatial'),data):arrays['conditional_'+str(n)+'_'+suffix]=z
                arrays['conditional_'+str(n)+'_pair_sources']=variants[n][3]['pair_sources']
                arrays['conditional_'+str(n)+'_rho_sources']=variants[n][3]['rho_sources']
            np.savez_compressed(a.save_blocks/(c['seed']+'.npz'),**arrays)
        # Conditional q-space matrices must be PSD before optional exact
        # occupation diagonal replacement; trace one-body Nf for each chain.
        cond_pairq=np.array([_fourier(phases,pair) for pair in new[0]])
        cond_rhoq=np.array([_fourier(phases,rho) for rho in new[1]])
        minpair=float(np.min(np.linalg.eigvalsh(cond_pairq)))
        minrho=float(np.min(np.linalg.eigvalsh(cond_rhoq)))
        np.testing.assert_allclose(np.trace(cond_rhoq,axis1=-2,axis2=-1).real.sum(axis=1),t.nf,rtol=1.e-10)
        assert minpair>-1.e-9 and minrho>-1.e-9
        for data in [old]+[v[0] for v in variants.values()]:production_diags(t,x,data[1],data[2],a.chains)
        split=a.chains//2
        train=_fourier(phases,old[0][:split].mean(0));evals,evecs=np.linalg.eigh(train)
        peak=int(np.argmax(evals[:,-1]));modes=evecs[:,:,-1].copy();v=modes[peak].copy()
        v*=np.exp(-1j*np.angle(v[np.argmax(abs(v))]))
        if a.fixed_mode_json is not None:
            prior=next(z for z in json.loads(a.fixed_mode_json.read_text()) if z['seed']==c['seed'] and z['Ns']==t.g.Ns)
            if prior['source_parameter_sha256']!=c['parameter_sha256'] or prior['physical']!=physical:
                raise ValueError('Independent fixed mode does not match frozen source/sector')
            ids=np.flatnonzero(np.all(np.isclose(q,prior['fixed_peak_q'],rtol=0,atol=1.e-10),axis=1))
            if len(ids)!=1:raise ValueError('Cannot identify independent fixed mode momentum')
            peak=int(ids[0]);v=np.array(prior['fixed_mode_real'])+1j*np.array(prior['fixed_mode_imag'])
            modes[peak]=v;split=0 # all new chains are independent of prior discovery
        mode_selection='independent_prior' if a.fixed_mode_json is not None else 'old_half_discovery'
        radius,far=distances(g,bonds)
        # Occupation is independent of the pair-ratio kernels and gives a
        # direct trace diagnostic. Include all sampled configurations.
        filled=np.zeros((len(x),g.Ns),bool)
        np.put_along_axis(filled,x,True,axis=1);flat=bonds.reshape(-1,2)
        occ_m=np.sum(filled[:,flat[:,0]]&filled[:,flat[:,1]],axis=1)
        m_chain=occ_m.reshape(-1,a.chains).mean(0)[split:]
        rec=dict(seed=c['seed'],source_fixture=str(path.name),source_parameter_sha256=c['parameter_sha256'],physical=physical,computed_images=len(sec.coeff),raw_norm_support=support,Ns=t.g.Ns,Nf=t.nf,samples=a.samples,chains=a.chains,
                 input_sha=hashlib.sha256(x.tobytes()+logs.tobytes()).hexdigest(),old_origins=a.origins,
                 sampling_cpu=sample_cpu,sampling_wall=sample_wall,sampler=sampler,
                 mode_selection=mode_selection,holdout_start=split,fixed_peak_q=q[peak].tolist(),fixed_peak_index=peak,fixed_mode_real=v.real.tolist(),
                 fixed_mode_imag=v.imag.tolist(),direct_pair_trace=stats(m_chain),
                 minimum_conditional_pair_eigenvalue=minpair,
                 minimum_conditional_rho_eigenvalue=minrho,pair_success=diag['pair_success'].tolist(),
                 conditional_pair_trace=diag['pair_trace'].tolist())
        saved={}
        for name,data,cpu,wall in [('old',old,oldcpu,oldwall)]+[('conditional_'+str(n),v[0],v[1],v[2]) for n,v in variants.items()]:
            pair,rho,spatial=data
            pairq=np.array([_fourier(phases,z) for z in pair[split:]])
            modevals=np.einsum('qi,cqij,qj->cq',modes.conj(),pairq,modes).real
            tail=np.einsum('i,cdij,j->cd',v.conj(),pair[split:],v)*phases[peak]
            vv,normal,connected=vertex(spatial[split:],bonds,dr,v,phases[peak],tail,far)
            rhoq=np.array([_fourier(phases,z) for z in rho[split:]])
            nk=np.trace(rhoq,axis1=-2,axis2=-1).real
            np.testing.assert_allclose(nk.sum(1),t.nf,rtol=1.e-10)
            trace=np.trace(pairq,axis1=-2,axis2=-1).real.sum(1)
            rec[name]=dict(cpu=cpu,wall=wall,fixed_lambda=stats(modevals[:,peak]),
                fixed_m2=stats(modevals[:,peak]/nc),fixed_far=stats(tail[:,far].real.mean(1)),
                wick_vertex={k:(None if val is None else float(val)) for k,val in vv.items()},
                pair_trace=stats(trace),pair_trace_minus_direct=stats(trace-m_chain),nk_sum=stats(nk.sum(1)),
                nk_mean=nk.mean(0).tolist(),nk_se=(nk.std(0,ddof=1)/np.sqrt(len(nk))).tolist(),
                pair_mode_means=modevals.mean(0).tolist() if split else None,
                pair_mode_se=(modevals.std(0,ddof=1)/np.sqrt(len(modevals))).tolist() if split else None)
            saved[name]=(modevals,nk,trace,tail[:,far].real.mean(1))
        f=rec['old']
        for n,v in variants.items():
            name='conditional_'+str(n);vnew=rec[name];newcpu=v[1]
            variance=(vnew['fixed_lambda']['se']/f['fixed_lambda']['se'])**2 if f['fixed_lambda']['se'] else np.inf
            vnew['paired_fixed_lambda_difference']=stats(saved[name][0][:,peak]-saved['old'][0][:,peak])
            vnew['paired_far_difference']=stats(saved[name][3]-saved['old'][3])
            vnew['paired_pair_trace_difference']=stats(saved[name][2]-saved['old'][2])
            dn=saved[name][1]-saved['old'][1]
            vnew['rho_nk_max_paired_mean_difference']=float(np.max(abs(dn.mean(0))))
            vnew['rho_nk_rms_SE_ratio']=float(np.linalg.norm(vnew['nk_se'])/np.linalg.norm(f['nk_se']))
            vnew['rho_nk_max_abs_z']=float(np.max(abs(dn.mean(0))/np.maximum(dn.std(0,ddof=1)/np.sqrt(len(dn)),1.e-12)))
            far_variance=(vnew['fixed_far']['se']/f['fixed_far']['se'])**2 if f['fixed_far']['se'] else np.inf
            vnew['fixed_far_variance_ratio']=far_variance
            vnew['equal_SE_far_cpu_speedup_including_sampler']=(sample_cpu+oldcpu)/(sample_cpu+newcpu)/far_variance
            vnew['same_frame_pair_repeat_fraction']=v[3].get('same_frame_pair_repeat_fraction',None)
            vnew['fixed_lambda_variance_ratio']=variance
            vnew['measurement_cpu_speedup']=oldcpu/newcpu
            vnew['equal_SE_cpu_speedup_including_sampler']=(sample_cpu+oldcpu)/(sample_cpu+newcpu)/variance
        print(json.dumps(rec,default=lambda z:z.item()),flush=True);rows.append(rec);a.output.write_text(json.dumps(rows,indent=2,default=lambda z:z.item())+'\n')
if __name__=='__main__':main()
