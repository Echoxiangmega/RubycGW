#!/usr/bin/env python3
"""Correlated two-state energy comparison in a sampled mixture.

Use independent frozen samples from BOTH states, then Bennett/bridge
normalization and exact coherent local energies of both wavefunctions on the
union of the pools. Sampling both supports avoids the invalid assumption
that a Slater/PF start has no nodes where the optimized state is nonzero.
A leave-one-independent-chain-out jackknife propagates normalization and
energy covariance. Report independent estimates and overlap diagnostics
even when the bridge is unreliable. No optimization or source changes.
"""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
from remeasure_vmc_competitors import read,source,prepare,interaction_counts
from fullpf_projected import ProjectedPool
from fullpf_projected_sampler import coherent_logs
from fullpf_stats import energy_diagnostics
import run_unrestricted_vmc as r

def bridge_ratio(log_ratio,n):
    """Solve equal-size two-sample bridge equation in log normalization."""
    d=np.asarray(log_ratio,dtype=float)
    if d.shape!=(2*n,) or n<2 or np.isnan(d).any():raise ValueError('Invalid bridge log ratios')
    if not np.isfinite(d[:n]).any() or not np.isfinite(d[n:]).any():
        raise ValueError('No observed cross-support in one or both pools')
    finite=d[np.isfinite(d)]
    def fun(z):
        return float(expit(d[:n]-z).mean()-expit(z-d[n:]).mean())
    lo=float(finite.min()-80.);hi=float(finite.max()+80.)
    if not fun(lo)>0 or not fun(hi)<0:
        raise ValueError('Unresolved bridge normalization')
    return float(brentq(fun,lo,hi,xtol=1e-11,rtol=1e-13))

def pair_estimate(log_ratio,e0,e1,n):
    """Consistent self-normalized mixture estimates, not finite-n unbiased."""
    z=bridge_ratio(log_ratio,n);p=expit(log_ratio-z)
    w0=2*expit(z-log_ratio);w1=2*p
    # All nodes passed by the caller have precisely zero weight and their
    # local energy is set to zero (not a numerical regularizer).
    mu0=float((w0@np.asarray(e0).real)/w0.sum());mu1=float((w1@np.asarray(e1).real)/w1.sum())
    diag=dict(log_Z1_over_Z0=z,overlap=float(np.mean(4*p*expit(z-log_ratio))),
              mixture_ESS0=float(w0.sum()**2/(w0@w0)),
              mixture_ESS1=float(w1.sum()**2/(w1@w1)),
              cross_support0=float(np.isfinite(log_ratio[:n]).mean()),
              cross_support1=float(np.isfinite(log_ratio[n:]).mean()))
    return mu0,mu1,diag

def jackknife_pair(log_ratio,e0,e1,n,chains):
    if n%chains or chains<4:raise ValueError('Use complete independent-chain frames')
    m0,m1,diag=pair_estimate(log_ratio,e0,e1,n);est=[]
    chain=np.arange(n)%chains
    for c in range(chains):
        keep=np.r_[chain!=c,chain!=c];k=int(np.sum(chain!=c))
        a,b,_=pair_estimate(log_ratio[keep],e0[keep],e1[keep],k)
        est.append([a,b,b-a])
    est=np.asarray(est);mean=est.mean(axis=0)
    se=np.sqrt((chains-1)/chains*np.sum((est-mean)**2,axis=0))
    return dict(E0=m0,E1=m1,delta=m1-m0,SE0=float(se[0]),SE1=float(se[1]),SE_delta=float(se[2]),
                jackknife_chains=chains,**diag)

def jackknife_affine_pair(log_ratio,e0,e1,slope,n,chains):
    """Paired affine estimate for H(V)=H(Vref)+(V-Vref)D.

    Each delete-chain solve normalizes BOTH sampled states once; retains
    full covariance of their energies and slopes (not independent errors).
    Exact for the frozen wavefunctions, not for reoptimized states.
    """
    if n%chains or chains<4 or any(len(q)!=2*n for q in (e0,e1,slope)):
        raise ValueError('Invalid affine bridge pools')
    def estimate(d,a,b,c,count):
        z=bridge_ratio(d,count)
        w0=expit(z-d);w1=expit(d-z)
        return np.array([w0@a.real/w0.sum(),w1@b.real/w1.sum(),
                         w0@c/w0.sum(),w1@c/w1.sum()])
    mean=estimate(log_ratio,e0,e1,slope,n)
    chain=np.arange(n)%chains
    rows=[]
    for c in range(chains):
        keep=np.r_[chain!=c,chain!=c]
        rows.append(estimate(log_ratio[keep],e0[keep],e1[keep],slope[keep],int(np.sum(chain!=c))))
    rows=np.asarray(rows);centered=rows-rows.mean(axis=0)
    covariance=(chains-1)/chains*(centered.T@centered)
    return mean,covariance

def affine_at_v(mean,covariance,dv):
    """Return same-pool energy difference and its covariance-propagated SE."""
    w=np.array([-1.,1.,-dv,dv])
    return float(w@mean),float(np.sqrt(max(0.,w@covariance@w)))

def affine_scan(result,e0,e1,slope,log_ratio,n,chains,reference_v,values,bridge_ok):
    """No new wavefunction calls; diagonal slope is measured on original union."""
    if not np.isfinite(slope).all() or len(slope)!=2*n:
        raise ValueError('Invalid saved interaction-count pool')
    rows=[]
    if bridge_ok:
        mean,cov=jackknife_affine_pair(log_ratio,e0,e1,slope,n,chains)
        result['affine_bridge']=dict(reference_V=reference_v,mean=mean.tolist(),
            covariance=cov.tolist(),coordinate_order=['E0','E1','D0','D1'],
            frozen_wavefunctions=True)
    for v in sorted(set(values)):
        dv=v-reference_v
        x0=e0[:n]+dv*slope[:n];x1=(e1[n:] if len(e1)==2*n else e1)+dv*slope[n:]
        d0=energy_diagnostics(x0,chains);d1=energy_diagnostics(x1,chains)
        row=dict(V=float(v),independent_E0=float(x0.mean().real),independent_E1=float(x1.mean().real),
            independent_delta=float((x1.mean()-x0.mean()).real),
            independent_SE_delta=float(np.hypot(d0['energy_chain_error'],d1['energy_chain_error'])),
            independent_Rhat0=d0.get('energy_split_rhat'),independent_Rhat1=d1.get('energy_split_rhat'))
        if bridge_ok:
            gap,se=affine_at_v(mean,cov,dv)
            row.update(bridge_E0=float(mean[0]+dv*mean[2]),bridge_E1=float(mean[1]+dv*mean[3]),
                    bridge_delta=gap,bridge_SE_delta=se,
                    overlap=result['bridge']['overlap'],mixing_warning=result['bridge']['mixing_warning'])
        rows.append(row)
    result['frozen_V_scan']=rows
    return rows

def state(path,threads):
    if isinstance(path,dict):c=path
    else:
        s=read(path/'summary.json');c=source(dict(run_dir=str(path),V=s['V'],E_per_site=s['E_per_site']))
    t,u,sec,p=prepare(c,threads)
    return c,t,u,sec,p

def draw(st,a,seed):
    c,t,u,sec,p=st
    if c['ansatz']=='slater':
        from slater_projected import SlaterSampler
        ch=SlaterSampler(t,sec,seed,a.chains,a.micro,a.global_probability,a.correction_span,a.raw_burn)
    else:
        from fullpf_projected_sampler import ProjectedSampler
        ch=ProjectedSampler(t,sec,seed,a.chains,a.micro,False,a.global_probability,a.pf_balanced_probability,a.raw_burn,a.correction_span)
    return ch.draw(u,a.samples,a.burn,a.thin)[0]

def prepare_state(st,x):
    c,t,u,sec,p=st
    if c['ansatz']=='slater':
        from slater_projected import image_logs
    else:
        from fullpf_projected_sampler import image_logs
    # Deduplicate roots across both pools. First compute only amplitudes,
    # so disjoint phases need not pay for cross-state local energies.
    unique,index=np.unique(x,axis=0,return_inverse=True)
    logs=image_logs(t.prepare(u),sec,unique)
    lp=coherent_logs(logs,sec);mask=np.isfinite(lp.real)
    return unique,index,logs,lp,mask

def eval_prepared(st,prepared,frames=None):
    c,t,u,sec,p=st
    if c['ansatz']=='slater':
        from slater_projected import evaluate
    else:
        from fullpf_projected import evaluate
    unique,index,logs,lp,mask=prepared
    ix=index if frames is None else index[frames]
    selected=np.unique(ix);valid=selected[mask[selected]]
    local=np.zeros(len(unique),complex)
    if len(valid):
        pool=ProjectedPool(sec,unique[valid],logs[valid])
        local[valid]=evaluate(t,u,sec,pool.occ,pool.logs,c['model']['V'])[0][pool.index]
    if not np.isfinite(local).all():raise FloatingPointError('Nonfinite evaluated nonnode local energies')
    return local[ix],dict(unique=len(unique),evaluated_nonnode_unique=len(valid),selected_unique=len(selected))

def eval_state(st,x):
    prepared=prepare_state(st,x);e,info=eval_prepared(st,prepared)
    return 2*prepared[3].real[prepared[1]],e,info

def overlap_screen(log_ratio,n):
    z=bridge_ratio(log_ratio,n)
    p=expit(log_ratio-z);w0=2*expit(z-log_ratio);w1=2*p
    return dict(log_Z1_over_Z0=z,overlap=float(np.mean(4*p*expit(z-log_ratio))),
          mixture_ESS0=float(w0.sum()**2/(w0@w0)),mixture_ESS1=float(w1.sum()**2/(w1@w1)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-a',type=Path);p.add_argument('--source-b',type=Path)
    p.add_argument('--plan',type=Path,help='Alternatively use two candidates from an immutable remeasurement plan')
    p.add_argument('--index-a',type=int,default=0);p.add_argument('--index-b',type=int,default=1)
    p.add_argument('--output',type=Path,required=True)
    for k,v in dict(samples=8192,chains=32,threads=3,micro=124,thin=2,burn=96,raw_burn=64,
                    correction_span=1,seed=923716,max_mib=8192).items():p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--global-probability',type=float,default=.01)
    p.add_argument('--pf-balanced-probability',type=float,default=.4)
    p.add_argument('--min-overlap',type=float,default=.1)
    p.add_argument('--V-values',nargs='+',type=float,help='Compare frozen states at these V without new sampling (including different source V)')
    a=p.parse_args()
    if a.plan and (a.source_a or a.source_b) or not a.plan and not (a.source_a and a.source_b):p.error('Choose --plan or both --source-a and --source-b')
    if min(a.samples,a.chains,a.threads,a.micro,a.thin,a.correction_span,a.max_mib)<1 or a.chains<4 or a.samples<4*a.chains or a.samples%a.chains or not 0<a.min_overlap<1:
        p.error('Invalid complete-chain sampling or overlap threshold')
    if not 0<=a.global_probability<1 or not 0<=a.pf_balanced_probability<1-a.global_probability:p.error('Invalid proposal probabilities')
    if a.V_values is not None and not np.isfinite(a.V_values).all():p.error('V-values must be finite')
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=True)
    from vmc_run_lock import writer_lock
    with writer_lock(root,'bridge'):
        return run(a,root)

def run(a,root):
    if a.plan:
        plan=read(a.plan)['candidates']
        if not (0<=a.index_a<len(plan) and 0<=a.index_b<len(plan)) or a.index_a==a.index_b:
            raise ValueError('Choose two distinct valid candidate indices')
        s0=state(plan[a.index_a],a.threads);s1=state(plan[a.index_b],a.threads)
    else:s0=state(a.source_a,a.threads);s1=state(a.source_b,a.threads)
    c0=s0[0];c1=s1[0]
    values=getattr(a,'V_values',None)
    v0=float(c0['model']['V']);v1=float(c1['model']['V'])
    if {k:v for k,v in c0['model'].items() if k!='V'}!={k:v for k,v in c1['model'].items() if k!='V'} or (v0!=v1 and values is None):
        raise ValueError('Both states must have the same model; different source V requires --V-values')
    # Same size alone is insufficient: the two candidate wavefunctions must
    # describe the same labelled hopping graph. Intra-triangle V is diagonal.
    for k in ('edge_i','edge_j','edge_t'):
        if not np.array_equal(getattr(s0[1],k),getattr(s1[1],k)):
            raise ValueError('Candidate hopping graphs differ')
    settings={k:v for k,v in vars(a).items() if k not in ('source_a','source_b','plan','index_a','index_b','output','max_mib','V_values')}
    ident=dict(candidate_0=c0,candidate_1=c1,settings=settings)
    # Conservative bound for both image-log arrays plus occupation and
    # temporary indexed copies. Large comparisons can reduce samples; the
    # bridge aims to reach a useful precision without huge independent pools.
    bound=2*a.samples*(32*(len(s0[3].coeff)+len(s1[3].coeff))+64*c0['model']['Nf'])
    if bound>a.max_mib*2**20:raise MemoryError('Paired image buffers exceed MAX_MIB; lower samples per state or increase memory limit')
    cf=root/'config.json';out=root/'summary.json';cache=root/'bridge_values.npz'
    if cf.exists() and read(cf)!=ident:raise ValueError('Bridge source or settings changed; choose new output')
    r.write_json(cf,ident);start=time.perf_counter()
    n=a.samples;Ns=c0['model']['Ns']
    if cache.exists():
        with np.load(cache,allow_pickle=False) as q:
            l0=q['l0'];l1=q['l1'];e0=q['e0'];e1=q['e1'];time_s=float(q['sampling_seconds']);time_e=float(q['evaluation_seconds'])
            cross=bool(q['cross_evaluated']) if 'cross_evaluated' in q else True
            screen=json.loads(q['overlap_screen'].item()) if 'overlap_screen' in q else None
            counts=q['interaction_counts'] if 'interaction_counts' in q else None
    else:
        x0=draw(s0,a,a.seed);x1=draw(s1,a,a.seed+1);time_s=time.perf_counter()-start
        x=np.concatenate([x0,x1]);counts=interaction_counts(x);st=time.perf_counter()
        p0=prepare_state(s0,x);p1=prepare_state(s1,x)
        l0=2*p0[3].real[p0[1]];l1=2*p1[3].real[p1[1]]
        if not np.isfinite(l0[:n]).all() or not np.isfinite(l1[n:]).all():
            raise ValueError('Native pool contains unexpected node')
        try:
            screen=overlap_screen(l1-l0,n)
            cross=screen['overlap']>=a.min_overlap and min(screen['mixture_ESS0'],screen['mixture_ESS1'])>=max(100,4*a.chains)
            if not cross:screen['reason']='Low probability overlap: skip cross-state local energies'
        except ValueError as exc:
            screen=dict(reason=str(exc));cross=False
        if cross:
            try:e0,d0=eval_prepared(s0,p0);e1,d1=eval_prepared(s1,p1)
            except (FloatingPointError,np.linalg.LinAlgError,ValueError) as exc:
                cross=False;screen['reason']='Cross-state local-energy evaluation failed: '+str(exc)
        if not cross:
            e0,d0=eval_prepared(s0,p0,slice(0,n));e1,d1=eval_prepared(s1,p1,slice(n,2*n))
        time_e=time.perf_counter()-st
        print(json.dumps(dict(sampling_seconds=time_s,evaluation_seconds=time_e,eval0=d0,eval1=d1,
                 cross_evaluated=cross,overlap_screen=screen)),flush=True)
        import run_fullpf_vap as vap
        vap.save_npz(cache,l0=l0,l1=l1,e0=e0,e1=e1,sampling_seconds=time_s,evaluation_seconds=time_e,
                     cross_evaluated=cross,overlap_screen=json.dumps(screen),interaction_counts=counts)
    if any(len(z)!=2*n for z in (l0,l1)) or any(len(z)!=(2*n if cross else n) for z in (e0,e1)) or not np.isfinite(l0[:n]).all() or not np.isfinite(l1[n:]).all():
        raise ValueError('Invalid saved bridge sample pool')
    if (values is not None or v0!=v1) and counts is None:
        raise ValueError('Old bridge cache lacks interaction counts; choose a new output for cross-V')
    if counts is not None and (len(counts)!=2*n or np.any(counts<0) or np.any(counts>c0['model']['Nf'])):
        raise ValueError('Invalid interaction count pool')
    # Convert the state-1 cached local energies to the same reference V as
    # state 0 before *any* comparison; preserve raw values on disk.
    if v0!=v1:
        e1=e1+(v0-v1)*(counts if cross else counts[n:])
    ea=e0[:n]/Ns;eb=(e1[n:] if cross else e1)/Ns
    da=energy_diagnostics(ea,a.chains);db=energy_diagnostics(eb,a.chains)
    independent=dict(E0=float(ea.mean().real),E1=float(eb.mean().real),SE0=da['energy_chain_error'],SE1=db['energy_chain_error'],
        delta=float((eb.mean()-ea.mean()).real),SE_delta=float(np.hypot(da['energy_chain_error'],db['energy_chain_error'])),
        ESS0=da.get('energy_ess_estimate'),ESS1=db.get('energy_ess_estimate'),
        Rhat0=da.get('energy_split_rhat'),Rhat1=db.get('energy_split_rhat'))
    result=dict(ident,independent=independent,sampling_seconds=time_s,evaluation_seconds=time_e,
                cross_evaluated=cross,overlap_screen=screen,reference_V=v0)
    try:
        if not cross:raise ValueError((screen or {}).get('reason','Cross energy not evaluated'))
        bridge=jackknife_pair(l1-l0,e0/Ns,e1/Ns,n,a.chains)
        ratio=independent['SE_delta']/bridge['SE_delta'] if bridge['SE_delta']>0 else None
        ok=bridge['overlap']>=a.min_overlap and min(bridge['mixture_ESS0'],bridge['mixture_ESS1'])>=max(100,4*a.chains)
        posterior=expit(l1-l0-bridge['log_Z1_over_Z0'])
        pdiag=[energy_diagnostics(q,a.chains) for q in (posterior[:n],posterior[n:])]
        warning=any(x.get('energy_split_rhat') is not None and x['energy_split_rhat']>1.05
                    for x in [da,db,*pdiag])
        bridge.update(resolved_overlap=bool(ok),SE_ratio_independent_over_bridge=ratio,
                      variance_reduction_estimate=None if ratio is None else ratio**2,
                      posterior_weight_mixing=[dict(ESS=q.get('energy_ess_estimate'),Rhat=q.get('energy_split_rhat')) for q in pdiag],
                      mixing_warning=bool(warning))
        result['bridge']=bridge
        result['status']=('bridge_overlap_resolved_mixing_warning' if warning else 'bridge_overlap_resolved') if ok else 'independent_only_low_overlap'
    except (ValueError,FloatingPointError) as exc:
        status='independent_only_low_overlap' if not cross and (screen or {}).get('reason','').startswith('Low probability overlap') else 'independent_only_unresolved_bridge'
        result.update(status=status,reason=str(exc))
    if values is not None:
        rows=affine_scan(result,e0/Ns,e1/Ns,counts/Ns,l1-l0,n,a.chains,v0,values,
                         bool(result.get('bridge',{}).get('resolved_overlap',False)))
        with (root/'frozen_V_pair.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    r.write_json(out,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('candidate_0','candidate_1','settings')},indent=2),flush=True)
    return result
if __name__=='__main__':main()
