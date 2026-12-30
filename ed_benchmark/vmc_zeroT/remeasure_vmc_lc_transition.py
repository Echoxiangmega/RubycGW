#!/usr/bin/env python3
"""Frozen-state LC transition matrix element in a two-state mixture.

Unlike an LC expectation value in a symmetry eigenstate, the off-diagonal
matrix element between different signed/parity sectors can diagnose the
finite-size symmetry-restored doublet. The normalization is identical to
competition_structure at q=0, before the same-triangle subtraction.
No pairing field, optimizer update, or phase selection is applied.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from remeasure_vmc_pair_bridge import state,draw,prepare_state,bridge_ratio,overlap_screen
from fullpf_projected_sampler import coherent_logs
from fullpf_projected_correlations import plans,_corr_kernel
from fullpf_kernels import parameters,_map
from unrestricted_observables import OrderAccumulator,transition
import run_unrestricted_vmc as runner

def lc_geometry(t):
    if abs(t.g.t['t'])<=0:raise ValueError('Undefined dimensionless current at t=0')
    acc=OrderAccumulator(t,np.ones(1))
    sites,op,_,_=plans(t,acc,False)
    sign=np.asarray([1 if i%6<3 else -1 for i in sites[:,0]])
    norm=abs(t.g.t['t'])/np.sqrt(3)*len(sites)
    return sites,op,sign,norm

def lc_symmetry_characters(t):
    """Check the physical q=0 LC operator under actual signed rotations."""
    if t.nf%2:return {}
    from fullpf_gauge_symmetry import verified_group
    sites,op,sign,norm=lc_geometry(t);ns=t.g.Ns
    mats=np.zeros((2,ns,ns),complex)
    for k,tri in enumerate(sites):
        mats[0][np.ix_(tri,tri)]+=op[k,:,:,0]/norm
        mats[1][np.ix_(tri,tri)]+=sign[k]*op[k,:,:,0]/norm
    group,_,_=verified_group(t.g,t.nf)
    out={}
    for name,(p,sg) in group.items():
        g=np.where(np.arange(ns)%6>=3,-1.,1.) if sg else np.ones(ns)
        transformed=mats[:,p][:,:,p]*g[None,:,None]*g[None,None,:]
        labels={}
        for i,label in enumerate(('LC_same','LC_opposite')):
            err=[float(np.max(abs(transformed[i]-c*mats[i]))) for c in (1,-1)]
            labels[label]=dict(character=(1 if err[0]<=err[1] else -1) if min(err)<1e-10 else None,
                               residual=min(err))
        out[name]=dict(gauge_compensated=bool(sg),**labels)
    return out

def diagonal_modes(t,occ):
    """Exact q=0 CO even/odd Pauli components and centered CDW."""
    from pseudospin_co_observables import charge_pseudospin_vertices
    nt=t.g.Ns//3;eta=np.where(np.arange(nt)%2==0,1.,-1.)
    co=charge_pseudospin_vertices(t.g).reshape(nt,2,t.g.Ns)
    even=co.sum(axis=0)/nt
    odd=np.einsum('t,tan->an',eta,co)/nt
    coeff=np.vstack([even,odd,np.ones(t.g.Ns)/nt,np.repeat(eta,3)/nt])
    out=np.empty((len(occ),6))
    for start in range(0,len(occ),2048):
        sl=slice(start,start+2048);out[sl]=coeff[:,occ[sl]].sum(axis=2).T
    out[:,4]-=t.nf/nt
    return out

def local_lc(st,prepared):
    """<x|L|psi>/<x|psi> on all nonnode unique roots."""
    c,t,u,sec,p=st;unique,index,logs,lp,mask=prepared
    sites,op,sign,norm=lc_geometry(t);out=np.zeros((len(unique),2),complex)
    ids=np.flatnonzero(mask)
    if not len(ids):return out
    prep=t.prepare(u);s=parameters(prep);anchors=np.empty(0,np.int64);edges=np.empty((0,2),np.int64)
    gauge=getattr(sec,'gauge_mask',None)
    def run(ii):
        x=unique[ii];ll=logs[ii];w=np.ones(len(ii))/len(ii)
        if c['ansatz']=='slater':
            from slater_correlations_native import _corr
            m,_,_,_=_corr(s,x,ll,sec.inverse,sec.coeff,sec.real,prep.jconstant,sites,op,anchors,
                           edges,w,True,gauge)
        else:
            m,_,_,_=_corr_kernel(s,x,ll,sec.inverse,sec.coeff,sec.real,prep.jconstant,sites,op,anchors,
                                edges,w,0,np.zeros(len(ii)),None,None,True,gauge)
        values=m[:,:,0].conj()
        return ii,np.column_stack([values.sum(axis=1),values@sign])/norm
    for ii,res in _map(run,np.array_split(ids,min(t.pf_threads,len(ids))),t.pf_threads):out[ii]=res
    return out

def node_lc(st,prepared,ref,z):
    """At projected psi nodes, compute Lpsi/reference amplitude explicitly.

    z is log(Z_st/Z_ref), so the returned ratio uses normalized amplitudes.
    No multiplication by a zero/infinite local estimator.
    """
    c,t,u,sec,p=st;unique,index,logs,lp,mask=prepared
    other=ref[3];valid=ref[4]&~mask
    out=np.zeros((len(unique),2),complex)
    if not valid.any():return out
    if not np.array_equal(unique,ref[0]):raise ValueError('Different roots for node operator')
    if c['ansatz']=='slater':
        from slater_projected import image_logs
    else:
        from fullpf_projected_sampler import image_logs
    sites,op,sign,norm=lc_geometry(t);prep=t.prepare(u)
    for idx in np.flatnonzero(valid):
        x=unique[idx:idx+1];targets=[];coef=[]
        for ti,tri in enumerate(sites):
            for a,k in enumerate(tri):
                for b,i in enumerate(tri):
                    v=op[ti,a,b,0].conj()
                    if not v:continue
                    y,fs,ok=transition(x,[('+',int(k)),('-',int(i))])
                    if ok[0]:
                        targets.append(y[0]);coef.append([v*fs[0],v*fs[0]*sign[ti]])
        if not targets:continue
        # Numerator is incoming Lpsi; outgoing Hermitian current element conjugated.
        ys,inv=np.unique(np.asarray(targets),axis=0,return_inverse=True);inv=inv.reshape(-1)
        vals=[]
        for start in range(0,len(ys),64):vals.append(coherent_logs(image_logs(prep,sec,ys[start:start+64]),sec))
        ratio=np.exp(np.concatenate(vals)-other[idx]-.5*z)
        out[idx]=ratio[inv]@np.asarray(coef)/norm
    if not np.isfinite(out).all():raise FloatingPointError('Nonfinite mixed node numerator')
    return out

def mixture_components(lp0,lp1,L0,L1,node0,node1,z,zref):
    """Return frame integrands for overlap, <0|L|1>, conj(<1|L|0>)."""
    a=np.isfinite(lp0.real);b=np.isfinite(lp1.real);both=a&b
    w=np.zeros(len(a),complex);d=lp1[both]-lp0[both]
    r=d.real-.5*z
    w[both]=2*np.exp(1j*d.imag-np.logaddexp(r,-r))
    direct=w[:,None]*L1
    reverse=w[:,None]*L0.conj()
    direct[a&~b]=2*node1[a&~b]*np.exp(-.5*(z-zref))
    reverse[~a&b]=2*node0[~a&b].conj()*np.exp(+.5*(z-zref))
    return w,direct,reverse

def report(lp0,lp1,L0,L1,node0,node1,indices,n,chains,zref,diagonal=None):
    lp0=lp0[indices];lp1=lp1[indices]
    L0,L1,node0,node1=(np.asarray(v)[indices] for v in (L0,L1,node0,node1))
    if diagonal is not None:diagonal=np.asarray(diagonal)[indices]
    d=2*(lp1.real-lp0.real)
    def evaluate(keep,n1):
        z=bridge_ratio(d[keep],n1)
        w,a,b=mixture_components(lp0[keep],lp1[keep],L0[keep],L1[keep],node0[keep],node1[keep],z,zref)
        result=np.r_[w.mean(),a.mean(0),b.mean(0),(a.mean(0)+b.mean(0))*.5]
        if diagonal is not None:result=np.r_[result,(w[:,None]*diagonal[keep]).mean(0)]
        return result
    allids=np.ones(len(d),bool);mean=evaluate(allids,n);jk=[]
    chain=np.tile(np.arange(n)%chains,2)
    for c in range(chains):jk.append(evaluate(chain!=c,n-n//chains))
    jk=np.asarray(jk)
    def se(v):return float(np.sqrt((chains-1)/chains*np.sum((v-v.mean())**2)))
    labels=('overlap','LC_same_direct','LC_opposite_direct','LC_same_reverse','LC_opposite_reverse','LC_same','LC_opposite')
    if diagonal is not None:labels+=('CO_even_x','CO_even_y','CO_odd_x','CO_odd_y','CDW_even','CDW_odd')
    out={}
    for k,(label,z) in enumerate(zip(labels,mean)):
        out[label]=dict(real=float(z.real),imag=float(z.imag),abs=float(abs(z)),abs_squared=float(abs(z)**2),
                        real_error=se(jk[:,k].real),imag_error=se(jk[:,k].imag),
                        abs_error=se(abs(jk[:,k])),abs_squared_error=se(abs(jk[:,k])**2))
    out['hermiticity_discrepancy']=[float(abs(mean[1]-mean[3])),float(abs(mean[2]-mean[4]))]
    out['hermiticity_diff_real_error']=[se((jk[:,1]-jk[:,3]).real),se((jk[:,2]-jk[:,4]).real)]
    out['hermiticity_diff_imag_error']=[se((jk[:,1]-jk[:,3]).imag),se((jk[:,2]-jk[:,4]).imag)]
    if diagonal is not None:
        for key,ids in [('CO_even',[7,8]),('CO_odd',[9,10])]:
            value=np.linalg.norm(mean[ids]);vjk=np.linalg.norm(jk[:,ids],axis=1)
            out[key]=dict(abs=float(value),abs_squared=float(value**2),abs_error=se(vjk),abs_squared_error=se(vjk**2))
    return out

def real_doublet_diagnostic(out):
    """Two-state Ritz span, only for distinct central real sectors at same Q.

    The measured off-diagonal current fixes opposite-current linear
    combinations. Orthogonality and zero H off-diagonal follow from
    inequivalent central spatial irreps; a mixed ordinary/signed label or
    an arbitrary pair of differently projected states does not suffice.
    """
    a=out['source_a'];b=out['source_b'];p=a.get('projection');q=b.get('projection')
    if not p or not q or p.get('q') is None or q.get('q') is None:return None
    if not p.get('time_reversal') or not q.get('time_reversal'):return None
    if not np.allclose(p['q'],q['q'],rtol=0,atol=1e-12):return None
    label=p.get('point','');other=q.get('point','')
    if label==other or label[:3]!=other[:3] or label[:3] not in ('sg_','lg_'):return None
    if bool(p.get('gauge_compensated'))!=bool(q.get('gauge_compensated')):return None
    m=out['LC_opposite'];z=complex(m['real'],m['imag'])
    if abs(z)==0:return None
    e0=float(a['prior_E_per_site']);e1=float(b['prior_E_per_site'])
    s0=a.get('prior_error_per_site');s1=b.get('prior_error_per_site')
    se=.5*float(np.hypot(s0,s1)) if s0 is not None and s1 is not None else None
    phase=float(-np.angle(z))
    return dict(orthogonal_real_central_sectors=True,
        positive_current_relative_phase=phase,negative_current_relative_phase=float((phase+np.pi+np.pi)%(2*np.pi)-np.pi),
        LC_opposite_magnitude=float(abs(z)),LC_opposite_magnitude_error=m.get('abs_error'),
        trial_superposition_E_per_site=(e0+e1)*.5,
        nominal_cost_above_lower_parent=abs(e0-e1)*.5,independent_SE_estimate=se,
        note='Normalized equal-amplitude two-state linear combinations; H offdiagonal is zero by distinct central spatial irreps. No new PF VAP, no ground-state or gap claim. Error assumes independent parent energy estimates; may be correlated.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-a',type=Path,required=True);p.add_argument('--source-b',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    for k,v in dict(samples=2048,chains=32,threads=3,micro=124,thin=2,burn=64,raw_burn=32,
                    correction_span=1,seed=2026).items():p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--global-probability',type=float,default=.01);p.add_argument('--pf-balanced-probability',type=float,default=.4)
    a=p.parse_args()
    if a.chains<4 or a.samples<4*a.chains or a.samples%a.chains: p.error('Complete independent chain frames required')
    sb=state(a.source_b,a.threads);sa=state(a.source_a,a.threads)
    if sa[0]['model']!=sb[0]['model']:p.error('Different physical models')
    if a.output.exists():p.error('Use a fresh output')
    a.output.mkdir(parents=True);start=time.perf_counter()
    x0=draw(sa,a,a.seed);x1=draw(sb,a,a.seed+1);x=np.concatenate([x0,x1])
    pa=prepare_state(sa,x);pb=prepare_state(sb,x);ids=pa[1].reshape(-1)
    if not np.array_equal(pa[0],pb[0]) or not np.array_equal(ids,pb[1].reshape(-1)):raise RuntimeError('Different sample deduplication')
    la,lb=pa[3],pb[3];d=2*(lb[ids].real-la[ids].real)
    diag=overlap_screen(d,a.samples)
    if diag['overlap']<.1:raise ValueError('Insufficient probability overlap to normalize a mixed matrix element')
    z=diag['log_Z1_over_Z0']
    A=local_lc(sa,pa);B=local_lc(sb,pb);nA=node_lc(sa,pa,pb,-z);nB=node_lc(sb,pb,pa,z)
    out=report(la,lb,A,B,nA,nB,ids,a.samples,a.chains,z,diagonal_modes(sa[1],pa[0]))
    out.update(source_a=sa[0],source_b=sb[0],samples_per_state=a.samples,chains=a.chains,
               unique_roots=len(pa[0]),nodes_A=int(np.sum(~pa[4])),nodes_B=int(np.sum(~pb[4])),
               bridge=diag,operator_symmetry=lc_symmetry_characters(sa[1]),seconds=time.perf_counter()-start,
               normalization='LC J/(abs(t)/sqrt(3)), sum signed triangles / Ntriangle, q=0; phase arbitrary, magnitude invariant')
    diagnostic=real_doublet_diagnostic(out)
    if diagnostic is not None:out['real_doublet_variational_span']=diagnostic
    runner.write_json(a.output/'summary.json',out)
    print(json.dumps({k:out[k] for k in ('LC_same','LC_opposite','CO_even','CO_odd','CDW_odd','overlap','bridge','hermiticity_discrepancy')},indent=2),flush=True)
if __name__=='__main__':main()
