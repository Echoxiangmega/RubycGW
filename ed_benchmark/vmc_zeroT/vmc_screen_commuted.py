"""Alternative PAV numerator via [H,P]=0, including exact raw-node correction.

For raw support S and any Hermitian projector commuting with H,
<psi|P H|psi> = <H psi|P psi>.
On x in S use E_loc(x)^* Ppsi(x)/psi(x). Contributions on y outside S
are not sampled: distribute them back to x in S along H_xy, with exact
Ppsi(y)/psi(x) in unsorted hopping-slot order. No image H truncation.
"""
import numpy as np
from fullpf_kernels import jit,parameters,_map
from fullpf_symmetry import Sector,projectors
from fullpf_sector_search import chain_estimate
from fullpf_projected import ProjectedPool
from slater_projected import _filled,_matrix,_checked,_root,_index
from slater_sparse_ratios import incoming,work_arrays,jastrow_field,green_ratio
from fullpf_gauge_symmetry import parity_B

@jit
def raw_nodes(s,constant,x,rawlog,ei,ej,et,V,reverse,work,cutoff):
    n=_filled(len(s[0]),x);a=_matrix(s,x,n);inv,safe=_checked(a)
    green=s[0]@inv if safe else np.empty((0,0),np.complex128)
    index=_index(len(n),x);field=jastrow_field(s,x)
    # Rare ill-conditioned roots recheck every neighboring amplitude directly.
    poorly_conditioned=not safe
    if safe:
        ma=0.;mi=0.
        for i in range(len(a)):
            aa=0.;ii=0.
            for j in range(len(a)):
                aa+=abs(a[i,j]);ii+=abs(inv[i,j])
            ma=max(ma,aa);mi=max(mi,ii)
        poorly_conditioned=ma*mi>1.e6
    e=0j;node_slots=np.empty(len(ei),np.int64);node_dst=np.empty(len(ei),np.int64);node_t=np.empty(len(ei),et.dtype);count=0
    for i in range(0,len(n),3):
        k=int(n[i])+int(n[i+1])+int(n[i+2]);e+=V*k*(k-1)/2
    # General cutoff can include near nodes. f(y)=0 for log |psi(y)| <=
    # fixed cutoff, independent of the sampled neighbor x. Default -inf.
    for k in range(len(ei)):
        i,j=ei[k],ej[k]
        if n[i]==n[j]:continue
        slot,dst=(index[i],j) if n[i] else (index[j],i)
        ratio=green_ratio(s,x,n,green,index,reverse,field,work,x[slot],dst) if safe else complex(np.nan,0)
        check=poorly_conditioned or not np.isfinite(ratio) or abs(ratio)<1e-7
        if not check and np.isfinite(cutoff):
            check=rawlog.real+np.log(abs(ratio))<=cutoff+1e-7
        if check:
            y=x.copy();y[slot]=dst;logy=_root(s,y,constant)
            ratio=np.exp(logy-rawlog)
            if logy.real<=cutoff:
                node_slots[count]=slot;node_dst[count]=dst;node_t[count]=et[k];count+=1
        e+=et[k]*ratio
    return e,node_slots[:count],node_dst[:count],node_t[:count]

@jit
def raw_batch(s,constant,occ,logs,ei,ej,et,V,cutoff):
    reverse=incoming(s);work=work_arrays(reverse)
    out=[]
    for i in range(len(occ)):out.append(raw_nodes(s,constant,occ[i],logs[i],ei,ej,et,V,reverse,work,cutoff))
    return out

def pf_raw_batch(t,p,s,x,raw,V,cutoff):
    """Use the exact existing PF observer to find near-zero hopping amplitudes."""
    from fullpf_kernels import _energy
    data=[]
    for start in range(0,len(x),32):
        batch=x[start:start+32];logs=raw[start:start+32]
        el,hops=_energy(s,batch,t.edge_i,t.edge_j,t.edge_t,V,True)
        if not np.isfinite(el).all():raise FloatingPointError('Nonfinite raw PF local energy')
        for i,occ in enumerate(batch):
            index=np.full(t.g.Ns,-1,np.int64);index[occ]=np.arange(len(occ))
            active=(index[t.edge_i]>=0)!=(index[t.edge_j]>=0)
            edges=np.flatnonzero(active)
            src=np.where(index[t.edge_i[edges]]>=0,t.edge_i[edges],t.edge_j[edges])
            dst=np.where(src==t.edge_i[edges],t.edge_j[edges],t.edge_i[edges])
            ratios=hops[i,edges,(src!=t.edge_i[edges]).astype(int)]
            check=(abs(ratios)<1.e-7)|~np.isfinite(ratios)
            if np.isfinite(cutoff):
                with np.errstate(divide='ignore'):
                    check|=(logs[i].real+np.log(abs(ratios))<=cutoff+1.e-7)
            e=el[i];slots=[];targets=[];weights=[]
            if np.any(check):
                ys=np.repeat(occ[None],int(np.sum(check)),axis=0)
                ss=index[src[check]];dd=dst[check];tt=t.edge_t[edges[check]]
                ys[np.arange(len(ys)),ss]=dd
                ly=p.logpsi(ys)
                correction=np.exp(ly-logs[i])
                e+=np.dot(tt,correction-ratios[check])
                flagged=ly.real<=cutoff
                slots=ss[flagged];targets=dd[flagged];weights=tt[flagged]
            data.append((e,slots,targets,weights))
    return data

def screen_commuted(t,theta,rows,V,samples,chain,burn,thin,chart=None,cutoff=-np.inf,drawn=None):
    """Same raw sample/complete projectors as direct PAV, alternate H estimator."""
    pf=t.ansatz=='pfaffian'
    if pf:
        from fullpf_projected_sampler import image_logs
        from fullpf_periodic_projection import quotient
    else:
        from slater_projected import image_logs

    p=t.prepare(theta);s=parameters(p)
    occ,logs,stats=chain.draw(theta,samples,burn,thin) if drawn is None else drawn
    if occ.shape!=(samples,t.nf) or logs.shape!=(samples,1):
        raise ValueError('Incompatible raw commuted screen pool')
    pool=ProjectedPool(chain.sector,occ,logs)
    maps={};entries=[]
    for r in rows:
        sec=projectors(t.g,r['momentum'],r['point'])
        if chart is not None:
            try:sec=quotient(chart,sec) if pf else chart.quotient(sec)
            except ValueError as e:
                if not ('zero by Bloch' in str(e) or 'incompatible with zero supercell momentum' in str(e)):raise
                entries.append(None);continue
        entry=[]
        mask=getattr(sec,'gauge_mask',None)
        if mask is None:mask=np.zeros(len(sec.coeff),bool)
        for m,c,sg in zip(sec.forward,sec.coeff,mask):
            if abs(c)<1e-15:continue
            key=tuple(m)
            if key not in maps:maps[key]=len(maps)
            entry.append((maps[key],c,sg))
        entries.append(entry)
    fw=np.asarray(list(maps),np.int64)
    sec=Sector(fw,np.argsort(fw,axis=1),np.ones(len(fw),complex),False,None,'none',0.)
    def project(ratios,sites):
        w=np.zeros((len(sites),len(rows)),complex);parity=parity_B(sites)
        for j,entry in enumerate(entries):
            if entry is None:continue
            ids,c,sg=zip(*entry);c=np.asarray(c)
            if any(sg):w[:,j]=np.sum(ratios[:,ids]*(c[None,:]*np.where(np.asarray(sg)[None,:],parity[:,None],1)),axis=1)
            else:w[:,j]=ratios[:,ids]@c
        return w
    W=np.zeros((len(pool.occ),len(rows)),complex);H=np.zeros_like(W)
    ee=np.zeros(len(pool.occ),complex);node_count=0
    for start in range(0,len(pool.occ),128):
        stop=min(start+128,len(pool.occ));x=pool.occ[start:stop];raw=pool.logs[start:stop,0]
        zi=image_logs(p,sec,x);ratio=np.exp(zi-raw[:,None]);w=project(ratio,x)
        cuts=np.array_split(np.arange(len(x)),min(t.pf_threads,len(x)))
        if pf:data=_map(lambda ix:pf_raw_batch(t,p,s,x[ix],raw[ix],V,cutoff),cuts,t.pf_threads)
        else:data=_map(lambda ix:raw_batch(s,p.jconstant,x[ix],raw[ix],t.edge_i,t.edge_j,t.edge_t,V,cutoff),cuts,t.pf_threads)
        data=[i for d in data for i in d]
        raw_el=np.asarray([d[0] for d in data])
        # Split f(x) for raw term; if raw sampled x is below cutoff, its
        # diagonal correction is added along with the neighbor corrections.
        live=raw.real>cutoff
        h=w*raw_el.conj()[:,None]*live[:,None]
        if not np.all(live):
            from remeasure_vmc_competitors import interaction_counts
            h[~live]+=w[~live]*(V*interaction_counts(x[~live]))[:,None]
        ys=[];parent=[];weights=[]
        for i,(_,slots,dsts,ts) in enumerate(data):
            for slot,dst,tt in zip(slots,dsts,ts):
                y=x[i].copy();y[slot]=dst;ys.append(y);parent.append(i);weights.append(tt)
        if ys:
            ys=np.asarray(ys,np.int64);parent=np.asarray(parent,np.int64);weights=np.asarray(weights)
            # Sparse states can have many exact node transitions. Bound
            # temporary image buffers instead of forming all node roots at once.
            for lo in range(0,len(ys),128):
                sl=slice(lo,lo+128)
                yy=image_logs(p,sec,ys[sl]);corr=project(np.exp(yy-raw[parent[sl],None]),ys[sl])*weights[sl,None]
                np.add.at(h,parent[sl],corr)
            node_count+=len(ys)
        W[start:stop]=w;H[start:stop]=h/t.g.Ns;ee[start:stop]=raw_el/t.g.Ns
    wr=float(np.max(abs(W.sum(axis=1)-1)))
    hr=float(np.max(abs(H.sum(axis=1)-ee.conj()))) if cutoff==-np.inf else None
    if wr>1e-7 or (hr is not None and hr>1e-7*max(1,float(np.max(abs(ee))))):
        raise ValueError(f'Sector resolution of identity failed: {wr} {hr}')
    W,H=W[pool.index],H[pool.index]
    result=[dict(r,**chain_estimate(W[:,i],H[:,i],chain.chains),
        weight_imag=float(W[:,i].mean().imag),numerator_imag=float(H[:,i].mean().imag)) for i,r in enumerate(rows)]
    for i,e in enumerate(entries):
        if e is None:result[i].update(status='zero_by_supercell',weight=0.,weight_error=0.,pav_E_per_site=None,pav_E_per_site_error=None)
    return dict(estimator='commuted_H_left_explicit_node_correction_v1',samples=samples,unique_images=len(maps),unique_configurations=len(pool.occ),node_hops=node_count,
        weight_completeness_max=wr,energy_completeness_max=hr,raw_energy_per_site=float(pool.weights@ee.real),sampler=stats,sectors=result)

def guard_reason(result,t):
    """Conservative exploratory screen policy; no claim of rigorous ranking.
    Resolve all weights exactly; if any resolved PAV ratio is too noisy,
    recompute direct H image sums. Unresolved weights remain unresolved.
    """
    scale=max(abs(float(t.g.t['t'])),1.e-12)
    for row in result['sectors']:
        if row.get('status')!='resolved':continue
        e=row.get('pav_E_per_site');err=row.get('pav_E_per_site_error')
        if e is None or err is None or not np.isfinite(e+err) or err>.01*scale:
            return 'resolved sector PAV error exceeds 0.01|t| per site: '+str(row.get('id'))
    return None
