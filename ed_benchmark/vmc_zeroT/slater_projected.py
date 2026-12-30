"""Native determinant/Jastrow/backflow coherent projection, with no pairing.

Fermion signs are retained by evaluating unsorted pulled-back particle slots.
All image sums are coherent (not mixtures); the mixture is only a proposal
distribution, corrected by an exact outer Metropolis test.
"""
import numpy as np
from fullpf_kernels import jit, _map, proposals, balance_choices, parameters, _stable, _empty_on_filled, _balanced_on_filled
from fullpf_projected_sampler import _signed_image_logs, _gauge_parity, intrinsic_log_and_coeff, apply_gauge_logs
from fullpf_projected_sampler import _parts, _pick, _pull, coherent_logs, correction_schedule
from fullpf_projected import ProjectedPool, sr_system
from slater_sparse_ratios import incoming,jastrow_field,jastrow_change,work_arrays,changed_rows,small_det,green_ratio as sparse_ratio

@jit
def _filled(ns,x):
    n=np.zeros(ns,np.bool_)
    for i in x:n[i]=True
    return n

@jit
def _slater_row(s,u,n):
    q,sites,b,nu,_,_=s
    row=q[u].copy()
    for k in range(sites.shape[1]):
        j=sites[u,k]
        w=b[u,k]*((1. if n[j] else 0.)-nu)
        if w!=0:
            for a in range(len(row)):row[a]+=w*q[j,a]
    return row

@jit
def _matrix(s,x,n):
    a=np.empty((len(x),len(x)),np.complex128)
    for k,u in enumerate(x):a[k]=_slater_row(s,u,n)
    return a

@jit
def _jastrow(s,x,constant):
    j,jr,nu=s[4],s[5],s[3]
    z=constant
    for u in x:
        z-=nu*jr[u]
        for v in x:z+=.5*j[u,v]
    return z

@jit
def _logdet(a):
    sign,logabs=np.linalg.slogdet(a)
    return complex(logabs,np.angle(sign))

@jit
def _root(s,x,constant):
    return _logdet(_matrix(s,x,_filled(len(s[0]),x)))+_jastrow(s,x,constant)

@jit
def _images(s,inverse,x,constant,shared_j=False,gauge_mask=None):
    logs=np.empty(len(inverse),np.complex128)
    if shared_j:
        j0=_jastrow(s,x,constant)
        for h in range(len(inverse)):
            y=inverse[h,x]
            logs[h]=_logdet(_matrix(s,y,_filled(len(s[0]),y)))+j0
    else:
        for h in range(len(inverse)):logs[h]=_root(s,inverse[h,x],constant)
    return _signed_image_logs(logs,x,gauge_mask)

@jit
def _image_batch(s,inverse,x,constant,shared_j=False):
    logs=np.empty((len(x),len(inverse)),np.complex128)
    for k in range(len(x)):logs[k]=_images(s,inverse,x[k],constant,shared_j)
    return logs

def image_logs(prep,sector,occ):
    occ=np.ascontiguousarray(occ,np.int64)
    shared=len(sector.coeff)>1 and _invariant_jastrow(prep.trial,sector)
    return apply_gauge_logs(np.vstack(_map(lambda x:_image_batch(parameters(prep),sector.inverse,x,prep.jconstant,shared),
                          np.array_split(occ,min(prep.trial.pf_threads,len(occ))),prep.trial.pf_threads)),sector,occ)

@jit
def _hop(s,x,n,a,inv,slot,dst):
    """Exact changed rows; unchanged occupied slots have only two column
    contributions to dR (the source/destination density changes)."""
    src=x[slot];sites,b=s[1],s[2];q=s[0];nf=len(x)
    ids=np.empty(nf,np.int64);cs=np.empty(nf,np.complex128);cd=np.empty(nf,np.complex128)
    rank=0
    for i,u in enumerate(x):
        bs=bd=0j
        if i!=slot:
            for k in range(sites.shape[1]):
                if sites[u,k]==src:bs-=b[u,k]
                if sites[u,k]==dst:bd+=b[u,k]
        if i==slot or bs!=0 or bd!=0:
            ids[rank]=i;cs[rank]=bs;cd[rank]=bd;rank+=1
    ids=ids[:rank]
    d=np.empty((rank,nf),np.complex128)
    n[src]=False;n[dst]=True
    for k,i in enumerate(ids):
        if i==slot:d[k]=_slater_row(s,dst,n)-a[i]
        else:
            for j in range(nf):d[k,j]=cs[k]*q[src,j]+cd[k]*q[dst,j]
    n[src]=True;n[dst]=False
    col=np.ascontiguousarray(inv[:,ids])
    if rank==1:
        small=np.empty((1,1),np.complex128)
        z=1.+0j
        for j in range(nf):z+=d[0,j]*col[j,0]
        small[0,0]=z;ratio=z
    else:
        small=d@col+np.eye(rank,dtype=np.complex128)
        ratio=np.linalg.det(small)
    j,jr,nu=s[4],s[5],s[3]
    dj=-nu*(jr[dst]-jr[src])+.5*(j[src,src]+j[dst,dst]-2*j[src,dst])
    for u in x:dj+=j[dst,u]-j[src,u]
    return ratio*np.exp(dj),ids,d,col,small,dj

@jit
def _hop_sparse(s,x,n,index,reverse,field,work,a,inv,slot,dst):
    src=x[slot];q=s[0];nf=len(x);ids,coef,_=work
    rank=changed_rows(reverse,index,src,dst,-1,-1,ids,coef)
    d=np.empty((rank,nf),np.complex128)
    n[src]=False;n[dst]=True
    d[0]=_slater_row(s,dst,n)-a[slot]
    for k in range(1,rank):
        for j in range(nf):d[k,j]=coef[k,0]*q[src,j]+coef[k,1]*q[dst,j]
    n[src]=True;n[dst]=False
    col=np.ascontiguousarray(inv[:,ids[:rank]])
    if rank==1:
        small=np.empty((1,1),np.complex128);z=1.+0j
        for j in range(nf):z+=d[0,j]*col[j,0]
        small[0,0]=z
    else:small=d@col+np.eye(rank,dtype=np.complex128)
    dj=jastrow_change(s[4],field,src,dst,-1,-1)
    return small_det(small,rank)*np.exp(dj),ids[:rank],d,col,small,dj

@jit
def _index(ns,x):
    index=np.full(ns,-1,np.int64)
    for i,u in enumerate(x):index[u]=i
    return index

@jit
def _green_ratio(s,x,n,green,slot,dst):
    """Ratio-only Woodbury using Q A^{-1}, without any Nf-length products
    per hopping edge. Moved row is the complete new backflow row; other
    changed rows contain only the two changed densities."""
    src=x[slot];sites,b,nu=s[1],s[2],s[3]
    ids=np.empty(len(x),np.int64);cs=np.empty(len(x),np.complex128);cd=np.empty(len(x),np.complex128)
    rank=0
    for i,u in enumerate(x):
        bs=bd=0j
        if i!=slot:
            for k in range(sites.shape[1]):
                if sites[u,k]==src:bs-=b[u,k]
                if sites[u,k]==dst:bd+=b[u,k]
        if i==slot or bs!=0 or bd!=0:
            ids[rank]=i;cs[rank]=bs;cd[rank]=bd;rank+=1
    small=np.empty((rank,rank),np.complex128)
    n[src]=False;n[dst]=True
    for k in range(rank):
        i=ids[k]
        for j in range(rank):
            c=ids[j]
            if i==slot:
                val=green[dst,c]
                for l in range(sites.shape[1]):
                    u=sites[dst,l]
                    val+=b[dst,l]*((1. if n[u] else 0.)-nu)*green[u,c]
                small[k,j]=val
            else:
                small[k,j]=(1. if k==j else 0.)+cs[k]*green[src,c]+cd[k]*green[dst,c]
    n[src]=True;n[dst]=False
    j,jr=s[4],s[5]
    dj=-nu*(jr[dst]-jr[src])+.5*(j[src,src]+j[dst,dst]-2*j[src,dst])
    for u in x:dj+=j[dst,u]-j[src,u]
    return (small[0,0] if rank==1 else np.linalg.det(small))*np.exp(dj)

@jit
def _checked(a):
    """Reject singular or numerically unsafe roots, never floor amplitudes."""
    inv=np.zeros_like(a)
    try:
        inv=np.linalg.inv(a)
    except Exception:
        return inv,False
    return inv,_stable(a,inv,True)

@jit
def _jhop(s,x,src,dst):
    j,jr,nu=s[4],s[5],s[3]
    dj=-nu*(jr[dst]-jr[src])+.5*(j[src,src]+j[dst,dst]-2*j[src,dst])
    for u in x:dj+=j[dst,u]-j[src,u]
    return dj

@jit
def _raw_walk(s,constant,x,slots,empties,glob,repl,logu,balance,local_filter,global_filter,reverse,resume=None):
    """Exact raw kernel with determinant Woodbury updates and rebuild guard.

    Balanced proposals preserve the intra-triangle interaction, and the
    reverse has equal proposal weight. Factorized acceptance is optional
    (each factor satisfies detailed balance, and the product does too).
    """
    x=x.copy()
    n=_filled(len(s[0]),x);index=_index(len(n),x)
    since=0;reuse=False
    if resume is not None:
        last,mat,old,steps,valid,lp0,field0=resume
        if valid:
            lookup=_index(len(n),last);order=lookup[x]
            if np.min(order)<0:raise ValueError('Inconsistent Slater cached endpoint')
            a=np.ascontiguousarray(mat[order]);inv=np.ascontiguousarray(old[:,order])
            lp=complex(lp0.real,0.);safe=True;since=steps;field=field0.copy();reuse=True
    if not reuse:
        a=_matrix(s,x,n);lp=_logdet(a)+_jastrow(s,x,constant)
        inv,safe=_checked(a);field=jastrow_field(s,x)
    accepted=0;nbal=abal=filtered=0
    work=work_arrays(reverse)
    for k in range(len(slots)):
        slot=slots[k];balanced=False;threshold=logu[k]
        if glob[k]>=0:
            y=repl[glob[k]].copy()
            if global_filter:
                dj=_jastrow(s,y,constant)-_jastrow(s,x,constant)
                if threshold>=2*dj:filtered+=1;continue
                threshold+=max(0.,2*dj)
        else:
            y=x.copy()
            if len(balance) and balance[k]>=0:
                balanced=True;nbal+=1
                y[slot]=_balanced_on_filled(x[slot],n,balance[k])
                if y[slot]==x[slot]:continue
            else:y[slot]=_empty_on_filled(n,empties[k])
            if local_filter:
                dj=jastrow_change(s[4],field,x[slot],y[slot],-1,-1)
                if threshold>=2*dj:filtered+=1;continue
                threshold+=max(0.,2*dj)
        use=glob[k]<0 and safe
        if use:
            ratio,ids,d,col,small,dj=_hop_sparse(s,x,n,index,reverse,field,work,a,inv,slot,y[slot])
            if not np.isfinite(ratio) or abs(ratio)<1.e-10:
                ln=_root(s,y,constant)
                if threshold<2*(ln.real-lp.real):
                    x=y;n=_filled(len(n),x);a=_matrix(s,x,n);lp=ln
                    index=_index(len(n),x);field=jastrow_field(s,x)
                    inv,safe=_checked(a);since=0;accepted+=1;abal+=int(balanced)
                continue
            take=threshold<2*np.log(abs(ratio))
            if not take:continue
            src=x[slot];dst=y[slot]
            index[src]=-1;index[dst]=slot;n[src]=False;n[dst]=True
            for i in range(len(field)):field[i]+=s[4][dst,i]-s[4][src,i]
            x=y;accepted+=1;abal+=int(balanced);since+=1
            lp+=np.log(ratio)
            for ii,i in enumerate(ids):a[i]+=d[ii]
            if since<32:
                try:
                    right=d@inv
                    inv-=col@(right/small[0,0] if len(ids)==1 else np.linalg.solve(small,right))
                    safe=np.isfinite(inv).all()
                except Exception:safe=False
                if safe and since%8==0:
                    safe=_stable(a,inv,True)
                if safe:continue
            a=_matrix(s,x,n);lp=_logdet(a)+_jastrow(s,x,constant)
            field=jastrow_field(s,x)
            inv,safe=_checked(a);since=0
        else:
            ln=_root(s,y,constant)
            if threshold<2*(ln.real-lp.real):
                x=y;n=_filled(len(n),x);a=_matrix(s,x,n);lp=ln
                index=_index(len(n),x);field=jastrow_field(s,x)
                inv,safe=_checked(a);since=0;accepted+=1;abal+=int(balanced)
    return x,accepted,nbal,abal,filtered,(x,a,inv,since,safe,lp,field)

@jit
def _walk(s,constant,inverse,forward,coeff,real,start,logs,
          slots,empties,glob,repl,logu,balance,pick,outer,bounds,warm,stride,frames,local_filter,global_filter,shared_j=False,gauge_mask=None):
    x=start.copy();a,den,scale,corr=_parts(logs,coeff,real)
    saved=np.empty((frames,len(x)),np.int64)
    amplitudes=np.empty((frames,len(coeff)),np.complex128)
    accepted=moved=inner=nodes=nbal=abal=filtered=0
    reverse=incoming(s);last=None;previous_image=-1
    for step in range(len(outer)):
        idx=_pick(a,pick[step]);lo,hi=bounds[step],bounds[step+1]
        cache=last if idx==previous_image else None
        z,acc,nb,ab,ff,last=_raw_walk(s,constant,inverse[idx,x],slots[lo:hi],empties[lo:hi],
                        glob[lo:hi],repl,logu[lo:hi],balance[lo:hi],local_filter,global_filter,reverse,cache)
        previous_image=idx
        inner+=acc;nbal+=nb;abal+=ab;filtered+=ff
        y=np.sort(forward[idx,z])
        if np.array_equal(x,y):accepted+=1
        else:
            ly=_images(s,inverse,y,constant,shared_j,gauge_mask)
            b,dy,sy,cy=_parts(ly,coeff,real)
            nodes+=int(dy==0)
            if outer[step]<cy-corr:
                x,logs,a,den,scale,corr=y,ly,b,dy,sy,cy
                accepted+=1;moved+=1
            else:last=None;previous_image=-1
        if step>=warm and (step+1-warm)%stride==0:
            k=(step+1-warm)//stride-1
            saved[k]=x;amplitudes[k]=logs
    return saved,amplitudes,np.array([accepted,moved,inner,nodes,nbal,abal,filtered])

class SlaterSampler:
    def __init__(self,trial,sector,seed,chains,micro,global_probability=.01,
                 correction_span=1,raw_burn=0,balanced_probability=0.,local_filter=False,global_filter=False):
        self.trial,self.sector,self.chains,self.micro=trial,sector,chains,micro
        self.rng=np.random.default_rng(seed);self.occ=None
        self.global_probability,self.correction_span=global_probability,correction_span
        self.raw_burn=raw_burn
        self.balanced_probability=balanced_probability
        self.local_filter,self.global_filter=local_filter,global_filter
        if not 0<=balanced_probability<1-global_probability:raise ValueError("Invalid balanced proposal fraction")
        self._endpoint=None

    def retain_endpoints(self,theta,pool,logs):
        self._endpoint=(theta.copy(),self.occ.copy(),logs[pool.index[-self.chains:]].copy())

    def draw(self,theta,samples,burn,thin):
        if samples<self.chains or samples%self.chains or burn<0 or thin<1:
            raise ValueError('Use complete chain frames')
        t,sec=self.trial,self.sector;prep=t.prepare(theta);s=parameters(prep)
        if self.occ is None:
            self.occ=np.stack([np.sort(self.rng.choice(t.g.Ns,t.nf,replace=False)) for _ in range(self.chains)])
            if self.raw_burn:
                from fullpf_symmetry import projectors
                raw=SlaterSampler(t,projectors(t.g,'off','none'),int(self.rng.integers(2**62)),
                                  self.chains,self.micro,self.global_probability,self.correction_span,
                                  balanced_probability=self.balanced_probability,local_filter=self.local_filter,global_filter=self.global_filter)
                self.occ=raw.draw(theta,self.chains,self.raw_burn,1)[0]
        ep,self._endpoint=self._endpoint,None
        logs=ep[2] if ep is not None and np.array_equal(ep[0],theta) and np.array_equal(ep[1],self.occ) else image_logs(prep,sec,self.occ)
        for _ in range(128):
            bad=np.flatnonzero(~np.isfinite(coherent_logs(logs,sec).real))
            if not len(bad):break
            for i in bad:self.occ[i]=np.sort(self.rng.choice(t.g.Ns,t.nf,replace=False))
            logs[bad]=image_logs(prep,sec,self.occ[bad])
        else:raise ValueError('No nonzero projected starts. Check sector, TR phase or seed symmetry')
        frames=samples//self.chains;steps=burn+frames*thin
        bounds,warm,stride=correction_schedule(burn,thin,frames,self.micro,self.correction_span)
        slots,empty,glob,repl,logu=proposals(self.rng,self.chains,steps*self.micro,t.g.Ns,t.nf,self.global_probability)
        balance=balance_choices(self.rng,slots.shape,self.balanced_probability,self.global_probability)
        shape=(self.chains,len(bounds)-1)
        shared_j=len(sec.coeff)>1 and _invariant_jastrow(t,sec)
        pick=self.rng.random(shape);outer=np.log(self.rng.random(shape))
        def run(i):
            return _walk(s,prep.jconstant,sec.inverse,sec.forward,sec.coeff,sec.real,self.occ[i],logs[i],
                         slots[i],empty[i],glob[i],repl,logu[i],balance[i],pick[i],outer[i],bounds,warm,stride,frames,self.local_filter,self.global_filter,shared_j,getattr(sec,'gauge_mask',None))
        res=_map(run,list(range(self.chains)),t.pf_threads)
        occ=np.stack([v[0] for v in res],axis=1).reshape(samples,-1)
        logs=np.stack([v[1] for v in res],axis=1).reshape(samples,-1)
        self.occ=occ[-self.chains:].copy()
        acc,moved,inner,nodes,nbal,abal,filtered=np.sum([v[2] for v in res],axis=0)
        total=self.chains*(len(bounds)-1)
        return occ,logs,dict(acceptance=float(acc/total),moved=float(moved/total),
            inner_acceptance=float(inner/(self.chains*steps*self.micro)),proposed_nodes=int(nodes),
            balanced_proposals=int(nbal),balanced_acceptance=float(abal/nbal) if nbal else None,filter_rejections=int(filtered))

@jit
def _raw_el(s,constant,x,edges_i,edges_j,edge_t,V,reverse,work,known_log=0j,use_log=False,known_field=None,known_j=0.,use_j=False):
    # The exact signed root log from the sampler is already available for
    # the training/evaluation pool. Skip a second LU of the same determinant;
    # if it is a node, leave Hpsi to the exact absolute fallback.
    n=_filled(len(s[0]),x)
    if use_log and not np.isfinite(known_log.real):
        empty=np.empty((0,0),np.complex128)
        return known_log,complex(np.nan,0),empty,empty,False
    a=_matrix(s,x,n)
    log=known_log if use_log else _logdet(a)+(known_j if use_j else _jastrow(s,x,constant))
    if not np.isfinite(log.real):
        empty=np.empty((0,0),np.complex128)
        return log,complex(np.nan,0),empty,empty,False
    inv,safe=_checked(a)
    green=s[0]@inv if safe else np.empty((0,0),np.complex128)
    idx=np.full(len(n),-1,np.int64)
    for i,u in enumerate(x):idx[u]=i
    field=jastrow_field(s,x) if known_field is None else known_field
    e=0j
    for i in range(0,len(n),3):
        k=(1 if n[i] else 0)+(1 if n[i+1] else 0)+(1 if n[i+2] else 0);e+=V*k*(k-1)/2
    for k in range(len(edges_i)):
        i,j=edges_i[k],edges_j[k]
        if n[i]==n[j]:continue
        slot,dst=(idx[i],j) if n[i] else (idx[j],i)
        if safe:
            ratio=sparse_ratio(s,x,n,green,idx,reverse,field,work,x[slot],dst)
        if not safe or not np.isfinite(ratio):
            y=x.copy();y[slot]=dst;ratio=np.exp(_root(s,y,constant)-log)
        e+=edge_t[k]*ratio
    return log,e,green,inv,safe

@jit
def _features(x,nu,jm,jr,jc):
    f=jc.copy()
    for k in range(len(f)):
        for i in x:
            f[k]-=nu*jr[k,i]
            for j in x:f[k]+=.5*jm[k,i,j]
    return f

def _invariant_jastrow(t,sec):
    # The same orbital Jastrow coefficients must multiply all symmetry
    # images, not just a permutation of channels. Cache verified geometry
    # maps, independent of theta, to avoid repeated dense comparisons.
    cache=getattr(t,'_slater_jastrow_invariance',{})
    t._slater_jastrow_invariance=cache
    for p in sec.inverse:
        key=p.tobytes()
        if key not in cache:
            cache[key]=bool(np.array_equal(t.jmats[:,p[:,None],p[None,:]],t.jmats))
        if not cache[key]:return False
    return True

@jit
def _add_derivative(s,x,inv,green,bm,targets,nb,weight,z,index,factor,norb):
    """Accumulate occupied/backflow rows directly, avoiding a dense
    Ns*Nf temporary and whole-vector add for every symmetry image."""
    ns,nf=s[0].shape;sites,b,nu=s[1],s[2],s[3]
    n=_filled(ns,x)
    for i,u in enumerate(x):
        # Inverse is column-major after LAPACK, so this occupied column
        # is contiguous; the destination orbital row is also contiguous.
        for a in range(nf):
            if index.size:z[index[u,a]]+=weight*factor[u,a]*inv[a,i]
            else:z[u*nf+a]+=weight*inv[a,i]
        for k in range(sites.shape[1]):
            j=sites[u,k];w=weight*b[u,k]*((1. if n[j] else 0.)-nu)
            if w!=0:
                for a in range(nf):
                    if index.size:z[index[j,a]]+=w*factor[j,a]*inv[a,i]
                    else:z[j*nf+a]+=w*inv[a,i]
        for j in targets[u]:
            for k in range(nb):
                if bm[k,u,j]!=0:
                    z[norb+k]+=weight*bm[k,u,j]*((1. if n[j] else 0.)-nu)*green[j,i]

@jit
def _eval_chunk(s,constant,inverse,coeff,real,occ,logs,edges_i,edges_j,edge_t,V,grad,
                bm,targets,jm,jr,jc,nb,shared_j,index,factor,norb,out,z,j,gauge_mask=None):
    bad=np.zeros((len(occ),len(coeff)),np.bool_)
    reverse=incoming(s);work=work_arrays(reverse)
    field=np.empty(len(s[0]))
    for i in range(len(occ)):
        field0=jastrow_field(s,occ[i]) if shared_j else field
        aa,den,scale,_=_parts(logs[i],coeff,real)
        if den==0:raise ValueError('Projected root is a node')
        gp=_gauge_parity(occ[i]) if gauge_mask is not None else 1
        for h in range(len(coeff)):
            if coeff[h]==0:continue
            x=inverse[h,occ[i]]
            rawlog=logs[i,h]-(1j*np.pi if gp<0 and gauge_mask is not None and gauge_mask[h] else 0j)
            if shared_j:
                field[inverse[h]]=field0
                log,el,green,inv,safe=_raw_el(s,constant,x,edges_i,edges_j,edge_t,V,reverse,work,rawlog,True,field)
            else:
                log,el,green,inv,safe=_raw_el(s,constant,x,edges_i,edges_j,edge_t,V,reverse,work,rawlog,True)
            if not np.isfinite(el) or (grad and not safe):
                bad[i,h]=True;continue
            out[i]+=aa[h]*el
            if grad:
                _add_derivative(s,x,inv,green,bm,targets,nb,aa[h],z[i],index,factor,norb)
                if not shared_j:j[i]+=aa[h]*_features(x,s[3],jm,jr,jc)
        if grad and shared_j:j[i]=den*_features(occ[i],s[3],jm,jr,jc)
    return bad

def evaluate(trial,theta,sec,occ,logs,V,grad=False,max_mib=3072,chart=None,image_energy=None):
    """Coherent energy and compressed analytic tangent, including image nodes."""
    t=trial;p=t.prepare(theta);s=parameters(p);m=len(occ)
    if image_energy is not None and (grad or image_energy.shape!=logs.shape):
        raise ValueError('Candidate image energies require a complete energy-only evaluation')
    norb=t.norb if chart is None else chart.norb
    index=np.empty((0,0),np.int64) if chart is None else chart.index
    factor=np.empty((0,0),complex) if chart is None else chart.factor
    if grad and 16*m*(norb+t.nb+t.nj)>max_mib*2**20:
        raise MemoryError('Slater tangent exceeds --max-mib')
    out=np.zeros(m,complex)
    z=np.zeros((m,norb+t.nb),complex) if grad else np.empty((m,0),complex)
    j=np.zeros((m,t.nj),complex) if grad else np.empty((m,0),complex)
    # Parallel healthy compiled roots; serial exact-cofactor fallback at nodes.
    shared_j=_invariant_jastrow(t,sec)
    cuts=np.linspace(0,m,min(t.pf_threads,m)+1,dtype=int)
    def run(block):
        lo,hi=block;sl=slice(lo,hi)
        if image_energy is not None:
            return lo,_cached_energy(sec.coeff,sec.real,logs[sl],image_energy[sl],out[sl])
        return lo,_eval_chunk(s,p.jconstant,sec.inverse,sec.coeff,sec.real,occ[sl],logs[sl],
            t.edge_i,t.edge_j,t.edge_t,V,grad,t.bmats,t.btargets,t.jmats,t.jrows,t.jconstants,t.nb,shared_j,index,factor,norb,
            out[sl],z[sl],j[sl],getattr(sec,'gauge_mask',None))
    from fullpf_projected import _fallback
    for lo,bad in _map(run,list(zip(cuts[:-1],cuts[1:])),t.pf_threads):
        for ii,h in zip(*np.nonzero(bad)):
            i=lo+ii;x=sec.inverse[h,occ[i]]
            _,_,scale,_=_parts(logs[i],sec.coeff,sec.real)
            log0,coef0=intrinsic_log_and_coeff(sec,occ[i],h,logs[i,h])
            e,d=_fallback(t,theta,p,x,log0,coef0,scale,V,grad)
            out[i]+=e
            if grad:
                if chart is None:z[i]+=d[:t.norb+t.nb]
                else:
                    z[i,:norb]+=chart.fold_derivative(d[:t.norb]);z[i,norb:]+=d[t.norb:t.norb+t.nb]
                if not shared_j:j[i]+=d[t.norb+t.nb:]
    for i in range(m):
        _,den,_,_=_parts(logs[i],sec.coeff,sec.real)
        out[i]=(out[i].real if sec.real else out[i])/den
        if grad:z[i]/=den;j[i]/=den
    if not np.isfinite(out).all():raise FloatingPointError('Nonfinite projected determinant energy')
    return out,z if grad else None,j if grad else None

@jit
def _cached_energy(coeff,real,logs,energy,out):
    bad=np.zeros(logs.shape,np.bool_)
    for i in range(len(logs)):
        aa,den,scale,_=_parts(logs[i],coeff,real)
        if den==0:raise ValueError('Projected root is a node')
        for h in range(len(coeff)):
            if coeff[h]==0:continue
            if np.isfinite(energy[i,h]):out[i]+=aa[h]*energy[i,h]
            else:bad[i,h]=True
    return bad

@jit
def _screen_chunk(s,constant,inverse,occ,edges_i,edges_j,edge_t,V,shared_j=False):
    logs=np.empty((len(occ),len(inverse)),np.complex128)
    el=np.empty_like(logs);reverse=incoming(s);work=work_arrays(reverse)
    field=np.empty(len(s[0]))
    for i in range(len(occ)):
        j0=_jastrow(s,occ[i],constant) if shared_j else 0.
        field0=jastrow_field(s,occ[i]) if shared_j else field
        for h in range(len(inverse)):
            x=inverse[h,occ[i]]
            if shared_j:
                field[inverse[h]]=field0
                logs[i,h],el[i,h],_,_,_=_raw_el(s,constant,x,edges_i,edges_j,edge_t,V,reverse,work,0j,False,field,j0,True)
            else:
                logs[i,h],el[i,h],_,_,_=_raw_el(s,constant,x,edges_i,edges_j,edge_t,V,reverse,work)
    return logs,el


def image_energy_logs(prep,sec,occ,V):
    """Candidate line-search signed image amplitudes and local energies
    share matrix construction and the signed image sweep; exact nodes retain sentinels."""
    t=prep.trial;s=parameters(prep);shared_j=len(sec.coeff)>1 and _invariant_jastrow(t,sec)
    rr=_map(lambda x:_screen_chunk(s,prep.jconstant,sec.inverse,x,t.edge_i,t.edge_j,t.edge_t,V,shared_j),
            np.array_split(occ,min(len(occ),t.pf_threads)),t.pf_threads)
    return apply_gauge_logs(np.vstack([r[0] for r in rr]),sec,occ),np.vstack([r[1] for r in rr])


def screen(trial,theta,rows,V,samples,chain,burn,thin,chart=None):
    """All ordinary sectors from one raw pool with exact common Hpsi."""
    from fullpf_symmetry import Sector,projectors
    from fullpf_sector_search import chain_estimate
    t=trial;p=t.prepare(theta);s=parameters(p)
    occ,logs,stats=chain.draw(theta,samples,burn,thin)
    pool=ProjectedPool(chain.sector,occ,logs)
    maps={};entries=[]
    for r in rows:
        sec=projectors(t.g,r['momentum'],r['point'])
        if chart is not None:
            try:sec=chart.quotient(sec)
            except ValueError as e:
                if 'zero by Bloch' not in str(e):raise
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
    W=np.zeros((len(pool.occ),len(rows)),complex);H=np.zeros_like(W)
    raw=pool.logs[:,0];shared_j=len(sec.coeff)>1 and _invariant_jastrow(t,sec)
    from fullpf_projected import _fallback
    for start in range(0,len(pool.occ),64):
        stop=min(start+64,len(pool.occ));x=pool.occ[start:stop]
        res=_map(lambda part:_screen_chunk(s,p.jconstant,sec.inverse,part,
            t.edge_i,t.edge_j,t.edge_t,V,shared_j),np.array_split(x,min(len(x),t.pf_threads)),t.pf_threads)
        zi=np.vstack([r[0] for r in res]);el=np.vstack([r[1] for r in res])
        ratio=np.exp(zi-raw[start:stop,None])
        with np.errstate(invalid='ignore'):h=ratio*el
        for i,k in zip(*np.nonzero(~np.isfinite(el))):
            r=sec.inverse[k,x[i]]
            v,_=_fallback(t,theta,p,r,zi[i,k],1.,raw[start+i].real,V,False)
            h[i,k]=v*np.exp(-1j*raw[start+i].imag)
        for j,entry in enumerate(entries):
            if entry is None:continue
            ids,c,sg=zip(*entry)
            if any(sg):
                from fullpf_gauge_symmetry import parity_B
                weights=np.asarray(c)[None,:]*np.where(np.asarray(sg)[None,:],parity_B(x)[:,None],1)
                W[start:stop,j]=np.sum(ratio[:,ids]*weights,axis=1)
                H[start:stop,j]=np.sum(h[:,ids]*weights,axis=1)/t.g.Ns
            else:
                W[start:stop,j]=ratio[:,ids]@np.asarray(c)
                H[start:stop,j]=h[:,ids]@np.asarray(c)/t.g.Ns
    raw_el=evaluate(t,theta,chain.sector,pool.occ,pool.logs,V)[0]/t.g.Ns
    wr=float(np.max(abs(W.sum(axis=1)-1)))
    hr=float(np.max(abs(H.sum(axis=1)-raw_el)))
    if wr>1e-7 or hr>1e-7*max(1,float(np.max(abs(raw_el)))):raise ValueError('Slater sector completeness failed')
    W,H=W[pool.index],H[pool.index]
    result=[dict(r,**chain_estimate(W[:,i],H[:,i],chain.chains),
        weight_imag=float(W[:,i].mean().imag),numerator_imag=float(H[:,i].mean().imag))
        for i,r in enumerate(rows)]
    for i,e in enumerate(entries):
        if e is None:result[i].update(status='zero_by_supercell',weight=0.,weight_error=0.,pav_E_per_site=None,pav_E_per_site_error=None)
    return dict(estimator='slater_raw_bra_PHpsi_v1',samples=samples,unique_images=len(maps),
                weight_completeness_max=wr,energy_completeness_max=hr,
                raw_energy_per_site=float(pool.weights@raw_el.real),sampler=stats,sectors=result)
