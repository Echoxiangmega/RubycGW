"""Independent checks for the finite-sector exact hot-path optimizations."""
import numpy as np
import run_unrestricted_vmc as runner
from fullpf_periodic_projection import periodic_trial, lift, quotient
from fullpf_symmetry import projectors
from fullpf_projected import evaluate, _invariant_jastrow
from fullpf_projected_sampler import image_logs, coherent_logs, _walk, _walk_identity, correction_schedule
from fullpf_kernels import parameters, proposals, balance_choices
from fullpf_transitions import _pf_inplace, small_pf_value


def _case(l1,l2,nf=None,seed=2026):
    cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=nf,
             filling='11/36',ansatz='pfaffian',backflow='bond',jastrow_shells=4,
             trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',
             pf_threads=1,random_kind='mixed')
    g,n=runner.geometry(cfg)
    full=runner.make_trial(g,n,cfg)
    periodic=periodic_trial(full,cfg)
    rng=np.random.default_rng(seed)
    theta=periodic.initialize('lc_opposite',.09,.01,seed)
    theta[-2*periodic.nb:]=rng.normal(0,.025,2*periodic.nb)
    theta[2*periodic.norb:2*periodic.norb+periodic.nj]=rng.normal(0,.04,periodic.nj)
    return full,periodic,theta,rng


def test_small_polynomial():
    rng=np.random.default_rng(17)
    for n in (4,6):
        values=[]
        for k in range(2000):
            r=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
            a=r-r.T
            a*=10.**rng.uniform(-80,80)
            original=a.copy()
            actual,safe=small_pf_value(a,n)
            ref=_pf_inplace(a.copy(),n)
            np.testing.assert_array_equal(a,original)
            if safe:
                values.append(abs(actual-ref)/abs(ref))
        assert len(values)>1900
        assert max(values)<1.e-9
        b=np.zeros((n,n),complex);b[0,1]=1.;b[1,0]=-1.
        assert not small_pf_value(b,n)[1]
        # Direct formula may suffer from severe cancellation: guarantee
        # the checked path defers to the pivoted implementation.
        a=np.zeros((n,n),complex)
        a[0,1]=a[2,3]=a[0,2]=a[1,3]=1.
        if n==6:a[4,5]=1.
        a-=a.T.copy()
        assert not small_pf_value(a,n)[1]
        print(n,'max relative safe polynomial error',max(values),flush=True)


def test_shared_jastrow_and_raw_replay():
    # The physical sizes and particle counts are the production cases.
    for l1,l2 in ((1,1),(2,1),(2,2)):
        full,p,theta,rng=_case(l1,l2)
        th=lift(full,p,theta)
        g=full.g
        x=np.array([np.sort(rng.choice(g.Ns,full.nf,replace=False)) for _ in range(4)])
        prep=full.prepare(th)
        for mom,tr in (('gamma',True),('k',False)):
            sec=quotient(p,projectors(g,mom,'none',tr,angle=.17 if tr else 0.))
            assert _invariant_jastrow(full,sec)
            logs=image_logs(prep,sec,x)
            keep=np.isfinite(coherent_logs(logs,sec))
            assert keep.any()
            e,z,j=evaluate(full,th,sec,x[keep],logs[keep],4.,True,batch=8,restriction=p,fused_exact=True)
            er,zr,jr=evaluate(full,th,sec,x[keep],logs[keep],4.,True,batch=8,restriction=p,
                              share_jastrow=False,fused_exact=False)
            np.testing.assert_allclose(e,er,atol=1.e-10,rtol=1.e-10)
            np.testing.assert_allclose(z,zr,atol=1.e-10,rtol=1.e-10)
            np.testing.assert_allclose(j,jr,atol=1.e-9,rtol=1.e-10)
            print(g.Ns,mom,'max J feature error',max(abs(j-jr).flat),flush=True)
        # Invariance is checked on actual channels; never use the cached
        # path for a future trial with noninvariant features.
        sec=projectors(g,'gamma','none')
        assert _invariant_jastrow(full,sec)
        save=full.jmats[0,0,0]
        full.jmats[0,0,0]=save+1.
        assert not _invariant_jastrow(full,sec)
        full.jmats[0,0,0]=save

        raw=projectors(g,'off','none')
        logs=image_logs(prep,raw,x)
        s=parameters(prep)
        for micro,span,burn,thin in ((55,1,2,2),(7,2,3,3),(124,1,1,1)):
            frames=8
            bounds,warm,stride=correction_schedule(burn,thin,frames,micro,span)
            slots,empty,glob,repl,logu=proposals(rng,1,bounds[-1],g.Ns,full.nf,.01)
            bal=balance_choices(rng,slots.shape,.2,.01)
            pick=rng.random(len(bounds)-1);outer=np.log(rng.random(len(bounds)-1))
            args=slots[0],empty[0],glob[0],repl,logu[0],bal[0]
            general=_walk(s,prep.jconstant,raw.inverse,raw.forward,raw.coeff,False,
                          x[0],logs[0],*args,pick,outer,bounds,warm,stride,frames,
                          False,False,False)
            fast=_walk_identity(s,prep.jconstant,x[0],logs[0],*args,bounds,warm,stride,
                                frames,False,False)
            np.testing.assert_array_equal(fast[0],general[0])
            np.testing.assert_allclose(np.exp(fast[1]-general[1]),1.,atol=1.e-12)
            assert fast[2]==general[2]
            print(g.Ns,'raw replay micro/span',micro,span,'exact sample/counter match',flush=True)


def test_dense_hop_and_commit():
    from fullpf_kernels import (_row_data,_matrix,_inverse,_products,_move,
                               _commit_move,_energy,_move_workspace)
    from fullpf_transitions import incoming,workspace,transition_minor
    for l1,l2 in ((1,1),(2,1),(2,2)):
        full,p,theta,rng=_case(l1,l2,seed=725)
        th=lift(full,p,theta)
        prep=full.prepare(th);s=parameters(prep);g=full.g
        worst=0.
        for _ in range(3):
            x=np.sort(rng.choice(g.Ns,full.nf,replace=False))
            r=_row_data(s,x);a=_matrix(s,x,r)
            inv,safe=_inverse(a)
            assert safe
            gt,h=_products(s,x,r,inv,True)
            index=np.full(g.Ns,-1,np.int64);index[x]=np.arange(full.nf)
            srcs=np.flatnonzero(index>=0);dsts=np.flatnonzero(index<0)
            reverse=incoming(s);work=workspace(s,reverse)
            scratch=_move_workspace(full.nf,g.Ns)
            y=[]
            for k in range(20):
                src=int(rng.choice(srcs));dst=int(rng.choice(dsts))
                yy=x.copy();slot=index[src];yy[slot]=dst
                ry=_row_data(s,yy)
                actual=transition_minor(s,reverse,work,index,r,inv,gt,h,src,dst,-1,-1)
                move,ids,vals,counts,d,small,wt=_move(s,x,r,a,inv,yy,ry,slot,scratch)
                # Independent amplitude in particle-slot order. J cancels
                # here because both low-rank routines compute raw Pf ratios.
                original=prep.matrix_logs(prep.matrix_rows(x[None]))[0]
                target=prep.matrix_logs(prep.matrix_rows(yy[None]))[0]
                ref=np.exp(target-original)
                np.testing.assert_allclose(actual,ref,atol=2.e-9,rtol=2.e-8)
                np.testing.assert_allclose(move,ref,atol=2.e-9,rtol=2.e-8)
                worst=max(worst,abs(actual-ref)/max(1.,abs(ref)),abs(move-ref)/max(1.,abs(ref)))
                new=a.copy();iinv=inv.copy()
                ok=_commit_move(new,iinv,ids,vals,counts,d,small,wt,True)
                dense=_matrix(s,yy,ry)
                assert ok
                np.testing.assert_allclose(new,dense,atol=1.e-10,rtol=1.e-9)
                np.testing.assert_allclose(dense@iinv,np.eye(len(x)),atol=2.e-8)
            # One complete local energy, including the diagonal triangle
            # count and signed Fock hops, independently summed.
            expected=0j;origin=prep.logpsi(x[None])[0]
            count=np.bincount(x//3,minlength=g.Ns//3)
            expected += 4.*np.sum(count*(count-1)//2)
            for i,j,t in zip(full.edge_i,full.edge_j,full.edge_t):
                if (index[i]>=0)==(index[j]>=0):continue
                src,dst=(i,j) if index[i]>=0 else (j,i)
                yy=x.copy();yy[index[src]]=dst
                y.append((yy,t))
            target=np.array([q[0] for q in y])
            expected+=np.asarray([q[1] for q in y])@np.exp(prep.logpsi(target)-origin)
            observed=_energy(s,x[None],full.edge_i,full.edge_j,full.edge_t,4.,False)[0][0]
            np.testing.assert_allclose(observed,expected,atol=1.e-8,rtol=2.e-8)
        print(g.Ns,'dense hop/commit/local energy; worst scaled ratio error',worst,flush=True)


def test_paired_probe_reduction():
    full,p,tp,rng=_case(1,1,nf=4)
    theta=lift(full,p,tp);sec=projectors(full.g,'gamma','none',True,.17)
    x=np.array([np.sort(rng.choice(full.g.Ns,full.nf,replace=False)) for _ in range(12)])
    logs=image_logs(full.prepare(theta),sec,x)
    keep=np.isfinite(coherent_logs(logs,sec))
    x,logs=x[keep],logs[keep]
    off=rng.random((len(x),2))
    both=evaluate(full,theta,sec,x,logs,4.,probes=3,offsets=off,paired=True)[0]
    for k in range(2):
        single=evaluate(full,theta,sec,x,logs,4.,probes=3,offsets=off[:,[k,1-k]])[0]
        np.testing.assert_allclose(both[:,k],single,rtol=1.e-12,atol=1.e-12)


def test_center_scale():
    from fullpf_projected import _center_scale
    rng=np.random.default_rng(612)
    for dtype in (np.float64,np.complex128):
        a=rng.normal(size=(64,128)).astype(dtype)
        if dtype==np.complex128:
            a += 1j*rng.normal(size=a.shape)
        w=rng.random(len(a));w/=w.sum()
        root=np.sqrt(w);mean=w@a
        ref=(a-mean)*root[:,None]
        b=a.copy();_center_scale(b,mean,root)
        np.testing.assert_allclose(b,ref,atol=1.e-14,rtol=1.e-14)


if __name__=='__main__':
    test_small_polynomial()
    test_shared_jastrow_and_raw_replay()
    test_dense_hop_and_commit()
    test_center_scale()
    test_paired_probe_reduction()
