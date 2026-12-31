import numpy as np
from test_fullpf_exact_speedups import _case
from fullpf_periodic_projection import lift
from fullpf_kernels import parameters,_row_data,_matrix,_inverse,_products
from fullpf_transitions import incoming,workspace,transition_minor
from fullpf_lc_cache import make_cache,cache_single,pair_cached,additive

def test():
    for l1,l2 in ((1,1),(2,1),(2,2)):
        t,p,tp,rng=_case(l1,l2);s=parameters(t.prepare(lift(t,p,tp)))
        n=t.g.Ns;rev=incoming(s);work=workspace(s,rev);cache=make_cache(s,rev,2)
        worst=0.;count=0;single_error=0.
        for _ in range(8):
            x=np.sort(rng.choice(n,t.nf,replace=False));r=_row_data(s,x);a=_matrix(s,x,r);inv,safe=_inverse(a);assert safe
            gt,h=_products(s,x,r,inv,True);index=np.full(n,-1);index[x]=np.arange(len(x))
            moves=[(i,k) for i in x for k in range(3*(i//3),3*(i//3)+3) if index[k]<0]
            for _ in range(160):
                (i,k),(j,l)=[moves[a] for a in rng.choice(len(moves),2,replace=False)]
                if i//3==j//3 or not additive(s,i,k,j,l):continue
                v=cache_single(s,rev,index,r,inv,gt,h,i,k,cache,0);w=cache_single(s,rev,index,r,inv,gt,h,j,l,cache,1)
                for z,src,dst in ((v,i,k),(w,j,l)):
                    if np.isfinite(z):
                        old=transition_minor(s,rev,work,index,r,inv,gt,h,src,dst,-1,-1)
                        single_error=max(single_error,abs(z-old)/max(1.,abs(old)))
                got=pair_cached(s,inv,gt,h,cache,0,1,work[-1])
                ref=transition_minor(s,rev,work,index,r,inv,gt,h,i,k,j,l)
                worst=max(worst,abs(got-ref)/max(1.,abs(ref)));count+=1
                np.testing.assert_allclose(got,ref,rtol=1.e-9,atol=1.e-9)
        print(n,count,single_error,worst,flush=True)
        assert count>100 and single_error<1.e-9
def test_projected_nodes():
    """Exercise actual cache branch with sparse intrinsic nodes and weak roots."""
    from unrestricted_ansatz import FullSpaceTrial
    from fullpf_symmetry import projectors
    from fullpf_projected_sampler import image_logs,coherent_logs
    from fullpf_projected_correlations import plans,_corr_kernel
    from unrestricted_observables import OrderAccumulator
    template,_,_,_=_case(2,1)
    t=FullSpaceTrial(template.g,2,backflow=True,kernel_backend='numba')
    t.fused_pf=True;t.pf_threads=1;n=t.g.Ns
    F=np.zeros((n,n),complex)
    for i,j,v in ((0,1,1.),(2,4,.7j),(1,5,.43),(3,7,-.6j)):
        F[i,j]=v;F[j,i]=-v
    theta=t.pack(F,eta=np.full(t.nb,.03+.01j))
    prep=t.prepare(theta);s=parameters(prep)
    assert s[1].shape[1]>1
    roots=np.array([[0,1],[2,4],[1,5],[3,7],[1,2],[0,5],[2,5]],np.int64)
    for sec in (projectors(t.g,'gamma','lg_A1'),
                projectors(t.g,'gamma','sg_A1',True,.37,nf=2)):
        logs=image_logs(prep,sec,roots)
        keep=np.isfinite(coherent_logs(logs,sec).real)
        x,logs=roots[keep],logs[keep]
        assert len(x)>0 and np.any(~np.isfinite(logs.real))
        w=np.full(len(x),1./len(x))
        sites,op,anchors,_=plans(t,OrderAccumulator(t,w),True)
        args=(s,x,logs,sec.inverse,sec.coeff,sec.real,prep.jconstant,sites,op,anchors,
              np.empty((0,2),np.int64),w,0,np.zeros(len(x)),None,None,True,getattr(sec,'gauge_mask',None))
        old,new=_corr_kernel(*args,False),_corr_kernel(*args,True)
        for q,r in zip(old,new):np.testing.assert_allclose(q,r,rtol=1.e-10,atol=1.e-10)
        print('projected sparse nodes',sec.point,len(x),np.sum(~np.isfinite(logs.real)),
              'errors',[float(np.max(abs(q-r),initial=0.)) for q,r in zip(old,new)],flush=True)
        # Full standalone four-channel correlations use the same cached
        # ratios; preserve all bond and pseudospin outputs at image nodes.
        edges=np.asarray([(e.i,e.j) for e in t.g.edges],np.int64)
        args_full=(s,x,logs,sec.inverse,sec.coeff,sec.real,prep.jconstant,sites,op,anchors,
                   edges,w,0,np.zeros(len(x)),None,None,False,getattr(sec,'gauge_mask',None))
        old,new=_corr_kernel(*args_full,False,False),_corr_kernel(*args_full,True,True)
        for q,r in zip(old,new):np.testing.assert_allclose(q,r,rtol=1.e-10,atol=1.e-10)
        print('full channels sparse nodes',sec.point,'errors',
              [float(np.max(abs(q-r),initial=0.)) for q,r in zip(old,new)],flush=True)
    # Deliberately near-zero linear combination of identical intrinsic
    # amplitudes, not a physical projector. Verify the numerical fallback
    # gives the *same* original calculation, without flooring the ratio.
    sec=projectors(t.g,'off','none')
    x=roots[:1];logs=image_logs(prep,sec,x)
    logs=np.repeat(logs,2,axis=1);inverse=np.repeat(sec.inverse,2,axis=0)
    coeff=np.array([1.,-1.+1.e-8],complex);w=np.ones(1)
    sites,op,anchors,_=plans(t,OrderAccumulator(t,w),True)
    args=(s,x,logs,inverse,coeff,False,prep.jconstant,sites,op,anchors,
          np.empty((0,2),np.int64),w,0,np.zeros(1),None,None,True,None)
    old,new=_corr_kernel(*args,False),_corr_kernel(*args,True)
    for q,r in zip(old,new):np.testing.assert_array_equal(q,r)
    print('nearly cancelled root fallback exact',flush=True)
    # Explicit all-anchor raw Gram mirroring: no same-triangle reversal,
    # transpose both physical site and pseudospin/current channel.
    x=roots[:4];logs=image_logs(prep,sec,x);w=np.full(len(x),1./len(x))
    sites,op,anchors,_=plans(t,OrderAccumulator(t,w),False)
    args=(s,x,logs,sec.inverse,sec.coeff,False,prep.jconstant,sites,op,anchors,
          np.asarray([(e.i,e.j) for e in t.g.edges],np.int64),w,0,np.zeros(len(x)),None,None,False,None)
    old,new=_corr_kernel(*args,False,False),_corr_kernel(*args,True,True)
    for q,r in zip(old,new):np.testing.assert_allclose(q,r,rtol=1.e-10,atol=1.e-10)
    print('all-anchor full raw mirror',len(anchors),'errors',
          [float(np.max(abs(q-r),initial=0.)) for q,r in zip(old,new)],flush=True)

if __name__=='__main__':
    test()
    test_projected_nodes()
