"""Deferred inverse-product proposal/commit checks on the production PF path."""
import numpy as np
from test_fullpf_exact_speedups import _case
from fullpf_periodic_projection import lift,quotient
from fullpf_symmetry import projectors
from fullpf_projected_sampler import ProjectedSampler
from fullpf_kernels import (_move,_commit_move,_row_data,_matrix,_inverse,parameters,_move_workspace)

def test_ratios():
    for l1,l2 in ((1,1),(2,1),(2,2)):
        t,p,theta,rng=_case(l1,l2,seed=5725)
        th=lift(t,p,theta);s=parameters(t.prepare(th));g=t.g
        worst=worst_inv=worst_mat=0.;rank_count={}
        w0=_move_workspace(t.nf,g.Ns);w1=_move_workspace(t.nf,g.Ns)
        for _ in range(4):
            x=np.sort(rng.choice(g.Ns,t.nf,replace=False))
            r=_row_data(s,x);a=_matrix(s,x,r);inv,safe=_inverse(a);assert safe
            empty=np.setdiff1d(np.arange(g.Ns),x)
            for _ in range(120):
                slot=int(rng.integers(t.nf));y=x.copy();y[slot]=rng.choice(empty);ry=_row_data(s,y)
                v0,*o0=_move(s,x,r,a,inv,y,ry,slot,w0,False)
                v1,*o1=_move(s,x,r,a,inv,y,ry,slot,w1,True)
                rank=len(o0[-3]);rank_count[rank]=rank_count.get(rank,0)+1
                worst=max(worst,abs(v0-v1)/max(1.,abs(v0)))
                np.testing.assert_allclose(v0,v1,atol=1.e-9,rtol=1.e-10)
                if abs(v0)>1.e-7:
                    a0,a1=a.copy(),a.copy();i0,i1=inv.copy(),inv.copy()
                    ok0=_commit_move(a0,i0,*o0,True,False)
                    ok1=_commit_move(a1,i1,*o1,True,True)
                    assert ok0==ok1
                    if ok0:
                        worst_inv=max(worst_inv,np.max(abs(i0-i1))/max(1.,np.max(abs(i0))))
                        worst_mat=max(worst_mat,np.max(abs(a0-a1))/max(1.,np.max(abs(a0))))
        assert worst<1.e-9 and worst_inv<1.e-9 and worst_mat<1.e-10
        print(g.Ns,rank_count,worst,worst_inv,worst_mat,flush=True)

def test_projected_streams():
    for l1,l2 in ((1,1),(2,1),(2,2)):
        t,p,theta,rng=_case(l1,l2,seed=509)
        th=lift(t,p,theta);g=t.g
        mom='0,1/2' if g.Ns==144 else 'K'
        point='lg_A1' if g.Ns==144 else 'lg_A2'
        spac=projectors(g,mom,point,g.Ns==144)
        sec=quotient(p,spac)
        for mode,projector in (('raw',projectors(g,'off','none')),('projected',sec)):
            for micro,span,filt in ((7,2,False),(55,1,True),(124,1,False)):
                t.global_filter=filt;t.local_filter=filt
                result=[]
                for lazy in (False,True):
                    t.pf_lazy_moves=lazy
                    sampler=ProjectedSampler(t,projector,2026,8,micro,False,.05,.4,0,span)
                    x,logs,stats=sampler.draw(th,64,4,2)
                    result.append((x,logs,stats,sampler.rng.bit_generator.state))
                a,b=result
                np.testing.assert_array_equal(a[0],b[0])
                np.testing.assert_allclose(np.exp(a[1]-b[1]),1.,atol=1.e-12,rtol=0.)
                assert a[2]==b[2] and a[3]==b[3]
                print(g.Ns,mode,micro,span,filt,'exact configurations/counters/RNG',flush=True)

if __name__=='__main__':
    test_ratios();test_projected_streams()
