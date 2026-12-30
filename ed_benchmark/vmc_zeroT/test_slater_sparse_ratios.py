"""Compare sparse incoming support with independent dense determinant ratios."""
import numpy as np
from fullpf_kernels import parameters
from slater_projected import _filled,_matrix,_checked,_index,_hop,_hop_sparse,_green_ratio
from slater_sparse_ratios import incoming,work_arrays,jastrow_field,green_ratio
from test_slater_periodic_chart import chart_setup
def test_sparse_ratios():
    for l1,l2 in [(1,1),(2,1),(2,2)]:
        t,chart,tp,_,_=chart_setup(l1,l2,22*l1*l2,'random_0005')
        theta=chart.lift(tp);prep=t.prepare(theta);s=parameters(prep)
        reverse=incoming(s);work=work_arrays(reverse);rng=np.random.default_rng(13);errors=[]
        for k in range(4):
            x=rng.choice(t.g.Ns,t.nf,False);n=_filled(t.g.Ns,x);idx=_index(t.g.Ns,x)
            a=_matrix(s,x,n);inv,safe=_checked(a)
            if not safe:continue
            G=s[0]@inv;field=jastrow_field(s,x);base=prep.logpsi(x[None])[0]
            for _ in range(24):
                i,j=map(int,rng.choice(x,2,False));k,l=map(int,rng.choice(np.flatnonzero(~n),2,False))
                y=x.copy();y[idx[i]]=k
                direct=np.exp(prep.logpsi(y[None])[0]-base)
                fast=green_ratio(s,x,n,G,idx,reverse,field,work,i,k)
                old=_green_ratio(s,x,n,G,idx[i],k)
                new,ids,d,col,small,_=_hop_sparse(s,x,n,idx,reverse,field,work,a,inv,idx[i],k)
                oldhop=_hop(s,x,n,a,inv,idx[i],k)[0]
                np.testing.assert_allclose([fast,old,new,oldhop],direct,rtol=2e-8,atol=1e-9)
                updated=a.copy();updated[ids]+=d
                np.testing.assert_allclose(updated,prep.matrix_rows(y[None])[0],rtol=1e-10,atol=1e-10)
                if abs(new)>1e-6:
                    ii=inv-col@np.linalg.solve(small,d@inv)
                    np.testing.assert_allclose(updated@ii,np.eye(len(x)),rtol=1e-7,atol=1e-7)
                y[idx[j]]=l;double=np.exp(prep.logpsi(y[None])[0]-base)
                two=green_ratio(s,x,n,G,idx,reverse,field,work,i,k,j,l)
                np.testing.assert_allclose(two,double,rtol=2e-8,atol=1e-9)
                errors.extend((abs(fast-direct)/max(1.,abs(direct)),abs(two-double)/max(1.,abs(double))))
        assert errors
        print(t.g.Ns,'max scaled error',max(errors))
if __name__=='__main__':test_sparse_ratios()
