"""Conservative inverse guards for non-skew determinant matrices."""
import numpy as np
from slater_projected import _checked,_matrix,_filled
from test_slater_periodic_chart import chart_setup
from fullpf_kernels import parameters

def test_guard():
    for l1,l2 in ((1,1),(2,1),(2,2)):
        t,c,tp,r,x=chart_setup(l1,l2,22*l1*l2,'random_0005')
        s=parameters(t.prepare(c.lift(tp)))
        for y in x:
            m=_matrix(s,y,_filled(t.g.Ns,y))
            inv,ok=_checked(m);assert ok
            np.testing.assert_allclose(m@inv,np.eye(len(m)),rtol=0,atol=1e-9)
            assert np.linalg.norm(m,np.inf)*np.linalg.norm(inv,np.inf)<1e10
        bad=np.eye(t.nf,dtype=complex);bad[-1,-1]=1.e-12
        assert not _checked(bad)[1]
        bad[-1,-1]=0
        assert not _checked(bad)[1]
        print(t.g.Ns,'healthy roots and near-node/singular rejection PASS',flush=True)
if __name__=='__main__':test_guard()
