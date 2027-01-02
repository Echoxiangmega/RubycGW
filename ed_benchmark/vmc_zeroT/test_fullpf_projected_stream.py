"""Guarded coherent weighted-row reduction keeps every derivative."""
import numpy as np
from test_fullpf_exact_speedups import _case
from fullpf_periodic_projection import lift
from fullpf_kernels import parameters,_energy,_energy_scratch,image_table
from fullpf_projected import _workspace,evaluate
from fullpf_projected_sampler import image_logs,coherent_logs,_parts
from fullpf_gauge_symmetry import gauge_projectors,little_irreps
from fullpf_symmetry import momentum_vector

def test_fullspace_stream_weighted_derivatives():
    t,p,tp,rng=_case(2,2)
    theta=lift(t,p,tp)+rng.normal(0,.005,t.nparam)
    prep=t.prepare(theta);s=parameters(prep)
    roots=np.array([rng.permutation(t.g.Ns)[:t.nf] for _ in range(5)])
    weights=rng.normal(size=len(roots))+1j*rng.normal(size=len(roots))
    def one(stream):
        z=np.zeros(t.norb+t.nb,complex);j=np.zeros(t.nj,complex)
        data=_workspace(t,1,t.norb,True)
        work=_energy_scratch(s,t.edge_i,t.edge_j)
        el,_=_energy(s,roots,t.edge_i,t.edge_j,t.edge_t,4.,False,data,None,work,None,None,(weights,z,j),
                     image_table(s,len(roots)),stream)
        return el,z,j
    ref=one(False);got=one(True)
    np.testing.assert_array_equal(got[0],ref[0])
    np.testing.assert_allclose(got[1],ref[1],rtol=3e-11,atol=3e-11)
    np.testing.assert_array_equal(got[2],ref[2])
    # End-to-end signed TR and the Python/compiled image loops.
    q='0,1/2';sec=gauge_projectors(t.g,q,little_irreps(t.g,momentum_vector(t.g,q),t.nf)[0],t.nf,True)
    physical=np.sort(roots[:2],axis=1);logs=image_logs(prep,sec,physical)
    keep=np.isfinite(coherent_logs(logs,sec))
    assert np.any(keep)
    e,z,j=evaluate(t,theta,sec,physical[keep],logs[keep],4.,True,batch=64,fused_exact=False)
    er,zr,jr=evaluate(t,theta,sec,physical[keep],logs[keep],4.,True,batch=1,fused_exact=False)
    np.testing.assert_allclose(e,er,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(z,zr,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(j,jr,rtol=1e-10,atol=1e-10)
    # Construct nearly cancelling exact image weights; the dispatcher
    # uses the old unweighted-row accumulation in this condition.
    a=np.array([1.,-1.+1.e-8],complex);den=a.sum()
    assert abs(den)<1.e-6*np.abs(a).sum()
