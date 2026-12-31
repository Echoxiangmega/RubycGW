"""Check support and numerical order in projected PF measurements."""
import numpy as np

from fullpf_kernels import (_checked_green, jit, _matrix, _row_data,
                            image_table, parameters)
from fullpf_periodic_projection import lift
from fullpf_projected_correlations import (_anchor_products, _anchor_support,
                                          _corr_kernel, plans)
from fullpf_projected_sampler import image_logs
from fullpf_symmetry import projectors
from fullpf_transitions import _pair_pivot, incoming, transition_minor, workspace
from test_fullpf_exact_speedups import _case
from unrestricted_observables import OrderAccumulator


@jit
def _scan(a,k,n):
    q = k+1
    best = abs(a[k,q])
    for j in range(k+2,n):
        if abs(a[k,j])>best:
            q,best = j,abs(a[k,j])
    return q,best


def test_pivots_use_only_leading_block():
    rng = np.random.default_rng(731)
    for n in (4, 6, 8, 10, 12):
        for scale in (1.e-230, 1.e-100, 1., 1.e95, 1.e275):
            a = np.full((12,12), 1.e300+0j)
            for k in range(0,n,2):
                for tied in (True, False):
                    row = rng.normal(size=n-k-1) + 1j*rng.normal(size=n-k-1)
                    if tied:
                        row[:] = .6+.8j
                        row[-1] = np.nextafter(.6, 1.)+.8j
                    a[k,k+1:n] = row*scale
                    q, best = _pair_pivot(a,k,n)
                    # Compare against a direct scan in the same JIT math
                    # implementation, including near ties and tiny pivots.
                    ref, value = _scan(a,k,n)
                    assert q == ref and best == value


def test_anchor_support_includes_every_disjoint_response():
    t, chart, theta, rng = _case(2,1,seed=791)
    state = parameters(t.prepare(lift(t,chart,theta)))
    ns = t.g.Ns
    tri = np.arange(ns).reshape(-1,3)
    anchors = np.array([0,1])
    edges = np.column_stack((t.edge_i,t.edge_j))
    # Include a non-symmetry permutation to exercise the general support.
    maps = np.stack([np.arange(ns), rng.permutation(ns)])
    for directed in (False,True):
        targets, weights = state[1].copy(), state[2].copy()
        if directed:
            targets[::2,1] = targets[::2,2]
            weights[rng.random(weights.shape)<.45] = 0.
        s = state[0],targets,weights,*state[3:]
        reverse = incoming(s)
        work = workspace(s,reverse)
        local = _anchor_support(s,tri,edges,maps)
        (rows,cols,h),_,_,active = local
        pt = np.empty((t.nf,ns),complex)
        buffers = np.empty((ns,t.nf),complex),np.empty((ns,t.nf),complex)
        for perm in maps:
            physical = np.r_[0,3,rng.choice(np.arange(6,ns),t.nf-2,replace=False)]
            x = perm[rng.permutation(physical)]
            index = np.full(ns,-1)
            index[x] = np.arange(t.nf)
            r = _row_data(s,x)
            a = _matrix(s,x,r,pt)
            h.fill(np.nan)
            np.fill_diagonal(h,0.)
            inv,safe,gt,h = _anchor_products(s,x,r,a,pt,local,tri,anchors,perm,
                                            reverse,index,buffers)
            assert safe and active[rows,cols].sum()<len(rows)
            refinv,ok,g,p,_ = _checked_green(s,x,r,a,pt)
            assert ok
            np.testing.assert_array_equal(refinv,inv)
            np.testing.assert_array_equal(gt,g.T)
            # Use dense H as an independent reference for every allowed
            # single hop, two-anchor contact and disjoint two-hop ratio.
            dense = s[0]+g@p.T
            args = (s,reverse,work,index,r,inv,gt)
            def check(i,k,j=-1,l=-1):
                got = transition_minor(*args,h,i,k,j,l)
                ref = transition_minor(*args,dense,i,k,j,l)
                assert np.isfinite(got)
                np.testing.assert_allclose(got,ref,rtol=2.e-9,atol=2.e-9)
            for i,k in perm[edges]:
                if (index[i]<0)!=(index[k]<0):
                    check(i,k) if index[k]<0 else check(k,i)
            moves = [(b,i,k) for b,triangle in enumerate(perm[tri])
                     for i in triangle if index[i]>=0
                     for k in triangle if index[k]<0]
            count = 0
            for b,i,k in moves:
                if b in anchors:
                    for c,j,l in moves:
                        if b!=c:
                            check(i,k,j,l)
                            count += 1
            assert count>0


def test_cached_correlations_match_direct():
    t,chart,tp,rng = _case(2,1,seed=1309)
    theta = lift(t,chart,tp)
    theta += rng.normal(0,.001,size=len(theta))
    prep = t.prepare(theta)
    s = parameters(prep)
    sec = projectors(t.g,'gamma','sg_A1',True,.17,nf=t.nf)
    x = np.stack([rng.permutation(t.g.Ns)[:t.nf] for _ in range(2)])
    logs = image_logs(prep,sec,x)
    w = np.array([.25,.75])
    sites,op,anchors,_ = plans(t,OrderAccumulator(t,w),True)
    edges = np.column_stack((t.edge_i,t.edge_j))
    args = (s,x,logs,sec.inverse,sec.coeff,sec.real,prep.jconstant,sites,
            op,anchors,edges,w,0,np.zeros(len(x)),None,None,False,
            getattr(sec,'gauge_mask',None))
    ref = _corr_kernel(*args,False,False)
    got = _corr_kernel(*args,True,True,image_table(s,1024))
    for a,b in zip(got,ref):
        np.testing.assert_allclose(a,b,atol=5.e-10,rtol=5.e-10)


def test_uneven_image_grids():
    from fullpf_projected import _image_ranges
    for n in (1,2,3,5,8,9,11,12,100):
        for ng in (1,12,32,48,216,288):
            for threads in (1,2,3,8,40):
                ranges = _image_ranges(n,ng,threads)
                assert ranges[0][0]==0 and ranges[-1][1]==n*ng
                assert len(ranges)<=threads
                assert all(a<b for a,b in ranges)
                assert all(a[1]==b[0] for a,b in zip(ranges,ranges[1:]))
                sizes = [b-a for a,b in ranges]
                if ng>=32 and n<4*threads:
                    assert max(sizes)-min(sizes)<=1
                else:
                    assert all(size%ng==0 for size in sizes)


def test_joint_signed_images_split_across_workers():
    from fullpf_gauge_symmetry import gauge_projectors
    from fullpf_projected import image_energy_logs
    t,chart,tp,rng = _case(2,1,seed=722)
    theta = lift(t,chart,tp) + rng.normal(0,.001,t.nparam)
    sec = gauge_projectors(t.g,'0,1/2','sg_B1',t.nf,True)
    assert len(sec.coeff)>32 and sec.gauge_mask.any()
    x = np.stack([rng.permutation(t.g.Ns)[:t.nf] for _ in range(4)])
    prep = t.prepare(theta)
    t.pf_threads = 1
    expected = image_energy_logs(prep,sec,x,4.,27)
    for n in (1,2,4):
        t.pf_threads = 3
        got = image_energy_logs(prep,sec,x[:n],4.,27)
        for value,reference in zip(got,expected):
            np.testing.assert_array_equal(value,reference[:n])
