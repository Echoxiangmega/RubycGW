"""Single-hop work reduction, including unsorted slots and sparse response maps."""
import numpy as np
from fullpf_kernels import (
    _energy_scratch, _fill_local, _hop_mask, _local_rows, _matrix, _move,
    _move_workspace, _row_data, _sweep_inverse, parameters,
)
from fullpf_periodic_projection import lift
from fullpf_transitions import transition_minor, single_hop
from test_fullpf_exact_speedups import _case


def test_only_active_pairs_are_read():
    rng = np.random.default_rng(745)
    ranks = set()
    for l1, l2 in [(2, 1), (2, 2)]:
        t, chart, theta, _ = _case(l1, l2)
        state = parameters(t.prepare(lift(t, chart, theta)))
        ns = t.g.Ns
        # The incoming response need not be symmetric. Include rows with
        # repeated targets and an entirely inactive source neighborhood.
        for variant in ("bond", "directed", "zero"):
            sites, weights = state[1].copy(), state[2].copy()
            if variant == "directed":
                weights[rng.random(weights.shape) < .6] = 0.
                sites[::3, 1] = sites[::3, 2]
            if variant == "zero":
                weights.fill(0.)
            s = (state[0], sites, weights, *state[3:])
            reverse, work, (rows, cols, h) = _energy_scratch(s, t.edge_i, t.edge_j)
            active = np.empty((ns, ns), dtype=bool)
            for _ in range(3):
                x = rng.permutation(ns)[:t.nf]
                index = np.full(ns, -1, np.int64)
                index[x] = np.arange(t.nf)
                r = _row_data(s, x)
                pt = np.empty((t.nf, ns), complex)
                inv, log = _sweep_inverse(_matrix(s, x, r, pt))
                assert np.isfinite(log)
                p = np.ascontiguousarray(pt.T)
                g = p @ inv
                full = np.zeros_like(h)
                _fill_local(s[0], g, p, rows, cols, full)
                # Poison skipped pairs. A stale read must not silently
                # become a plausible ratio or trigger an expensive retry.
                h.fill(np.nan)
                np.fill_diagonal(h, 0.)
                _hop_mask(s, reverse, t.edge_i, t.edge_j, index, active)
                _fill_local(s[0], g, p, rows, cols, h, active)
                assert np.count_nonzero(active[rows, cols]) < len(rows)
                if variant == "zero":
                    assert not active.any()
                for i, j in zip(t.edge_i, t.edge_j):
                    if (index[i] < 0) == (index[j] < 0):
                        continue
                    a, b = (i, j) if index[i] >= 0 else (j, i)
                    args = (s, reverse, work, index, r, inv, g.T)
                    ref = transition_minor(*args, full, a, b, -1, -1)
                    got = transition_minor(*args, h, a, b, -1, -1)
                    assert np.isfinite(got) and got == ref
                    fast,rank = single_hop(*args, h, a, b)
                    ranks.add(rank)
                    assert fast == ref
                    cached,other_rank = single_hop(*args, h, a, b, True)
                    assert other_rank == rank
                    if np.isfinite(cached):
                        assert cached == ref
    assert ranks == {1,2,3}


def test_changed_columns_match_full_rescan():
    for l1, l2 in [(1, 1), (2, 1), (2, 2)]:
        t, chart, theta, rng = _case(l1, l2)
        state = parameters(t.prepare(lift(t, chart, theta)))
        ns = t.g.Ns
        for repeat in [False, True]:
            sites = state[1].copy()
            if repeat:
                sites[::2, 1] = sites[::2, 2]
            s = (state[0], sites, *state[2:])
            w = _move_workspace(t.nf, ns)
            columns = w[3], w[4]
            x = rng.permutation(ns)[:t.nf]
            r = _row_data(s, x)
            a = _matrix(s, x, r)
            inv, log = _sweep_inverse(a)
            assert np.isfinite(log)
            for k in range(80):
                slot = int(rng.integers(t.nf))
                y = x.copy()
                if k:
                    y[slot] = rng.choice(np.setdiff1d(np.arange(ns), x))
                occupied = np.zeros(ns, bool)
                occupied[y] = True
                ry = np.empty_like(r)
                _local_rows(s, x, r, y, ry, occupied, slot, columns)
                np.testing.assert_array_equal(ry, _row_data(s, y))
                args = s, x, r, a, inv, y, ry, slot
                ref = _move(*args, None, bool(k % 2))
                got = _move(*args, w, bool(k % 2), columns)
                assert got[0] == ref[0]
                for idx in (3, 4, 5):
                    np.testing.assert_array_equal(got[idx], ref[idx])


def test_fixed_theta_orbital_table():
    from fullpf_kernels import image_table, _root_logs
    for l1,l2 in [(1,1),(2,1),(2,2)]:
        t,chart,tp,rng = _case(l1,l2,seed=548)
        theta = lift(t,chart,tp)
        ns = t.g.Ns
        x = np.stack([rng.permutation(ns)[:t.nf] for _ in range(28)])
        for k in range(2):
            state = parameters(t.prepare(theta))
            sites = state[1].copy()
            weights = state[2].copy()
            if k:
                sites[::2,3] = sites[::2,2]
                weights[:,0] = .1j
            s = (state[0],sites,weights,*state[3:])
            table = image_table(s,512)
            assert table.shape == (ns,16,ns)
            assert not image_table(s,511).size
            assert not image_table(s,512,table.nbytes-1).size
            assert not image_table((s[0],sites[:,:4],weights[:,:4],*s[3:]),512).size
            copy = table.copy()
            for row in x:
                r = _row_data(s,row)
                pt = np.empty((len(row),ns),complex)
                expected = _matrix(s,row,r,pt)
                pt2 = np.empty_like(pt)
                np.testing.assert_array_equal(_matrix(s,row,r,pt2,table),expected)
                np.testing.assert_array_equal(pt2,pt)
            np.testing.assert_array_equal(_root_logs(s,x,.3,table),_root_logs(s,x,.3))
            np.testing.assert_array_equal(table,copy)
            theta = theta+rng.normal(0,.01,len(theta))


def test_compact_table_hits_and_misses():
    from fullpf_kernels import image_table, _root_logs
    from fullpf_projected_sampler import _images
    rng = np.random.default_rng(1168)
    ns,nf = 432,66
    m = rng.normal(size=(ns,ns))+1j*rng.normal(size=(ns,ns))
    sites = (np.arange(ns)[:,None]+np.arange(5)) % ns
    weights = .06*(rng.normal(size=sites.shape)+1j*rng.normal(size=sites.shape))
    state = (m-m.T,sites,weights,nf/ns,np.zeros((ns,ns)),np.zeros(ns))
    table = image_table(state,1024)
    assert table.shape==(ns,5,ns) and table.nbytes<=24*2**20
    assert not image_table(state,1024,table.nbytes-1).size
    assert not image_table(state,1023).size
    table.flags.writeable = False
    roots = []
    for code in range(16):
        # Set the four neighbors of 0 exactly. Mix table hits and misses
        # in one root, including the path without a P transpose buffer.
        around = [0]+[1+t for t in range(4) if (code>>t)&1]
        rest = rng.choice(np.arange(5,ns),nf-len(around),replace=False)
        x = rng.permutation(np.r_[around,rest])
        roots.append(x)
        r = _row_data(state,x)
        pt = np.empty((nf,ns),complex)
        ref = _matrix(state,x,r,pt)
        got = np.full_like(pt,np.nan)
        np.testing.assert_array_equal(_matrix(state,x,r,got,table),ref)
        np.testing.assert_array_equal(got,pt)
        np.testing.assert_array_equal(_matrix(state,x,r,None,table),ref)
    x = np.stack(roots)
    np.testing.assert_array_equal(_root_logs(state,x,.25,table),_root_logs(state,x,.25))
    maps = np.stack([np.arange(ns),np.roll(np.arange(ns),1)])
    np.testing.assert_array_equal(_images(state,.25,maps,x,table),_images(state,.25,maps,x))
    for shape in [(ns,4,ns), (ns,8,ns), (ns-1,5,ns), (ns,16,ns-1)]:
        with np.testing.assert_raises_regex(ValueError,'Incompatible orbital table'):
            _images(state,.25,maps,x,np.empty(shape,complex))


if __name__ == "__main__":
    test_only_active_pairs_are_read()
    test_changed_columns_match_full_rescan()
    test_fixed_theta_orbital_table()
    test_compact_table_hits_and_misses()
    print("PASS active hop supports and changed columns")


def test_cancelling_rank_three_keeps_the_cached_minor():
    """The unscreened Pfaffian ratio for 0 -> 4 is eps, including at a node."""
    from fullpf_transitions import _pf_inplace, incoming, workspace, small_pf_value

    ns = 6
    x = np.arange(4)
    index = np.r_[x,-1,-1]
    sites = np.column_stack((np.arange(ns), np.arange(ns)))
    sites[1,1],sites[2,1] = 0,4
    weights = np.zeros((ns,2),complex)
    weights[1,1],weights[2,1] = .25,.125
    for eps in (0.,2.**-24,(-1.+.5j)*2.**-24):
        f = np.zeros((ns,ns),complex)
        f[0,1],f[2,3],f[4,1] = 1.,1.,eps
        f = f-f.T
        s = (f,sites,weights,len(x)/ns,np.zeros((ns,ns)),np.zeros(ns))
        r = _row_data(s,x)
        pt = np.empty((len(x),ns),complex)
        inv = np.linalg.inv(_matrix(s,x,r,pt))
        g = pt.T@inv
        h = f+g@pt
        reverse = incoming(s)
        work = workspace(s,reverse)
        args = (s,reverse,work,index,r,inv,g.T,h,0,4)
        cached,rank = single_hop(*args,True)
        assert rank == 3 and np.isnan(cached)
        small = work[-1][:6,:6].copy()
        poly,safe = small_pf_value(small,6)
        assert not safe
        np.testing.assert_allclose(poly,eps,rtol=0.,atol=5.e-16)
        pivoted = _pf_inplace(small,6)
        direct,direct_rank = single_hop(*args)
        ref = transition_minor(*args,-1,-1)
        assert direct_rank == rank
        if eps == 0:
            assert np.isnan(pivoted) and np.isnan(direct) and np.isnan(ref)
        else:
            assert direct == ref == pivoted
            np.testing.assert_allclose(direct,eps,rtol=0.,atol=5.e-16)
