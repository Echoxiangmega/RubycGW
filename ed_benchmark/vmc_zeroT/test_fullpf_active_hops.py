"""Single-hop work reduction, including unsorted slots and sparse response maps."""
import numpy as np
from fullpf_kernels import (
    _energy_scratch, _fill_local, _hop_mask, _local_rows, _matrix, _move,
    _move_workspace, _row_data, _sweep_inverse, parameters,
)
from fullpf_periodic_projection import lift
from fullpf_transitions import transition_minor
from test_fullpf_exact_speedups import _case


def test_only_active_pairs_are_read():
    rng = np.random.default_rng(745)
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


if __name__ == "__main__":
    test_only_active_pairs_are_read()
    test_changed_columns_match_full_rescan()
    test_fixed_theta_orbital_table()
    print("PASS active hop supports and changed columns")
