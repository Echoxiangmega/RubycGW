"""Time only fixed-spin Hamiltonian validation, independent of PF sampling."""
import json
from pathlib import Path
from time import perf_counter, process_time
import sys
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from unrestricted_ansatz import primitive_geometry
from fullpf_symmetry import projectors
from fullpf_spin_projection import spin_maps, check_hamiltonian
from fullpf_sectors import _edges


def dense(sec, sites, hopping, density):
    i,j,t = _edges(hopping,2*sites,True)
    a,b,v = _edges(density,2*sites,False)
    h = np.zeros((2*sites,2*sites),complex)
    d = np.zeros(h.shape)
    np.add.at(h,(i,j),t)
    np.add.at(h,(j,i),t.conj())
    np.add.at(d,(a,b),v)
    d += d.T.copy()
    for p in sec.forward:
        if (not np.allclose(h,h[p][:,p],rtol=1.e-12,atol=1.e-13)
                or not np.allclose(d,d[p][:,p],rtol=1.e-12,atol=1.e-13)):
            raise ValueError("Changed couplings")
    return (i,j,t),(a,b,v)


def main():
    g = primitive_geometry(6,6)
    l = g.Ns
    sec = spin_maps(projectors(g,"gamma"),l)
    i,j = [np.asarray([getattr(e,k) for e in g.edges]) for k in ("i","j")]
    t = np.asarray([g.t[e.kind] for e in g.edges])
    hop = np.r_[i,i+l],np.r_[j,j+l],np.tile(t,2)
    den = np.arange(l),l+np.arange(l),np.full(l,8.)
    ref = dense(sec,l,hop,den)
    new = check_hamiltonian(sec,l,hop,den)
    for a,b in zip(ref,new):
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x,y)
    for fun in (dense,check_hamiltonian):
        try:
            fun(sec,l,hop,tuple(v[:-1] for v in den))
        except ValueError:
            continue
        raise AssertionError("Missing onsite term was not detected")
    for repeat in range(4):
        order = [dense,check_hamiltonian]
        for fun in (order[::-1] if repeat%2 else order):
            start,cpu = perf_counter(),process_time()
            fun(sec,l,hop,den)
            print(json.dumps(dict(check=fun.__name__, sites=l, orbitals=2*l,
                  maps=len(sec.forward), repeat=repeat, wall=perf_counter()-start,
                  cpu=process_time()-cpu)),flush=True)


if __name__ == "__main__":
    main()
