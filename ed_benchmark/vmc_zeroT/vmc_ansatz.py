"""Varma-style complex Slater x density-Jastrow ansatz for Hex18."""
from __future__ import annotations

from functools import partial
from itertools import product
import numpy as np


def _minimum_image_distances(g):
    """Exact torus distances with a Gauss-reduced two-dimensional basis.

    Reduce the translation basis (not the physical cell or orbitals) until
    |a| <= |b| and |a.b| <= |a|^2 / 2. Round both fractional coordinates.
    The resulting vector has norm <= sqrt(3)/2 |b|. A further b shift of
    magnitude >= 2 has perpendicular component >= 1.5 sqrt(3)/2 |b|.
    For each remaining b shift the optimum a coordinate is a nearest
    integer to a number bounded by 1/2 + 1.5/2. Nine images suffice.
    """
    basis = np.array(g.B,dtype=float,copy=True)
    if basis.shape!=(2,2) or not np.isfinite(basis).all() or np.linalg.det(basis)==0:
        raise ValueError('Expected a nonsingular two-dimensional translation basis')
    for _ in range(128):
        a,b = basis.T
        if a@a > b@b:
            basis = basis[:,::-1].copy()
            a,b = basis.T
        multiple = np.rint((a@b)/(a@a))
        if multiple == 0:
            break
        basis[:,1] -= multiple*a
    else:
        raise ValueError('Failed to reduce torus basis')
    inv = np.linalg.inv(basis)
    pos = np.asarray(g.positions,float)
    i,j = np.triu_indices(g.Ns,1)
    table = np.zeros((g.Ns,g.Ns))
    shifts = np.array(list(product((-1,0,1),repeat=2)))@basis.T
    # Bound extra workspace independently of the number of shells.
    for start in range(0,len(i),65536):
        rows = slice(start,start+65536)
        u,v = i[rows],j[rows]
        dr = pos[v]-pos[u]
        dr -= np.rint(dr@inv.T)@basis.T
        best = np.full(len(u),np.inf)
        for shift in shifts:
            value = dr-shift
            np.minimum(best,np.einsum('ij,ij->i',value,value),out=best)
        table[u,v] = table[v,u] = np.sqrt(best)
    return table


def _distance_shells(distance,eligible,n_shells,tol):
    """Group using the first distance of each shell, preserving the tolerance."""
    i,j = np.triu_indices(len(distance),1)
    if eligible is not None:
        take = eligible[i,j]
        i,j = i[take],j[take]
    ds = distance[i,j]
    ordered = np.sort(ds)
    radii = []
    start = 0
    while start < len(ds) and (n_shells<=0 or len(radii)<n_shells):
        d = ordered[start]
        radii.append(d)
        start += 1
        while start<len(ds) and abs(ordered[start]-d)<=tol:
            start += 1
    mats = np.zeros((len(radii),len(distance),len(distance)),float)
    counts = np.zeros(len(radii),int)
    for k,d in enumerate(radii):
        take = abs(ds-d)<=tol
        u,v = i[take],j[take]
        mats[k,u,v] = mats[k,v,u] = 1.
        counts[k] = len(u)
    return np.asarray(radii),mats,counts


def minimum_image_shells(g, n_shells: int = 4, tol: float = 1e-8):
    """Construct symmetric pair matrices grouped by PBC Euclidean distance."""
    return _distance_shells(_minimum_image_distances(g),None,n_shells,tol)


def bond_aware_jastrow_channels(g, n_nonbond_shells: int = 4, tol: float = 1e-8):
    """Separate t, t1, t2 graph bonds followed by nonbond distance shells."""
    ns = g.Ns
    distance = _minimum_image_distances(g)
    graph = np.zeros((3,ns,ns))
    eligible = np.ones((ns,ns),bool)
    labels,distances,counts = [],[],[]
    for k,kind in enumerate(("t","t1","t2")):
        ds = []
        for e in g.edges:
            if e.kind != kind:
                continue
            i,j = int(e.i),int(e.j)
            if not eligible[i,j]:
                raise RuntimeError(f"Duplicate graph pair in bond-aware Jastrow: {tuple(sorted((i,j)))}")
            eligible[i,j] = eligible[j,i] = False
            graph[k,i,j] = graph[k,j,i] = 1.
            ds.append(distance[i,j])
        labels.append(f"bond:{kind}")
        distances.append(float(np.mean(ds)) if ds else float("nan"))
        counts.append(len(ds))
    shells,mats,n = _distance_shells(distance,eligible,n_nonbond_shells,tol)
    labels.extend(f'nonbond:r{i+1}' for i in range(len(shells)))
    mats = np.concatenate((graph,mats))
    if np.any(mats.sum(axis=0)>1.):
        raise RuntimeError("Bond-aware Jastrow channels overlap")
    return labels,np.r_[distances,shells],mats,np.r_[counts,n]



def jastrow_channels(g, mode: str = "distance", n_shells: int = 4):
    """Unified Jastrow channel constructor.

    mode='distance':
        old behavior, all pairs grouped only by distance.
    mode='bond_aware':
        separate t/t1/t2 graph bonds, then n_shells nonbond distance shells.
    """
    mode = str(mode).lower()
    if mode == "distance":
        distances, mats, counts = minimum_image_shells(g, n_shells=n_shells)
        labels = [f"distance:r{i+1}" for i in range(len(distances))]
        return labels, distances, mats, counts
    if mode == "bond_aware":
        return bond_aware_jastrow_channels(g, n_nonbond_shells=n_shells)
    raise ValueError(f"Unknown Jastrow mode: {mode}")



def bond_backflow_channels(g):
    """A/B-resolved intra-triangle plus shared inter-triangle backflow.

    The backflow orbital deformation is
        Q_BF[i,a](x) = Q[i,a]
          + sum_k eta_k sum_j B_k[i,j] (n_j-nu) Q[j,a].

    Ruby t bonds live entirely inside one elementary triangle, so they are
    split into independent A/B channels. The t1 and t2 bonds connect the two
    triangle sublattices and remain shared:
        k in {t_A, t_B, t1, t2}.

    This is the minimal extension that lets the correlation dressing respond
    differently on A and B triangles without assigning arbitrary A/B
    ownership to inter-triangle bonds.
    """
    ns = g.Ns
    labels = ["t_A", "t_B", "t1", "t2"]
    mats = np.zeros((4, ns, ns), dtype=float)
    counts = np.zeros(4, dtype=int)
    seen = set()
    for e in g.edges:
        i, j = int(e.i), int(e.j)
        key = tuple(sorted((i, j)))
        if key in seen:
            raise RuntimeError(f"Duplicate graph pair in backflow channels: {key}")
        seen.add(key)

        if e.kind == "t":
            oi=i % 6
            oj=j % 6
            if oi < 3 and oj < 3:
                k=0
            elif oi >= 3 and oj >= 3:
                k=1
            else:
                raise RuntimeError(
                    f"Intra-triangle t bond crosses A/B sectors: {i}-{j}"
                )
        elif e.kind == "t1":
            k=2
        elif e.kind == "t2":
            k=3
        else:
            continue
        mats[k, i, j] = mats[k, j, i] = 1.0
        counts[k] += 1
    return [f"eta_{x}" for x in labels], mats, counts


def one_body_seed_hamiltonian(g, seed: str, seed_amplitude: float, star_formfactor) -> np.ndarray:
    """Auxiliary one-body Hamiltonian used only to initialize variational states."""
    ns = g.Ns
    h = np.zeros((ns, ns), complex)
    for e in g.edges:
        t = float(g.t[e.kind])
        h[e.i, e.j] += t
        h[e.j, e.i] += t

    s = seed.lower()
    amp = float(seed_amplitude)

    def add_ps_co(a):
        # Transverse pseudospin CO seed inferred from the converged normal/CO
        # branch: on every primitive cell, favour A-triangle local orbital 1
        # and B-triangle local orbital 2 (global orbital 5).  The zero-trace
        # onsite pattern selects a pseudospin direction without shifting the
        # cell-average chemical potential.
        onsite=np.asarray(
            [0.5,-1.0,0.5, 0.5,0.5,-1.0],
            dtype=float,
        )
        for i in range(ns):
            h[i,i] += float(a)*onsite[i%6]

    def add_lc(a, opposite):
        for loop in [x for x in g.cycles() if len(x) == 3]:
            is_a = loop[0] % 6 < 3
            chirality = (
                1.0
                if (not opposite or is_a)
                else -1.0
            )
            for i, j in zip(loop, loop[1:] + loop[:1]):
                h[i, j] += 1j * chirality * float(a)
                h[j, i] -= 1j * chirality * float(a)

    if s in ("sd", "isd"):
        sign = 1.0 if s == "sd" else -1.0
        f = np.asarray(star_formfactor, float)
        for fb, e in zip(f, g.edges):
            z = sign * amp * fb
            h[e.i, e.j] += z
            h[e.j, e.i] += z
    elif s=="ps_co":
        add_ps_co(amp)
    elif s=="mix_co_lc_opposite":
        a=amp/np.sqrt(2.0)
        add_ps_co(a)
        add_lc(a,opposite=True)
    elif s=="lc_same":
        add_lc(amp,opposite=False)
    elif s=="lc_opposite":
        add_lc(amp,opposite=True)
    elif s != "normal":
        raise ValueError(f"Unknown VMC seed: {seed}")
    return h


def one_body_seed(g, nf: int, seed: str, seed_amplitude: float, star_formfactor) -> np.ndarray:
    """Return occupied orbitals of the physically seeded auxiliary one-body H."""
    h = one_body_seed_hamiltonian(g, seed, seed_amplitude, star_formfactor)
    _, u = np.linalg.eigh(h)
    return np.asarray(u[:, :nf], dtype=np.complex128)


def build_netket_model(
    M0: np.ndarray,
    shell_matrices: np.ndarray,
    use_jastrow: bool,
    backflow_matrices: np.ndarray | None = None,
    initial_v: np.ndarray | None = None,
    initial_eta: np.ndarray | None = None,
):
    """Create a Flax-Linen log-wavefunction model lazily."""
    import jax
    import jax.numpy as jnp
    from flax import linen as nn
    import netket as nk

    M0 = np.asarray(M0, np.complex128)
    shells_np = np.asarray(shell_matrices, np.float64)
    backflow_np = (
        None if backflow_matrices is None
        else np.asarray(backflow_matrices, np.float64)
    )
    ns, nf = M0.shape
    initial_v_np = None if initial_v is None else np.asarray(initial_v, np.float64)
    initial_eta_np = None if initial_eta is None else np.asarray(initial_eta, np.complex128)
    if backflow_np is not None and backflow_np.shape[1:] != (ns, ns):
        raise ValueError("backflow_matrices must have shape (n_channels,Ns,Ns)")

    class LogSlaterDensityJastrow(nn.Module):
        @nn.compact
        def __call__(self, n: jax.Array) -> jax.Array:
            def init_M(key):
                del key
                return jnp.asarray(M0)

            M = self.param("M", init_M)
            if use_jastrow:
                def init_v(key):
                    del key
                    if initial_v_np is None:
                        return jnp.zeros((shells_np.shape[0],), dtype=jnp.float64)
                    return jnp.asarray(initial_v_np, dtype=jnp.float64)
                v = self.param("v", init_v)
            else:
                v = None
            if backflow_np is not None:
                def init_eta(key):
                    del key
                    if initial_eta_np is None:
                        return jnp.zeros((backflow_np.shape[0],), dtype=jnp.complex128)
                    return jnp.asarray(initial_eta_np, dtype=jnp.complex128)
                eta = self.param("eta", init_eta)
                backflow = jnp.asarray(backflow_np)
            else:
                eta = None
                backflow = None

            Q, _ = jnp.linalg.qr(M, mode="reduced")
            shells = jnp.asarray(shells_np)
            filling = nf / ns

            @partial(jnp.vectorize, signature="(n)->()")
            def logpsi(x):
                occupied = jnp.nonzero(x, size=nf)[0]
                dn = x - filling
                if backflow is not None:
                    dQ = jnp.einsum("k,kij,j,ja->ia", eta, backflow, dn, Q)
                    Qx = Q + dQ
                else:
                    Qx = Q
                A = Qx[occupied]
                logdet = nk.jax.logdet_cmplx(A)
                if use_jastrow and shells.shape[0] > 0:
                    features = 0.5 * jnp.einsum("i,sij,j->s", dn, shells, dn)
                    return logdet + jnp.dot(v, features)
                return logdet

            return logpsi(n)

    return LogSlaterDensityJastrow()


def build_projected_netket_model(
    M0: np.ndarray,
    shell_matrices: np.ndarray,
    use_jastrow: bool,
    site_maps: np.ndarray,
    characters: np.ndarray,
    partner_characters: np.ndarray | None = None,
    time_reversal_even: bool = False,
    initial_tr_phase: float = 0.0,
    backflow_matrices: np.ndarray | None = None,
    initial_v: np.ndarray | None = None,
    initial_eta: np.ndarray | None = None,
):
    """Create a symmetry-projected log wavefunction for variation after projection.

    For a target one-dimensional irrep with characters chi_g, the model is

        Psi_Gamma(x) = sum_g chi_g^* (U_g Psi)(x)

    up to an irrelevant overall 1/|G| factor. For the site permutation
    c_i^dag -> c_{p(i)}^dag,

        (U_g Psi)(x_target) = s_g(x_source) Psi(x_source),
        x_source[i] = x_target[p(i)],

    where s_g is the fermionic reordering parity. The same complex Slater
    matrix and real density-Jastrow parameters are shared by all group images.
    """
    import jax
    import jax.numpy as jnp
    from flax import linen as nn
    import netket as nk

    M0 = np.asarray(M0, np.complex128)
    shells_np = np.asarray(shell_matrices, np.float64)
    backflow_np = (
        None if backflow_matrices is None
        else np.asarray(backflow_matrices, np.float64)
    )
    maps_np = np.asarray(site_maps, np.int32)
    chars_np = np.asarray(characters, np.complex128)
    partner_chars_np = (
        None if partner_characters is None
        else np.asarray(partner_characters, np.complex128)
    )
    ns, nf = M0.shape
    initial_v_np = None if initial_v is None else np.asarray(initial_v, np.float64)
    initial_eta_np = None if initial_eta is None else np.asarray(initial_eta, np.complex128)
    if backflow_np is not None and backflow_np.shape[1:] != (ns, ns):
        raise ValueError("backflow_matrices must have shape (n_channels,Ns,Ns)")
    if maps_np.ndim != 2 or maps_np.shape[1] != ns:
        raise ValueError("site_maps must have shape (|G|, Ns)")
    if chars_np.shape != (maps_np.shape[0],):
        raise ValueError("characters length does not match site_maps")
    if partner_chars_np is not None and partner_chars_np.shape != chars_np.shape:
        raise ValueError("partner_characters shape does not match characters")

    class LogProjectedSlaterDensityJastrow(nn.Module):
        @nn.compact
        def __call__(self, n: jax.Array) -> jax.Array:
            def init_M(key):
                del key
                return jnp.asarray(M0)

            M = self.param("M", init_M)
            if use_jastrow:
                def init_v(key):
                    del key
                    if initial_v_np is None:
                        return jnp.zeros((shells_np.shape[0],), dtype=jnp.float64)
                    return jnp.asarray(initial_v_np, dtype=jnp.float64)
                v = self.param("v", init_v)
            else:
                v = None
            if backflow_np is not None:
                def init_eta(key):
                    del key
                    if initial_eta_np is None:
                        return jnp.zeros((backflow_np.shape[0],), dtype=jnp.complex128)
                    return jnp.asarray(initial_eta_np, dtype=jnp.complex128)
                eta = self.param("eta", init_eta)
                backflow = jnp.asarray(backflow_np)
            else:
                eta = None
                backflow = None

            Q, _ = jnp.linalg.qr(M, mode="reduced")
            shells = jnp.asarray(shells_np)
            maps = jnp.asarray(maps_np)
            chars = jnp.asarray(chars_np)
            partner_chars = (
                None if partner_chars_np is None else jnp.asarray(partner_chars_np)
            )
            if time_reversal_even:
                tr_phase = self.param(
                    "tr_phase",
                    lambda key: jnp.asarray(initial_tr_phase, dtype=jnp.float64),
                )
            else:
                tr_phase = None
            filling = nf / ns

            def base_logpsi(x):
                occupied = jnp.nonzero(x, size=nf)[0]
                dn = x - filling
                if backflow is not None:
                    dQ = jnp.einsum("k,kij,j,ja->ia", eta, backflow, dn, Q)
                    Qx = Q + dQ
                else:
                    Qx = Q
                A = Qx[occupied]
                out = nk.jax.logdet_cmplx(A)
                if use_jastrow and shells.shape[0] > 0:
                    features = 0.5 * jnp.einsum("i,sij,j->s", dn, shells, dn)
                    out = out + jnp.dot(v, features)
                return out

            def fock_sign(p, source):
                occupied = jnp.nonzero(source, size=nf)[0]
                mapped = p[occupied]
                # Number of inversions in mapped creation-operator order.
                cmp = mapped[:, None] > mapped[None, :]
                inv = jnp.sum(jnp.triu(cmp, k=1), dtype=jnp.int32)
                return jnp.where((inv & 1) == 0, 1.0, -1.0)

            def projected_logpsi(x):
                # source[i] = target[p(i)] for U_p acting on amplitudes.
                sources = jax.vmap(lambda p: x[p])(maps)
                logs = jax.vmap(base_logpsi)(sources)
                signs = jax.vmap(fock_sign)(maps, sources)
                shift = jnp.max(jnp.real(logs))
                amps = jnp.exp(logs - shift)
                z = jnp.sum(jnp.conj(chars) * signs * amps)
                if partner_chars is not None:
                    z = z + jnp.sum(jnp.conj(partner_chars) * signs * amps)
                if time_reversal_even:
                    # Spinless time reversal is complex conjugation K in the
                    # occupation basis. The trainable phase spans all real
                    # (T-invariant up to a global phase) combinations of the
                    # projected state and its time-reversed partner.
                    phase = jnp.exp(1j * tr_phase)
                    z = phase * z + jnp.conj(phase * z)
                # Exact symmetry/TR nodes are allowed. A tiny complex floor
                # avoids undefined log/gradient only at floating-point zero.
                tiny = jnp.asarray(1e-300 + 0.0j, dtype=z.dtype)
                z_safe = jnp.where(jnp.abs(z) > 1e-300, z, tiny)
                return shift + jnp.log(z_safe)

            # Support arbitrary leading batch/sample dimensions, as in the
            # unprojected NetKet model.
            return jnp.vectorize(projected_logpsi, signature="(n)->()")(n)

    return LogProjectedSlaterDensityJastrow()
