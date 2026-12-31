"""Reproducible exact projected step from the repository's saved PF states.

Run in ed_benchmark/vmc_zeroT in the target checkout, with BLAS set to 1.
For interleaved warm runs, supply lines "size phase samples repeats" on stdin.
"""
import json
import hashlib
import sys
from pathlib import Path
from time import process_time
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path.cwd()))
import run_fullpf_vap as vap
from fullpf_gauge_symmetry import gauge_projectors, signed_quotient
from fullpf_periodic_projection import periodic_trial, restrict, release_perturbation


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def run(ns, phase, samples, repeats):
    source = {144: "fullpf_sector_speed/raw144", 216: "fullpf_speed/hole_raw",
              288: "fullpf_sector_speed/raw288"}[ns]
    t, theta, cfg, _ = vap.read_start(Path("reference_results") / source, 3)
    q, point, tr = {144: ("0,1/2", "sg_B1", True), 216: ("gamma", "sg_E1", True),
                    288: ("K", "lg_A1", False)}[ns]
    if phase == "raw":
        q, point, tr = "off", "none", False
    if phase == "imag":
        assert ns == 144
    if phase not in ("release", "raw", "periodic", "imag"):
        raise ValueError(phase)
    sector = gauge_projectors(t.g, q, point, t.nf, tr, np.pi/2 if phase == "imag" else 0.)
    chart = None
    if ns != 216 and phase != "raw":
        p = periodic_trial(t, cfg)
        if phase == "release":
            theta, _ = release_perturbation(t, p, theta, .01, 619)
        else:
            chart = p
            theta = restrict(t, p, theta)
            sector = signed_quotient(sector, p, "pfaffian")
    elif ns == 216 and phase == "periodic":
        raise ValueError("216 fixture is already unrestricted")
    opts = SimpleNamespace(seed=341, chains=32, micro=124, samples=samples,
        batch=64, max_mib=4400, probes=0, full_from=0, thin=1, burn=2,
        global_probability=.01, balanced_probability=.4, raw_burn=0, correction_span=1,
        sr_blas_threads=3, sr_scratch_dir=None, shift=.05, lr=.01, max_norm=.25,
        radius=.1, max_backtracks=5, min_ess=.6, control='energy', cg_tol=1.e-6,
        cg_maxiter=100, dual_rows=2048, sr_precondition_rank=64)
    for rep in range(repeats):
        chain = vap.sampler(t, sector, opts, 2)
        tic = process_time()
        updated, row = vap.step(t, theta, chain, float(cfg["V"]), opts, opts.burn,
                                1, restriction=chart)
        row.update(cpu_seconds=process_time()-tic, ns=ns, nf=t.nf, phase=phase, q=q,
                   point=point, tr=tr, images=len(sector.coeff), repeat=rep,
                   parameters=len(theta), start=digest(theta), update=digest(updated),
                   endpoint=digest(chain.occ))
        print(json.dumps(row, default=lambda x: x.item()), flush=True)


if __name__ == "__main__":
    for line in sys.stdin:
        size, case, budget, n = line.strip().split()
        run(int(size), case, int(budget), int(n))
        print("done", flush=True)
