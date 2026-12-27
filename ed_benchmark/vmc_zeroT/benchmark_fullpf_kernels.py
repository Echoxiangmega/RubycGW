"""Single-thread CPU benchmarks of raw chains, signed logs and hop energies.

Run once on the previous checkout and once on the current one, passing
the same completed unrestricted training directory and fixed RNG stream.
No remote code or reference checkout is loaded by this script.
"""
import argparse
import os
from pathlib import Path
from time import thread_time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--repeats',type=int,default=7)
    parser.add_argument('--global-filter',action='store_true')
    parser.add_argument('--projection-probes',type=int,default=None,
                        help='Also time projected evaluation on 12 fixed roots, e.g. 6 or 8')
    a = parser.parse_args()
    for env in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[env] = '1'
    if a.repeats<1:
        parser.error('Use positive repeat count')
    import numpy as np
    import json
    import hashlib
    import run_unrestricted_vmc as runner
    import fullpf_kernels as kernel
    from measure_fullpf_order import read_parameters
    cfg = json.loads((a.run/'config.json').read_text())
    _,theta,digest = read_parameters(a.run,False)
    cfg.update(trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',
               mc_seed=None,sr_scratch_dir=None,packed_sr=False,packed_layout='active',
               amplitude_kernel='cached',pf_threads=1,derivative_kernel='auto')
    g,nf = runner.geometry(cfg)
    t = runner.make_trial(g,nf,cfg)
    prep = t.prepare(theta)
    s = kernel.parameters(prep)
    occ = np.stack([np.random.default_rng(i+50).choice(g.Ns,t.nf,replace=False)
                    for i in range(32)])
    rows = []
    def timing(name,fn,loops=1):
        result = fn()
        out_hash = hashlib.sha256()
        for block in (result if isinstance(result,tuple) else (result,)):
            if block is not None:
                out_hash.update(np.ascontiguousarray(block).tobytes())
        tag = out_hash.hexdigest()
        del result
        elapsed = []
        for _ in range(a.repeats):
            t0 = thread_time()
            for rep in range(loops):
                fn()
            elapsed.append((thread_time()-t0)*1000/loops)
        lo,mid,hi = np.percentile(elapsed,[25,50,75])
        rows.append(dict(Ns=g.Ns,Nf=nf,kernel=name,repeats=a.repeats,median_ms=mid,
                         p25_ms=lo,p75_ms=hi,theta_sha256=digest,output_sha256=tag))
        print(name,mid,'ms',flush=True)
    timing('signed_logs_32',lambda:kernel._root_logs(s,occ,prep.jconstant),8)
    timing('energy_hops_32',lambda:kernel._energy(s,occ,t.edge_i,t.edge_j,t.edge_t,
                                                  float(cfg['V']),True)[0],3)
    path = a.run/'checkpoint.npz'
    x = None
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            if 'sampler_occ' in z and len(z['sampler_occ'])>=5:
                x = z['sampler_occ'][:5]
    if x is None:
        rng = np.random.default_rng(502)
        x = np.stack([np.sort(rng.choice(g.Ns,nf,replace=False)) for _ in range(5)])
    cases = []
    for i in range(5):
        rng = np.random.default_rng(8400+i)
        slots,empty,gi,rep,u = kernel.proposals(rng,1,16*nf,g.Ns,nf,.05)
        bal = kernel.balance_choices(rng,slots.shape,.4,.05)
        cases.append((s,x[i],slots[0],empty[0],gi[0],rep,u[0],nf,0,1,16,False,bal[0]))
    timing('five_chains_x16',lambda:np.stack([kernel._chain(*args)[0] for args in cases]))
    if a.global_filter:
        timing('five_chains_x16_filtered',lambda:np.stack([
            kernel._chain(*args,True)[0] for args in cases]))
    if a.projection_probes is not None:
        from fullpf_projected import evaluate
        from fullpf_projected_sampler import image_logs
        from fullpf_symmetry import projectors
        if a.projection_probes < 2:
            parser.error('Choose at least two probes for projected timing')
        sec = projectors(g,'gamma')
        rng = np.random.default_rng(81973)
        roots = np.stack([np.sort(rng.choice(g.Ns,nf,replace=False)) for _ in range(12)])
        logs = image_logs(prep,sec,roots)
        offsets = rng.random((len(roots),2))
        for grad,budget in ((True,a.projection_probes),(False,0),(True,0)):
            def measure():
                return evaluate(t,theta,sec,roots,logs,float(cfg['V']),grad,16,3072,
                                budget,offsets)
            timing(f'gamma12_grad{int(grad)}_probes{budget}',measure)
    runner.write_csv(a.output,rows)


if __name__=='__main__':
    main()
