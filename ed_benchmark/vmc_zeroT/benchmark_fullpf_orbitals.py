#!/usr/bin/env python3
"""Stress test the Pfaffian sampler at two orbitals per site.

This exercises general inter-orbital pairing with fixed total N, or with
separate spin populations. Optionally time a fixed-Sz Hubbard local energy.
"""
import argparse
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=3)
    parser.add_argument('--chains',type=int,default=12)
    parser.add_argument('--samples',type=int,default=96)
    parser.add_argument('--fixed-sz',action='store_true',help='Keep equal species populations separately fixed')
    parser.add_argument('--energy-u',type=float,help='Fixed-Sz optional Hubbard on-site U for local-energy timing')
    parser.add_argument('--projection-timing',type=int,default=0,metavar='REPEATS',
                        help='Benchmark fixed-spin Gamma sampling and energy with and without reuse')
    parser.add_argument('--correction-span',type=int,default=1)
    parser.add_argument('--local-filter',action='store_true')
    parser.add_argument('--global-filter',action='store_true')
    a = parser.parse_args()
    if a.projection_timing<0 or a.correction_span<1 or (a.projection_timing and a.energy_u is None):
        parser.error('Use a positive correction span, and --energy-u with positive --projection-timing')
    if (a.global_filter or a.local_filter) and not a.fixed_sz:
        parser.error('The filter benchmark requires --fixed-sz')
    if a.energy_u is not None and not a.fixed_sz:
        parser.error('--energy-u requires --fixed-sz')
    if min(a.chains,a.threads,a.samples)<=0:
        parser.error('Use positive threads, chains and samples')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key] = '1'
    import numpy as np
    from unrestricted_ansatz import FullSpaceTrial, primitive_geometry, logpf_batch
    from geometry import make_ring3_supercell
    from fullpf_kernels import (_chain, _map, _matrix, _row_data, _inverse, _products,
                                _minor, parameters, proposals)
    rng = np.random.default_rng(252)
    report = []
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    for geom,n in [(primitive_geometry(6,6),66),(make_ring3_supercell(4,4,t1=-.5,t2=.5),88)]:
        t = FullSpaceTrial(geom,n,kernel_backend='numba')
        theta = t.initialize('random_pair',.25)+rng.normal(size=t.nparam)*.012
        f,ids,b,nu,j,rows = parameters(t.prepare(theta))
        ns,nf = 2*geom.Ns,2*n
        mix = (rng.normal(size=f.shape)+1j*rng.normal(size=f.shape))*.1/np.sqrt(ns)
        ff = np.block([[f,mix],[-mix.T,f.conj()]])
        sites = np.vstack((ids,ids+geom.Ns))
        s = (ff,sites,np.vstack((b,b.conj())),nu,np.kron(np.eye(2),j),np.tile(rows,2))
        if a.fixed_sz:
            from fullpf_sectors import random_sector,sector_draw
            occ = random_sector(rng,a.chains,geom.Ns,n,n)
        else:
            occ = np.array([np.sort(rng.choice(ns,nf,replace=False)) for _ in range(a.chains)])
        worst = 0.
        # Independent dense R F R.T and pivoted logpf_batch, including double moves.
        for x in occ[:4]:
            r = _row_data(s,x)
            matrix = _matrix(s,x,r)
            inv,safe = _inverse(matrix)
            if not safe:
                raise ValueError('Unstable stress-test root')
            gt,h = _products(s,x,r,inv,True)
            for count in (1,2):
                y = x.copy()
                if a.fixed_sz:
                    for spin in range(count):
                        low = spin*geom.Ns
                        pos = rng.integers(n)+spin*n
                        y[pos] = rng.choice(np.setdiff1d(np.arange(low,low+geom.Ns),x))
                else:
                    y[rng.choice(nf,count,replace=False)] = rng.choice(np.setdiff1d(np.arange(ns),x),count,replace=False)
                actual = _minor(s,x,r,inv,gt,h,y,_row_data(s,y))
                dense = []
                for z in (x,y):
                    rr = np.zeros((nf,ns),complex)
                    rr[np.arange(nf)[:,None],sites[z]] = _row_data(s,z)
                    dense.append(rr@ff@rr.T)
                v,w = logpf_batch(np.array(dense))
                ref = np.exp(w-v)
                worst = max(worst,float(abs(actual-ref)/max(1.,abs(ref))))
                np.testing.assert_allclose(actual,ref,rtol=1.e-8,atol=1.e-9)
        frames = (a.samples+a.chains-1)//a.chains
        def batch(frames,burn):
            steps = nf*(burn+2*frames)
            slots,empty,gi,replace,logu = proposals(rng,a.chains,steps,ns,nf)
            def run(i):
                return _chain(s,occ[i],slots[i],empty[i],gi[i],replace,logu[i],nf,burn,2,frames,False)
            return _map(run,list(range(a.chains)),a.threads)
        if a.fixed_sz:
            filters = dict(global_filter=a.global_filter,local_filter=a.local_filter)
            sector_draw(s,occ,n,rng,1,0,threads=a.threads,**filters)
            start = time.perf_counter()
            samples,final,stats = sector_draw(s,occ,n,rng,frames,4,threads=a.threads,**filters)
            seconds = time.perf_counter()-start
            assert np.all(np.diff(samples,axis=1)>0)
            assert np.all((samples<geom.Ns).sum(axis=1)==n)
            accepted = stats['accepted']
        else:
            batch(1,0)
            start = time.perf_counter()
            result = batch(frames,4)
            seconds = time.perf_counter()-start
            for x,*_ in result:
                assert np.all(np.diff(x,axis=1)>0)
            stats = None
            accepted = sum(r[2] for r in result)
        attempts = a.chains*nf*(4+2*frames)
        report.append(dict(physical_sites=geom.Ns,orbitals=ns,total_particles=nf,
                           tested='fixed-Sz sampler only' if a.fixed_sz else 'fixed-N two-orbital sampler only',
                           sector_stats=stats,chains=a.chains,threads=a.threads,
                           sampling_seconds=seconds,frames=frames,proposals=attempts,
                           proposals_per_second=attempts/seconds,acceptance=accepted/attempts,
                           max_scaled_ratio_error=worst,
                           compact_F_only_GiB_8192=8192*ns*(ns-1)*8/2**30))
        if a.energy_u is not None:
            from fullpf_sectors import sector_local_energy
            h = (np.r_[t.edge_i,t.edge_i+geom.Ns],np.r_[t.edge_j,t.edge_j+geom.Ns],
                 np.tile(t.edge_t,2))
            sites_up = np.arange(geom.Ns)
            interaction = sites_up,sites_up+geom.Ns,np.full(geom.Ns,a.energy_u)
            sector_local_energy(s,samples[:1],n,h,interaction)
            start = time.perf_counter()
            energy = sector_local_energy(s,samples,n,h,interaction,threads=a.threads,chunk=8)
            report[-1].update(tested='fixed-Sz sampler and local energy only',
                local_energy_seconds=time.perf_counter()-start,energy_samples=len(samples),
                model='same Ruby hopping for both spins plus U n_up n_down',
                U=a.energy_u,max_abs_local_energy=float(np.max(abs(energy))))
        if a.projection_timing:
            from fullpf_spin_projection import (projected_spin_draw,projected_spin_energy,
                                                 projected_spin_draw_energy)
            from fullpf_symmetry import projectors
            sector = projectors(geom,'gamma')
            opts = dict(threads=a.threads,correction_span=a.correction_span,burn=4,thin=2,**filters)
            def timed(combined,seed,count):
                args = (s,occ,n,sector,np.random.default_rng(seed),count)
                start = time.process_time()
                if combined:
                    x,last,stats,el = projected_spin_draw_energy(*args,h,interaction,chunk=4,**opts)
                else:
                    x,last,stats = projected_spin_draw(*args,**opts)
                    el = projected_spin_energy(s,x,n,sector,h,interaction,threads=a.threads,chunk=4)
                return time.process_time()-start,x,last,stats,el
            for combined in (True,False):
                timed(combined,9581,1)
            runs = []
            for rno in range(a.projection_timing):
                # Pair the same random stream, alternating which arm runs first.
                seed = 435533+rno
                order = [True,False] if rno%2 else [False,True]
                results = {which:timed(which,seed,frames) for which in order}
                baseline,fused = results[False],results[True]
                np.testing.assert_array_equal(fused[1],baseline[1])
                np.testing.assert_array_equal(fused[2],baseline[2])
                np.testing.assert_allclose(fused[4],baseline[4],atol=1.e-9,rtol=1.e-10)
                if any(fused[3][key]!=val for key,val in baseline[3].items()):
                    raise AssertionError('Spin chain counters disagree')
                runs.append(dict(seed=seed,separate_cpu_s=baseline[0],joint_cpu_s=fused[0],
                                 max_abs_energy_error=float(max(abs(fused[4]-baseline[4]))),
                                 **fused[3]))
            report[-1].update(tested='fixed-Sz sampler, local energy and spatial Gamma projection',
                              images=len(sector.coeff),projected_options=opts,projected_replay=runs)
        print(json.dumps(report[-1]),flush=True)
        a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
