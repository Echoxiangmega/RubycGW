"""Compare exact full and cached kernels at identical theta and RNG state.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 for small-matrix timing.
This short benchmark checks algebra/trajectories, not physical convergence.
"""
import argparse
import json
import time

import numpy as np

from unrestricted_ansatz import FullSpaceTrial,Metropolis,particle_number
from geometry import make_ring3_supercell


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--L1',type=int,default=4)
    p.add_argument('--L2',type=int,default=4)
    p.add_argument('--ansatz',choices=['slater','pfaffian'],default='pfaffian')
    p.add_argument('--roots',type=int,default=16)
    p.add_argument('--samples',type=int,default=32)
    p.add_argument('--chains',type=int,default=16)
    p.add_argument('--burn',type=int,default=2)
    p.add_argument('--thin',type=int,default=1)
    p.add_argument('--sweep-size',type=int,default=90)
    p.add_argument('--chunk-size',type=int,default=16)
    a = p.parse_args()
    g = make_ring3_supercell(a.L1,a.L2,t1=-.5,t2=.5)
    trial = FullSpaceTrial(g,particle_number(g),a.ansatz)
    rng = np.random.default_rng(654)
    seed = 'random_pair' if a.ansatz=='pfaffian' else 'random_normal'
    matrix,_,_ = trial.unpack(trial.initialize(seed))
    theta = trial.pack(matrix,rng.normal(size=trial.nj)*.03,
                       (rng.normal(size=trial.nb)+1j*rng.normal(size=trial.nb))*.02)
    occ = np.array([np.sort(rng.choice(g.Ns,trial.nf,False)) for _ in range(a.roots)])
    print(json.dumps(dict(Ns=g.Ns,Nf=trial.nf,ansatz=a.ansatz,**{
        k:v for k,v in vars(a).items() if k not in ('ansatz',)})),flush=True)
    energies,states,acceptance,results = [],[],[],{}
    for kernel in ('full','cached'):
        trial.amplitude_kernel = kernel
        start = time.perf_counter()
        energies.append(trial.local_energies(occ,theta,3.5,a.chunk_size))
        energy_seconds = time.perf_counter()-start
        sampler = Metropolis(trial,theta,rng_seed=48,chains=a.chains,sweep_size=a.sweep_size)
        start = time.perf_counter()
        x,acc = sampler.draw(theta,a.samples,burn=a.burn,thin=a.thin)
        states.append(x);acceptance.append(acc)
        results[kernel] = dict(energy_seconds=energy_seconds,sampling_seconds=time.perf_counter()-start,
                               acceptance=acc,**sampler.last_kernel_stats)
        print(json.dumps(results[kernel]),flush=True)
    np.testing.assert_allclose(energies[0],energies[1],rtol=2e-8,atol=2e-8)
    np.testing.assert_array_equal(states[0],states[1])
    assert acceptance[0]==acceptance[1]
    print(json.dumps(dict(checked=True,max_absolute_energy_error=float(np.max(abs(energies[0]-energies[1]))),
        energy_speedup=results['full']['energy_seconds']/results['cached']['energy_seconds'],
        sampling_speedup=results['full']['sampling_seconds']/results['cached']['sampling_seconds'])),flush=True)


if __name__=='__main__':
    main()
