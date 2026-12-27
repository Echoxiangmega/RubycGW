"""Check the archived 216-site raw state against the identity projector.

Run from vmc_zeroT with PYTHONPATH=. and a single BLAS thread.
The two filters use matched seeds. Treat seeds as the replication unit.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from fullpf_projected_sampler import image_logs
from fullpf_stats import energy_diagnostics
from fullpf_symmetry import projectors
from run_fullpf_vap import read_start, validation_values
from unrestricted_ansatz import Metropolis


def measure(trial, theta, digest, seed, local, reference, extension=None):
    short = reference is not None
    chains, frames, burn, thin = (16,128,128,2) if short else (32,256,192,3)
    trial.global_filter = True
    trial.local_filter = local
    trial.global_probability = .01
    trial.balanced_probability = .4
    sampler = Metropolis(trial,theta,seed,chains)
    x,rate = sampler.draw(theta,frames*chains,burn,thin)
    el = trial.local_energies(x,theta,4.,32)
    val = el.real/trial.g.Ns
    row = dict(Ns=trial.g.Ns,Nf=trial.nf,V=4,sha256=digest,seed=seed,chains=chains,
               samples=len(x),burn=burn,thin=thin,global_filter=True,local_filter=local,
               E_per_site=val.mean(),E_imag_per_site=el.imag.mean()/trial.g.Ns,
               acceptance=rate,**energy_diagnostics(val,chains))
    if short:
        # A different BLAS or RNG version can change a long Markov trajectory.
        # Always test both local energy kernels on the same occupied states.
        sec = projectors(trial.g,'off')
        logs = image_logs(trial.prepare(theta),sec,x)
        identity = validation_values(trial,theta,sec,4.,x,logs,16,0,10)[0]
        np.testing.assert_allclose(el,identity,rtol=1.e-12,atol=1.e-12)
        row['identity_max_abs_local'] = np.max(abs(el-identity))
        print('Energy per site minus archived short run',val.mean()-reference)
        if extension:
            extend_chains(sampler,theta,seed,val,chains,thin,extension)
    return row


def extend_chains(sampler,theta,seed,first,chains,thin,output):
    """Advance the same walkers and RNG, with no new burn-in or parameter updates."""
    trial = sampler.trial
    chunks = [first]
    with output.open('x',newline='') as f:
        for index in range(9):
            if index:
                occ,_ = sampler.draw(theta,len(first),0,thin)
                local = trial.local_energies(occ,theta,4.,32)
                chunks.append(local.real/trial.g.Ns)
            cumulative = np.concatenate(chunks)
            row = dict(seed=seed,chunk=index,chunk_size=len(first),thin=thin,
                       chunk_E_per_site=chunks[-1].mean(),
                       chunk_error=energy_diagnostics(chunks[-1],chains)['energy_chain_error'],
                       cumulative_samples=len(cumulative),cumulative_E_per_site=cumulative.mean(),
                       **energy_diagnostics(cumulative,chains))
            if not index:
                writer = csv.DictWriter(f,list(row),lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--seeds',type=int,default=6)
    parser.add_argument('--extend',type=Path,
                        help='Write the initial chunk and eight more chunks of the original chains')
    args = parser.parse_args()
    if args.seeds<0:
        parser.error('Use a nonnegative number of seed pairs')
    root = Path(__file__).resolve().parent/'hole_raw'
    summary = json.loads((root/'summary.json').read_text())
    trial,theta,cfg,digest = read_start(root,1)
    if (trial.g.Ns,trial.nf,cfg['V']) != (216,66,4):
        raise ValueError('Incompatible model for the benchmark')
    with args.output.open('x',newline='') as f:
        first = measure(trial,theta,digest,summary['evaluation_rng_seed'],True,summary['E_per_site'],args.extend)
        writer = csv.DictWriter(f,list(first),lineterminator='\n')
        writer.writeheader()
        writer.writerow(first)
        f.flush()
        for i in range(args.seeds):
            for local in ((True,False) if i%2 else (False,True)):
                row = measure(trial,theta,digest,517838+i,local,None)
                writer.writerow(row)
                print(row['seed'],local,row['E_per_site'],row['energy_chain_error'],flush=True)
                f.flush()


if __name__ == '__main__':
    main()
