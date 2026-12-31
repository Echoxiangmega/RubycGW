#!/usr/bin/env python3
"""Merge complete independent-chain shards of frozen energy remeasurement.

Each Slurm shard contains the *same number of frames per chain*; merge
frame-major arrays by concatenating the chain columns, NOT concatenating
flattened samples. Never average shard Rhat/ESS/error bars. Reject changed
sources/settings, duplicate RNG seeds, incomplete shards and invalid counts.
Merged output supports collect/frozen-v, not MCMC continuation.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import read,collect
from fullpf_stats import energy_diagnostics
from unrestricted_ansatz import block_error
from vmc_run_lock import writer_lock
import run_unrestricted_vmc as runner
import run_fullpf_vap as vap

def load_shard(root,c):
    cfg=read(root/'config.json');summary=read(root/'summary.json')
    ident=cfg.get('identity')
    content={k:v for k,v in cfg.items() if k!='identity'}
    if ident!=hashlib.sha256(json.dumps(content,sort_keys=True).encode()).hexdigest():
        raise ValueError(f'Invalid shard configuration identity: {root}')
    if cfg.get('candidate')!=c or cfg.get('method')!='independent_exact_energy':
        raise ValueError(f'Frozen shard candidate/method differs: {root}')
    if any(summary.get(k)!=v for k,v in content.items()):
        raise ValueError(f'Shard summary/config mismatch: {root}')
    with np.load(root/'checkpoint.npz',allow_pickle=False) as z:
        if z['identity'].item()!=ident:raise ValueError(f'Shard checkpoint identity differs: {root}')
        vals=z['values'];elapsed=float(z['elapsed'])
        counts=z['interaction_counts'] if cfg.get('with_v_slope') else None
        rng_state=json.loads(z['rng'].item());occ=z['occ']
    Nf,Ns=c['model']['Nf'],c['model']['Ns'];n=cfg['samples'];ch=cfg['chains']
    if (ch<1 or n%ch or n<4*ch or len(vals)!=n or not np.isfinite(vals).all()
            or not np.isfinite(elapsed) or elapsed<0 or occ.shape!=(ch,Nf)
            or np.any(occ<0) or np.any(occ>=Ns) or np.any(np.diff(occ,axis=1)<=0)):
        raise ValueError(f'Incomplete/invalid chain shard: {root}')
    if counts is not None and (len(counts)!=n or np.any(counts<0) or np.any(counts>Nf)):
        raise ValueError(f'Invalid interaction counts: {root}')
    if not np.isclose(summary['E_per_site'],vals.mean().real/Ns,rtol=1e-12,atol=1e-12):
        raise ValueError(f'Stale shard energy summary: {root}')
    return cfg,vals,counts,elapsed,rng_state

def merge_arrays(shards):
    """Return frame-major merged values, slope counts, and chain metadata."""
    if len(shards)<2:raise ValueError('At least two independent shards are required')
    cfgs=[s[0] for s in shards]
    def settings(cfg):
        return {k:v for k,v in cfg.items() if k not in ('identity','seed','threads')}
    if any(settings(x)!=settings(cfgs[0]) for x in cfgs[1:]):
        raise ValueError('Different sampling settings or frozen projectors across shards')
    seeds=[x['seed'] for x in cfgs]
    if len(set(seeds))!=len(seeds):raise ValueError('Duplicate actual shard RNG seed')
    states=[json.dumps(q[4],sort_keys=True) for q in shards]
    if len(set(states))!=len(states):raise ValueError('Duplicate saved RNG state across shards')
    per=cfgs[0]['chains']
    values=np.concatenate([s[1].reshape(-1,per) for s in shards],axis=1).reshape(-1)
    counts=None
    if cfgs[0].get('with_v_slope'):
        counts=np.concatenate([s[2].reshape(-1,per) for s in shards],axis=1).reshape(-1)
    return values,counts,seeds,per*len(shards)

def merge_one(root,dest,plan,index,number,expected_samples=None,expected_chains=None):
    c=plan['candidates'][index]
    dirs=[root/f'shard_{i:04d}'/f'candidate_{index:04d}' for i in range(number)]
    shards=[load_shard(q,c) for q in dirs]
    vals,counts,seeds,chains=merge_arrays(shards)
    if (expected_samples is not None and len(vals)!=expected_samples) or (expected_chains is not None and chains!=expected_chains):
        raise ValueError(f"Merged sample/chain count mismatch: {len(vals)} / {chains}")
    cfg={k:v for k,v in shards[0][0].items() if k not in ('identity','samples','chains','seed','threads','chunk_samples','method')}
    cfg.update(method='independent_exact_energy_merged_shards',samples=len(vals),chains=chains,
        shard_count=number,shard_seeds=seeds,shard_identities=[q[0]['identity'] for q in shards],
        shard_threads=[q[0]['threads'] for q in shards],shard_chains=shards[0][0]['chains'],
        shard_samples=shards[0][0]['samples'],shard_chunk_samples=shards[0][0]['chunk_samples'],
        frames_per_chain=len(vals)//chains,merge_layout='frame_major_chain_columns')
    identity=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    dest.mkdir(parents=True,exist_ok=True)
    with writer_lock(dest,'merge'):
        if (dest/'config.json').exists() and read(dest/'config.json').get('identity')!=identity:
            raise ValueError(f'Existing merged configuration differs: {dest}')
        runner.write_json(dest/'config.json',dict(cfg,identity=identity))
        extra={} if counts is None else {'interaction_counts':counts}
        # No fake RNG or MCMC state: this is a final merged evaluation only.
        vap.save_npz(dest/'checkpoint.npz',identity=identity,values=vals,**extra)
        Ns=c['model']['Ns'];d=energy_diagnostics(vals,chains);mean=vals.mean()
        times=[q[3] for q in shards]
        result=dict(cfg,E_per_site=float(mean.real/Ns),E_imag_per_site=float(mean.imag/Ns),
            E_per_site_error=d['energy_chain_error']/Ns,block_error_per_site=block_error(vals,chains)/Ns,
            variance_per_site=float(np.mean(abs(vals-mean.real)**2)/Ns),
            shard_elapsed_seconds=times,sum_shard_elapsed_seconds=float(sum(times)),
            max_shard_elapsed_seconds=float(max(times)),**d)
        if counts is not None:
            sd=energy_diagnostics(counts.astype(complex),chains)
            result.update(dE_dV_per_site=float(counts.mean()/Ns),dE_dV_error_per_site=sd['energy_chain_error']/Ns,
                          slope_ess=sd.get('energy_ess_estimate'),slope_rhat=sd.get('energy_split_rhat'))
        runner.write_json(dest/'summary.json',result)
        print(f'[merged] {index} {len(vals)} samples, {chains} independent chains, E/N={result["E_per_site"]:.9f}',flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--source-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--shards',type=int,required=True);p.add_argument('--index',type=int,nargs='+')
    p.add_argument('--expected-samples',type=int);p.add_argument('--expected-chains',type=int)
    a=p.parse_args();plan=read(a.plan);n=len(plan['candidates']);idx=range(n) if a.index is None else a.index
    if a.shards<2 or any(i<0 or i>=n for i in idx):p.error('Invalid shard count or candidate index')
    if a.source_root.resolve()==a.output.resolve():p.error('Use a separate merged output directory')
    for i in idx:merge_one(a.source_root,a.output/f'candidate_{i:04d}',plan,i,a.shards,a.expected_samples,a.expected_chains)
    collect(a)
if __name__=='__main__':main()
