#!/usr/bin/env python3
"""Re-evaluate an independently discovered pairing mode on other frozen
pair-RDM measurements, without remaximizing noisy eigenvalues.

The reference mode uses its original discovery chains. Identical data use
the original held-out chains; distinct targets use only whole chains whose
shard RNG is independent of reference discovery. Incommensurate Q or
different physical bond bases are reported, never silently remapped.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import prepare,read
from remeasure_pf_pair_orders import file_digest
from fullpf_order import spectrum,layout,distances
from fullpf_vertex import vertex

def open_measurement(root):
    root=root.resolve();s=read(root/'summary.json');p=root/'pair_blocks.npz'
    if s.get('pair_blocks_sha256')!=file_digest(p):raise ValueError('Need verified merged pair measurement payload')
    z=np.load(p,allow_pickle=False)
    return s,z

def chain_seeds(s):
    shards=s.get('independent_shards')
    if not shards:raise ValueError('Independent chain provenance is required')
    seeds=np.repeat([r['seed'] for r in shards],s['shard_chains'])
    if len(seeds)!=s['chains']:raise ValueError('Invalid shard chain provenance')
    return seeds

def evaluate(reference,targets,output):
    ref,rz=open_measurement(reference)
    q0=np.array([ref['sc_q1'],ref['sc_q2']],float);mode=rz['mode'];labels=rz['labels'];basis=rz['basis'].item()
    discovery=int(ref['sc_discovery_chains']);ref_seeds=chain_seeds(ref)
    if not 2<=discovery<len(ref_seeds)-1 or not np.isclose(np.linalg.norm(mode),1.,atol=1e-10):raise ValueError('Invalid reference discovery mode')
    training_seeds=np.unique(ref_seeds[:discovery]);rows=[]
    for path in targets:
        s,z=open_measurement(path)
        try:
            row=dict(**s['candidate']['model'],seed=s['candidate']['seed'],run_dir=s['candidate']['run_dir'],pair_run=str(path.resolve()),
                     reference_pair_run=str(reference.resolve()),fixed_q1=float(q0[0]),fixed_q2=float(q0[1]),basis=basis,status='ok')
            if z['basis'].item()!=basis or not np.array_equal(z['labels'],labels):
                row.update(status='different_physical_pair_basis');rows.append(row);continue
            t,_,_,_=prepare(s['candidate'],1);g=t.g;q,_,_,_=spectrum(g);diff=q-q0
            hits=np.flatnonzero(np.max(abs(diff-np.rint(diff)),axis=1)<1e-9)
            if len(hits)!=1:
                row.update(status='reference_momentum_not_supported');rows.append(row);continue
            if s['pair_blocks_sha256']==ref['pair_blocks_sha256']:
                use=np.arange(discovery,s['chains'])
                source='reference_heldout_chains'
            else:
                ts=chain_seeds(s);use=np.flatnonzero(~np.isin(ts,training_seeds))
                source='target_chains_independent_of_reference_discovery_shard_seeds'
            if len(use)<4:
                row.update(status='insufficient_independent_target_chains',fixed_chains=len(use));rows.append(row);continue
            phase=np.exp(2j*np.pi*q[hits[0]]@np.asarray(g.reps).T)
            bonds,dr,_=layout(g,basis);_,far=distances(g,bonds)
            pair=z['pair'][use];spatial=z['spatial'][use]
            tail=np.einsum('i,cdij,j->cd',mode.conj(),pair,mode)*phase
            allv=tail.real.mean(1)
            farv=tail.real[:,far].mean(1) if far.any() else np.empty(0)
            err=lambda v:float(v.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else None
            val=lambda v:float(v.mean()) if len(v) else None
            normal,_,_=vertex(spatial,bonds,dr,mode,phase,tail,far)
            row.update(fixed_chains=len(use),fixed_chain_source=source,fixed_m2=val(allv),fixed_m2_error=err(allv),
                       fixed_far=val(farv),fixed_far_error=err(farv),fixed_far_displacements=int(far.sum()))
            row.update({k.replace('sc_','fixed_',1):v for k,v in normal.items()})
            rows.append(row)
        finally:z.close()
    rz.close();output.mkdir(parents=True,exist_ok=True)
    if rows:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        with (output/'fixed_pair_mode_scan.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    print(f'{len(rows)} target states; {sum(r["status"]=="ok" for r in rows)} evaluated at fixed reference mode')
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--reference',type=Path,required=True,help='Merged reference pair measurement directory')
 p.add_argument('--targets',type=Path,nargs='+',required=True,help='Merged target measurement directories or a candidate root')
 p.add_argument('--output',type=Path,required=True);p.add_argument('--tag',default='default');a=p.parse_args()
 roots=[]
 for path in a.targets:
    if (path/'pair_blocks.npz').exists():roots.append(path)
    else:roots.extend(sorted(path.glob(f'candidate_*/pairs_{a.tag}/merged')))
 if not roots:p.error('No merged pair measurements found')
 evaluate(a.reference,roots,a.output)
if __name__=='__main__':main()
