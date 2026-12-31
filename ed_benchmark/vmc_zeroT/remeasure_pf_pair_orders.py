#!/usr/bin/env python3
"""Separate exact PF pairing/n(k) measurement of frozen physical sectors.

Independent shards keep complete chains. Merge chain-private pair/rho
blocks before discovering modes and evaluating held-out chains; never
average shard maxima or split correlated chain frames across jobs.
No VAP optimization, no LC/CO measurement and no image probes.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import prepare,read
from fullpf_projected_sampler import ProjectedSampler
from fullpf_projected_order import ProjectedObservables
from fullpf_order import measure,analyze,layout
from fullpf_fermi import characterize
from vmc_run_lock import writer_lock
from run_unrestricted_vmc import write_json,write_csv

def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def file_digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def seed_for(c,index,shard,seed):
    return int.from_bytes(hashlib.sha256(f'PFpair:{seed}:{c["parameter_sha256"]}:{index}:{shard}'.encode()).digest()[:4],'little')
def tag_ok(tag):
    if not tag or not tag.replace('-','').replace('_','').isalnum():raise ValueError('Invalid measurement tag')
def selected(plan,index):
    rows=read(plan)['candidates']
    if not 0<=index<len(rows):raise ValueError('Candidate index outside frozen plan')
    c=rows[index]
    if c['ansatz']!='pfaffian':raise ValueError('Pair measurements require a PF candidate')
    if not c.get('projection') or c['projection'].get('q') is None:raise ValueError('Use a frozen projected PF candidate')
    return c
def budget(a):
    if (a.samples<1 or a.chains<4 or a.shards<1 or a.samples%a.chains or a.chains%a.shards or a.chains//a.shards<4
        or a.samples%a.shards or a.samples//a.chains<4):raise ValueError('Equal complete independent chain shards required; each shard >=4 chains')
    return a.samples//a.shards,a.chains//a.shards

def run(a):
    tag_ok(a.tag);n,chains=budget(a)
    index,shard=divmod(a.job_index,a.shards)
    c=selected(a.plan,index)
    if min(a.threads,a.origins,a.micro,a.thin,a.correction_span,a.max_mib)<1 or min(a.burn,a.raw_burn)<0:raise ValueError('Invalid pair measurement controls')
    if not (0<=a.global_probability<1 and 0<=a.balanced_probability<1-a.global_probability):raise ValueError('Invalid proposal probabilities')
    t,theta,sec,physical=prepare(c,a.threads)
    bonds,dr,labels=layout(t.g,a.basis)
    nc,nb=bonds.shape[:2]
    resident=16*chains*(nc*nb*nb+nc*36+t.g.Ns*t.g.Ns)
    if 3*resident>a.max_mib*2**20:raise MemoryError('Pair blocks exceed conservative memory budget; reduce chains/shard or use ab')
    seed=seed_for(c,index,shard,a.rng_seed)
    settings=dict(candidate=c,index=index,tag=a.tag,shards=a.shards,shard_id=shard,samples=a.samples,chains=a.chains,
        shard_samples=n,shard_chains=chains,seed=seed,rng_seed=a.rng_seed,threads=a.threads,micro=a.micro,thin=a.thin,
        burn=a.burn,raw_burn=a.raw_burn,global_probability=a.global_probability,balanced_probability=a.balanced_probability,
        correction_span=a.correction_span,basis=a.basis,origins=a.origins,physical_projection=physical,
        computed_images=len(sec.coeff),method='independent_exact_PF_pair_shards_v1')
    ident=digest(settings);dest=a.output.resolve()/f'candidate_{index:04d}'/f'pairs_{a.tag}'/f'shard_{shard:04d}'
    dest.mkdir(parents=True,exist_ok=True)
    with writer_lock(dest,'pair_shard'):
        cf=dest/'config.json';done=dest/'summary.json'
        if cf.exists() and read(cf).get('identity')!=ident:raise ValueError('Source/measurement settings changed; use new tag')
        if done.exists():
            prev=read(done)
            if prev.get('identity')!=ident or not (dest/'pair_blocks.npz').is_file() or prev.get('pair_blocks_sha256')!=file_digest(dest/'pair_blocks.npz'):raise ValueError('Incomplete or stale shard')
            print('Completed exact pair shard',index,shard);return
        write_json(cf,dict(settings,identity=ident))
        t.global_probability=a.global_probability;t.balanced_probability=a.balanced_probability
        ch=ProjectedSampler(t,sec,seed,chains,a.micro,False,a.global_probability,a.balanced_probability,a.raw_burn,a.correction_span)
        st=time.perf_counter();x,logs,stats=ch.draw(theta,n,a.burn,a.thin);sampling=time.perf_counter()-st
        proj=ProjectedObservables(sec,logs,chains,seed+2,0)
        obs=measure(t,theta,x,dest,chains,a.origins,seed+1,a.basis,projection=proj)
        write_json(done,dict(settings,**obs,identity=ident,source_theta_sha256=c['parameter_sha256'],
                             sampling_seconds=sampling,total_seconds=time.perf_counter()-st,sampler=stats,pair_blocks_sha256=file_digest(dest/'pair_blocks.npz')))
        print('Exact pair shard complete',index,shard,n,flush=True)

def merge(a):
    tag_ok(a.tag);c=selected(a.plan,a.index)
    root=a.output.resolve()/f'candidate_{a.index:04d}'/f'pairs_{a.tag}'
    dest=root/'merged';dest.mkdir(parents=True,exist_ok=True)
    with writer_lock(dest,'pair_merge'):
        refs=[];arrays=[];ref_meta=None;loaded_bytes=0
        for shard in range(a.shards):
            path=root/f'shard_{shard:04d}'
            cfg=read(path/'config.json');summary=read(path/'summary.json')
            key=dict(cfg);ident=key.pop('identity')
            if digest(key)!=ident or summary.get('identity')!=ident or cfg.get('candidate')!=c or cfg['index']!=a.index or cfg['shard_id']!=shard or cfg['shards']!=a.shards or summary.get('source_theta_sha256')!=c['parameter_sha256']:
                raise ValueError(f'Stale pair shard {shard}')
            if cfg['seed']!=seed_for(c,a.index,shard,cfg['rng_seed']):raise ValueError('Invalid independent shard RNG')
            if summary.get('pair_blocks_sha256')!=file_digest(path/'pair_blocks.npz'):raise ValueError('Pair shard payload changed')
            # All settings except shard identity/seed need agree.
            meta={k:v for k,v in key.items() if k not in ('shard_id','seed')}
            if ref_meta is None:ref_meta=meta
            elif ref_meta!=meta:raise ValueError('Pair shard settings differ')
            with np.load(path/'pair_blocks.npz',allow_pickle=False) as z:
                data={k:z[k] for k in ('pair','rho','spatial','reps','labels','basis','torus','origins')}
            if any(not np.isfinite(data[k]).all() for k in ('pair','rho','spatial')):raise ValueError('Nonfinite pair block')
            if data['pair'].shape[0]!=cfg['shard_chains'] or data['rho'].shape[0]!=cfg['shard_chains'] or data['spatial'].shape[0]!=cfg['shard_chains'] or len(data['origins'])!=cfg['shard_samples']:
                raise ValueError('Pair block does not contain complete original chains')
            if arrays:
                for k in ('reps','labels','basis','torus'):np.testing.assert_array_equal(data[k],arrays[0][k])
            loaded_bytes+=sum(data[k].nbytes for k in ('pair','rho','spatial'))
            if 3*loaded_bytes>a.max_mib*2**20:raise MemoryError('Merged pair block budget exceeded while loading')
            refs.append(dict(shard=shard,identity=ident,pair_blocks_sha256=summary['pair_blocks_sha256'],seed=cfg['seed'],measurement_wall_seconds=summary.get('sc_measurement_seconds'),total_seconds=summary.get('total_seconds')))
            arrays.append(data)
        assert ref_meta is not None
        if len({r['seed'] for r in refs})!=a.shards:raise ValueError('Shard seeds overlap')
        n,chains=ref_meta['shard_samples'],ref_meta['shard_chains']
        if n*a.shards!=ref_meta['samples'] or chains*a.shards!=ref_meta['chains'] or n%chains:raise ValueError('Incomplete pooled chain budget')
        ident=digest(dict(shard_identities=[(r['identity'],r['pair_blocks_sha256']) for r in refs],candidate=c,tag=a.tag))
        done=dest/'summary.json'
        if done.exists():
            if read(done).get('identity')!=ident or read(done).get('pair_blocks_sha256')!=file_digest(dest/'pair_blocks.npz'):raise ValueError('Merged pair identity changed')
            print('Completed exact merged pair measurement',a.index);return
        t,_,sec,physical=prepare(c,1)
        if physical!=ref_meta['physical_projection'] or len(sec.coeff)!=ref_meta['computed_images']:raise ValueError('Merged physical sector changed')
        expected_bonds,dr,labels=layout(t.g,ref_meta['basis'])
        nc,nb=expected_bonds.shape[:2]
        for d in arrays:
            if d['pair'].shape!=(chains,nc,nb,nb) or d['rho'].shape!=(chains,nc,6,6) or d['spatial'].shape!=(chains,t.g.Ns,t.g.Ns) or d['origins'].shape!=(n,min(ref_meta['origins'],nc)) or np.any(d['origins']<0) or np.any(d['origins']>=nc) or np.any(np.diff(np.sort(d['origins'],axis=1),axis=1)<=0):
                raise ValueError('Pair shape or origin count mismatch')
            np.testing.assert_array_equal(d['reps'],t.g.reps);np.testing.assert_array_equal(d['torus'],t.g.M);np.testing.assert_array_equal(d['labels'],labels)
            if d['basis'].item()!=ref_meta['basis']:raise ValueError('Pair basis altered')
        total_bytes=sum(sum(x[k].nbytes for k in ('pair','rho','spatial')) for x in arrays)
        if 3*total_bytes>a.max_mib*2**20:raise MemoryError('Merged pair blocks exceed conservative memory budget')
        pair,rho,spatial=(np.concatenate([d[k] for d in arrays],axis=0) for k in ('pair','rho','spatial'))
        # Frame-major original chain columns for reproducible provenance.
        origins=np.concatenate([d['origins'].reshape(n//chains,chains,-1) for d in arrays],axis=1).reshape(ref_meta['samples'],-1)
        obs,tables,v=analyze(t.g,pair,rho,ref_meta['basis'],spatial)
        if not np.isclose(obs['nk_sum'],t.nf,atol=1e-8,rtol=0.):raise FloatingPointError('Merged momentum occupation sum rule failed')
        fermi,shell=characterize(t.g,t.nf,spatial);obs.update(fermi);tables.update(shell)
        for k,rows in tables.items():write_csv(dest/(k+'.csv'),rows)
        np.savez_compressed(dest/'pair_blocks.npz',pair=pair,rho=rho,spatial=spatial,reps=t.g.reps,mode=v,labels=labels,basis=ref_meta['basis'],origins=origins,torus=t.g.M)
        result=dict(ref_meta);result.update(obs)
        result.update(identity=ident,source_theta_sha256=c['parameter_sha256'],independent_shards=refs,
                    sc_samples=ref_meta['samples'],sc_origins_per_sample=min(ref_meta['origins'],nc),
                    sc_status='finite_size_only',physical_projection=physical,computed_projection_images=len(sec.coeff),pair_blocks_sha256=file_digest(dest/'pair_blocks.npz'))
        write_json(dest/'config.json',dict(ref_meta,identity=ident,independent_shards=refs));write_json(dest/'summary.json',result);write_json(dest/'pair_order.json',result)
        print('Exact merged pair chains',ref_meta['chains'],'samples',ref_meta['samples'],'nk_sum',obs['nk_sum'],flush=True)

def collect(a):
    tag_ok(a.tag);rows=[]
    for path in sorted(a.output.glob(f'candidate_*/pairs_{a.tag}/merged/summary.json')):
        d=read(path);cfg=read(path.parent/'config.json');c=d['candidate']
        if d['identity']!=cfg['identity'] or d['source_theta_sha256']!=c['parameter_sha256'] or d.get('pair_blocks_sha256')!=file_digest(path.parent/'pair_blocks.npz'):raise ValueError('Stale merged pair result')
        row=dict(**c['model'],index=d['index'],seed=c['seed'],run_dir=c['run_dir'],projection=str(c['projection']),
                 pair_run=str(path.parent),prior_E_per_site=c['prior_E_per_site'])
        for k,v in d.items():
            if (k.startswith(('sc_','fermi_')) or k=='nk_sum') and not isinstance(v,(list,dict)):row[k]=v
        rows.append(row)
    if rows:write_csv(a.output/f'pair_order_scan_{a.tag}.csv',rows)
    print(len(rows),'merged pair order candidates')

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('run');q.add_argument('--plan',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
    q.add_argument('--job-index',type=int,required=True);q.add_argument('--tag',default='default');q.add_argument('--basis',choices=['ab','extended'],default='ab')
    for k,v in dict(samples=16384,chains=32,shards=4,origins=2,threads=3,micro=248,thin=2,burn=96,raw_burn=64,correction_span=2,rng_seed=848915,max_mib=8192).items():q.add_argument('--'+k.replace('_','-'),type=int,default=v)
    q.add_argument('--global-probability',type=float,default=.01);q.add_argument('--balanced-probability',type=float,default=.4)
    q=sub.add_parser('merge');q.add_argument('--plan',type=Path,required=True);q.add_argument('--output',type=Path,required=True);q.add_argument('--index',type=int,required=True);q.add_argument('--shards',type=int,default=4);q.add_argument('--tag',default='default');q.add_argument('--max-mib',type=int,default=8192)
    q=sub.add_parser('collect');q.add_argument('--output',type=Path,required=True);q.add_argument('--tag',default='default')
    a=p.parse_args()
    if a.command=='run':run(a)
    elif a.command=='merge':
        if a.shards<1 or a.max_mib<1:p.error('Invalid merge settings')
        merge(a)
    else:collect(a)
if __name__=='__main__':main()
