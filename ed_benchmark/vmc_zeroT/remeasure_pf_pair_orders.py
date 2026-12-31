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

def write_pair_blocks(t,basis,pair,rho,spatial,origins,dest,extra=None):
    """One analysis on complete independent chains, not per chunk."""
    obs,tables,v=analyze(t.g,pair,rho,basis,spatial)
    if not np.isclose(obs['nk_sum'],t.nf,atol=1e-8,rtol=0.):raise FloatingPointError('Pooled momentum occupation sum rule failed')
    fermi,shell=characterize(t.g,t.nf,spatial);obs.update(fermi);tables.update(shell)
    for k,rows in tables.items():write_csv(dest/(k+'.csv'),rows)
    _,_,labels=layout(t.g,basis)
    np.savez_compressed(dest/'pair_blocks.npz',pair=pair,rho=rho,spatial=spatial,reps=t.g.reps,mode=v,labels=labels,basis=basis,origins=origins,torus=t.g.M,**(extra or {}))
    return obs

def conditional_blocks(a,t,theta,sec,x,logs,chains,seed):
    """Optional exact-expectation Rao–Blackwell conditional pair RDM.
    Do not mix a numerical failure in this estimator with an old local
    estimator on selected frames: their conditional means given x differ.
    Fail the shard rather than introducing a state-dependent mixture."""
    from fullpf_conditional_rdm_multi import conditional_rdm_multi
    bonds,_,_=layout(t.g,a.basis);flat=bonds.reshape(-1,2)
    pair,rho,spatial,d=conditional_rdm_multi(t,theta,sec,x,logs,chains,seed,bonds,r1=a.rho_removals,r2=a.pair_removals)
    ps,rs=d['pair_sources'],d['rho_sources']
    if ps.shape!=(len(x),a.pair_removals) or rs.shape!=(len(x),a.rho_removals):
        raise ValueError('Incomplete conditional source metadata')
    if np.any(ps< -1) or np.any(ps>=len(flat)) or np.any(rs<0) or np.any(rs>=t.g.Ns):
        raise ValueError('Invalid conditional source index')
    n=np.zeros((len(x),t.g.Ns),bool);np.put_along_axis(n,x,True,axis=1)
    if not np.all(np.take_along_axis(n,rs,axis=1)):raise ValueError('Removed site was not occupied')
    valid=ps>=0;rr,cc=np.nonzero(valid);bb=flat[ps[rr,cc]]
    if not np.all(n[rr,bb[:,0]]&n[rr,bb[:,1]]):raise ValueError('Removed pair was not occupied')
    zero=np.any(~valid,axis=1)
    if np.any(zero):
        if np.any(valid[zero]) or np.any(n[zero][:,flat[:,0]]&n[zero][:,flat[:,1]]):
            raise ValueError('Invalid zero occupied-bond frame')
    if a.conditional_density_diagonal=='direct':
        # Same independent unbiased direct density diagonal replacement as
        # the legacy local estimator. Only pure PSD preserves per-frame
        # one-body positivity before any such replacement.
        origin=t.g.reduce((0,0))[0]
        for i in range(chains):
            roots=x[i::chains]
            diag=np.bincount((roots%6).ravel(),minlength=6)/(len(roots)*t.g.num_cells)
            np.fill_diagonal(rho[i,origin],diag)
            spatial[i]=.5*(spatial[i]+spatial[i].conj().T)
            np.fill_diagonal(spatial[i],np.bincount(roots.ravel(),minlength=t.g.Ns)/len(roots))
    extra=dict(pair_sources=ps,rho_sources=rs,pair_estimator=np.array('conditional_psd'))
    meta=dict(pair_trace=np.asarray(d['pair_trace'],float),pair_success=np.asarray(d['pair_success'],float))
    if (any(v.shape!=(chains,) or not np.isfinite(v).all() for v in meta.values())
            or np.any(meta['pair_trace']<0.) or np.any(meta['pair_success']<0.) or np.any(meta['pair_success']>1.)):
        raise FloatingPointError('Invalid conditional chain diagnostics')
    return pair,rho,spatial,np.empty((len(x),0),np.int64),extra,meta


def chunked_measure(a,t,theta,sec,ch,dest,settings,ident,n,chains,seed):
    """Resume the same independent Markov chains and origin RNG, and
    accumulate *chain* means by frame count. Do not average per-chunk
    eigenvalues. The original monolithic path stays available."""
    import tempfile
    from run_fullpf_vap import save_npz
    cp=dest/'pair_checkpoint.npz';count=0;sampling=measurement=0.;stats=[]
    pair_sum=rho_sum=spatial_sum=None
    conditional=a.estimator=='conditional_psd'
    origin_count=0 if conditional else min(a.origins,t.g.num_cells)
    origins=np.empty((0,origin_count),np.int64)
    ps=np.empty((0,a.pair_removals),np.int64);rs=np.empty((0,a.rho_removals),np.int64)
    trace_sum=np.zeros(chains);success_sum=np.zeros(chains)
    rng=np.random.default_rng(np.random.SeedSequence([seed,738103]))
    if cp.exists():
        with np.load(cp,allow_pickle=False) as z:
            if z['identity'].item()!=ident:raise ValueError('Pair checkpoint settings changed')
            count=int(z['samples']);pair_sum=z['pair_sum'];rho_sum=z['rho_sum'];spatial_sum=z['spatial_sum'];origins=z['origins'];ch.occ=z['occ']
            ch.rng.bit_generator.state=json.loads(z['chain_rng'].item());rng.bit_generator.state=json.loads(z['origin_rng'].item())
            sampling,measurement=map(float,z['times']);stats=json.loads(z['stats'].item())
            if conditional:ps=z['pair_sources'];rs=z['rho_sources'];trace_sum=z['trace_sum'];success_sum=z['success_sum']
        expected_bonds,_,_=layout(t.g,a.basis);nc,nb=expected_bonds.shape[:2]
        if (count<1 or count>n or count%chains or len(origins)!=count or
                origins.shape!=(count,origin_count) or np.any(origins<0) or np.any(origins>=nc)
                or (conditional and (ps.shape!=(count,a.pair_removals) or rs.shape!=(count,a.rho_removals) or trace_sum.shape!=(chains,) or success_sum.shape!=(chains,) or np.any(ps< -1) or np.any(ps>=nc*nb) or np.any(rs<0) or np.any(rs>=t.g.Ns) or not np.isfinite(trace_sum).all() or not np.isfinite(success_sum).all() or np.any(trace_sum<0.) or np.any(success_sum<0.) or np.any(success_sum>count+1e-8) or np.any((ps<0).any(axis=1)&(ps>=0).any(axis=1))))
                or pair_sum.shape!=(chains,nc,nb,nb) or rho_sum.shape!=(chains,nc,6,6)
                or spatial_sum.shape!=(chains,t.g.Ns,t.g.Ns) or ch.occ.shape!=(chains,t.nf)
                or np.any(ch.occ<0) or np.any(ch.occ>=t.g.Ns) or np.any(np.diff(ch.occ,axis=1)<=0)
                or sum(q['samples'] for q in stats)!=count
                or any(not np.isfinite(x).all() for x in (pair_sum,rho_sum,spatial_sum))):
            raise ValueError('Invalid complete-chain pair checkpoint')
    chunks_done=0
    while count<n:
        size=min(a.chunk_samples,n-count);st=time.perf_counter()
        x,logs,sampler_stats=ch.draw(theta,size,a.burn if count==0 else 0,a.thin)
        sampling+=time.perf_counter()-st;st=time.perf_counter()
        origin_seed=int(rng.integers(2**32,dtype=np.uint64))
        if conditional:
            pair,rho,spatial,org,extra,diag=conditional_blocks(a,t,theta,sec,x,logs,chains,origin_seed)
            ps=np.concatenate([ps,extra['pair_sources']],axis=0);rs=np.concatenate([rs,extra['rho_sources']],axis=0)
            trace_sum+=size*diag['pair_trace'];success_sum+=size*diag['pair_success']
        else:
            proj=ProjectedObservables(sec,logs,chains,origin_seed,0)
            # Standard, validated exact pair kernel and normalization.
            # Temporary chunk summaries never supply physical maxima/errors.
            with tempfile.TemporaryDirectory(prefix='pair_chunk_',dir=dest) as tmp:
                measure(t,theta,x,Path(tmp),chains,a.origins,origin_seed,a.basis,projection=proj)
                with np.load(Path(tmp)/'pair_blocks.npz',allow_pickle=False) as z:
                    pair,rho,spatial=z['pair'],z['rho'],z['spatial'];org=z['origins']
        if pair_sum is None:
            pair_sum=size*pair;rho_sum=size*rho;spatial_sum=size*spatial
        else:
            pair_sum+=size*pair;rho_sum+=size*rho;spatial_sum+=size*spatial
        origins=np.concatenate([origins,org],axis=0)
        measurement+=time.perf_counter()-st
        count+=size;stats.append(dict(samples=size,sampler=sampler_stats))
        checkpoint_extra=dict(pair_sources=ps,rho_sources=rs,trace_sum=trace_sum,success_sum=success_sum) if conditional else {}
        save_npz(cp,identity=ident,samples=count,**checkpoint_extra,pair_sum=pair_sum,rho_sum=rho_sum,spatial_sum=spatial_sum,origins=origins,occ=ch.occ,
                 chain_rng=json.dumps(ch.rng.bit_generator.state),origin_rng=json.dumps(rng.bit_generator.state),
                 times=np.array([sampling,measurement]),stats=json.dumps(stats,default=lambda x:x.item()))
        write_json(dest/'progress.json',dict(identity=ident,samples_completed=count,samples_requested=n,partial=count<n))
        print('[pair shard chunk]',count,'/',n,flush=True)
        chunks_done+=1
        if a.max_chunks and chunks_done>=a.max_chunks and count<n:return None
    extra=dict(pair_sources=ps,rho_sources=rs,pair_estimator=np.array('conditional_psd')) if conditional else None
    obs=write_pair_blocks(t,a.basis,pair_sum/n,rho_sum/n,spatial_sum/n,origins,dest,extra)
    if conditional:obs.update(conditional_pair_trace=(trace_sum/n).tolist(),conditional_pair_success=(success_sum/n).tolist(),sc_pair_removals_per_sample=a.pair_removals,sc_rho_removals_per_sample=a.rho_removals)
    obs.update(sc_samples=n,sc_origins_per_sample=origin_count,sc_measurement_seconds=measurement,
               sampling_seconds=sampling,total_seconds=sampling+measurement,sampler_chunks=stats,
               chunked_complete_chain_measurement=True)
    return obs


def run(a):
    tag_ok(a.tag);n,chains=budget(a)
    index,shard=divmod(a.job_index,a.shards)
    c=selected(a.plan,index)
    if min(a.threads,a.origins,a.micro,a.thin,a.correction_span,a.max_mib)<1 or min(a.burn,a.raw_burn,a.chunk_samples,a.max_chunks)<0:raise ValueError('Invalid pair measurement controls')
    if a.chunk_samples and (a.chunk_samples%chains or a.chunk_samples<4*chains):raise ValueError('Pair chunk samples must contain at least four complete frames per shard chain')
    if a.max_chunks and not a.chunk_samples:raise ValueError('MAX_CHUNKS requires chunked pair measurement')
    if not (0<=a.global_probability<1 and 0<=a.balanced_probability<1-a.global_probability):raise ValueError('Invalid proposal probabilities')
    t,theta,sec,physical=prepare(c,a.threads)
    bonds,dr,labels=layout(t.g,a.basis)
    nc,nb=bonds.shape[:2]
    resident=16*chains*(nc*nb*nb+nc*36+t.g.Ns*t.g.Ns)
    if 3*resident>a.max_mib*2**20:raise MemoryError('Pair blocks exceed conservative memory budget; reduce chains/shard or use ab')
    if a.estimator=='conditional_psd':
        if not 1<=a.pair_removals<=8 or not 1<=a.rho_removals<=8:raise ValueError('Use 1..8 conditional removals per visit')
        eval_count=min(n,a.chunk_samples or n)
        scratch=eval_count*(24*nc*nb*a.pair_removals+16*t.g.Ns*a.rho_removals)
        if 3*(resident+scratch)>a.max_mib*2**20:raise MemoryError('Conditional ratio buffers exceed budget; use smaller chunk/shard or ab basis')
    seed=seed_for(c,index,shard,a.rng_seed)
    settings=dict(candidate=c,index=index,tag=a.tag,shards=a.shards,shard_id=shard,samples=a.samples,chains=a.chains,
        shard_samples=n,shard_chains=chains,seed=seed,rng_seed=a.rng_seed,threads=a.threads,micro=a.micro,thin=a.thin,
        burn=a.burn,raw_burn=a.raw_burn,global_probability=a.global_probability,balanced_probability=a.balanced_probability,
        correction_span=a.correction_span,basis=a.basis,origins=a.origins,physical_projection=physical,
        computed_images=len(sec.coeff),method='independent_exact_PF_pair_shards_v1')
    if a.chunk_samples:settings.update(chunk_samples=a.chunk_samples,method='independent_exact_PF_pair_shards_v2_chunked')
    if a.estimator=='conditional_psd':settings.update(pair_estimator=a.estimator,pair_removals=a.pair_removals,rho_removals=a.rho_removals,conditional_density_diagonal=a.conditional_density_diagonal)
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
        if a.chunk_samples:
            obs=chunked_measure(a,t,theta,sec,ch,dest,settings,ident,n,chains,seed)
            if obs is None:return
        else:
            st=time.perf_counter();x,logs,stats=ch.draw(theta,n,a.burn,a.thin);sampling=time.perf_counter()-st
            if a.estimator=='conditional_psd':
                ms=time.perf_counter()
                pair,rho,spatial,org,extra,diag=conditional_blocks(a,t,theta,sec,x,logs,chains,seed+1)
                obs=write_pair_blocks(t,a.basis,pair,rho,spatial,org,dest,extra)
                obs.update(sc_samples=n,sc_origins_per_sample=0,sc_measurement_seconds=time.perf_counter()-ms,
                    conditional_pair_trace=diag['pair_trace'].tolist(),conditional_pair_success=diag['pair_success'].tolist(),
                    sc_pair_removals_per_sample=a.pair_removals,sc_rho_removals_per_sample=a.rho_removals)
            else:
                proj=ProjectedObservables(sec,logs,chains,seed+2,0)
                obs=measure(t,theta,x,dest,chains,a.origins,seed+1,a.basis,projection=proj)
            obs.update(sampling_seconds=sampling,total_seconds=time.perf_counter()-st,sampler=stats)
        result=dict(settings);result.update(obs)
        result.update(identity=ident,source_theta_sha256=c['parameter_sha256'],pair_blocks_sha256=file_digest(dest/'pair_blocks.npz'))
        write_json(dest/'pair_order.json',result);write_json(done,result)
        print('Exact pair shard complete',index,shard,n,flush=True)

def merge(a):
    tag_ok(a.tag);c=selected(a.plan,a.index)
    root=a.output.resolve()/f'candidate_{a.index:04d}'/f'pairs_{a.tag}'
    dest=root/'merged';dest.mkdir(parents=True,exist_ok=True)
    with writer_lock(dest,'pair_merge'):
        refs=[];arrays=[];ref_meta=None;loaded_bytes=0;all_trace=[];all_success=[]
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
                if cfg.get('pair_estimator')=='conditional_psd':
                    for k in ('pair_sources','rho_sources','pair_estimator'):data[k]=z[k]
                    all_trace.extend(summary['conditional_pair_trace']);all_success.extend(summary['conditional_pair_success'])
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
        conditional=ref_meta.get('pair_estimator')=='conditional_psd'
        origin_count=0 if conditional else min(ref_meta['origins'],nc)
        for d in arrays:
            if d['pair'].shape!=(chains,nc,nb,nb) or d['rho'].shape!=(chains,nc,6,6) or d['spatial'].shape!=(chains,t.g.Ns,t.g.Ns) or d['origins'].shape!=(n,origin_count) or np.any(d['origins']<0) or np.any(d['origins']>=nc) or np.any(np.diff(np.sort(d['origins'],axis=1),axis=1)<=0):
                raise ValueError('Pair shape or origin count mismatch')
            np.testing.assert_array_equal(d['reps'],t.g.reps);np.testing.assert_array_equal(d['torus'],t.g.M);np.testing.assert_array_equal(d['labels'],labels)
            if d['basis'].item()!=ref_meta['basis']:raise ValueError('Pair basis altered')
            if conditional:
                ps,rs=d['pair_sources'],d['rho_sources']
                if (d['pair_estimator'].item()!='conditional_psd' or ps.shape!=(n,ref_meta['pair_removals']) or rs.shape!=(n,ref_meta['rho_removals'])
                        or np.any(ps< -1) or np.any(ps>=nc*nb) or np.any(rs<0) or np.any(rs>=t.g.Ns) or np.any((ps<0).any(axis=1)&(ps>=0).any(axis=1))):
                    raise ValueError('Invalid merged conditional source roster')
        total_bytes=sum(sum(x[k].nbytes for k in ('pair','rho','spatial')) for x in arrays)
        if 3*total_bytes>a.max_mib*2**20:raise MemoryError('Merged pair blocks exceed conservative memory budget')
        pair,rho,spatial=(np.concatenate([d[k] for d in arrays],axis=0) for k in ('pair','rho','spatial'))
        # Frame-major original chain columns for reproducible provenance.
        origins=np.concatenate([d['origins'].reshape(n//chains,chains,origin_count) for d in arrays],axis=1).reshape(ref_meta['samples'],origin_count)
        extra=None
        if conditional:
            extra=dict(pair_estimator=np.array('conditional_psd'))
            for k,r in [('pair_sources',ref_meta['pair_removals']),('rho_sources',ref_meta['rho_removals'])]:
                extra[k]=np.concatenate([d[k].reshape(n//chains,chains,r) for d in arrays],axis=1).reshape(ref_meta['samples'],r)
            if len(all_trace)!=ref_meta['chains'] or len(all_success)!=ref_meta['chains'] or not np.isfinite(all_trace).all() or not np.isfinite(all_success).all() or np.any(np.asarray(all_trace)<0.) or np.any(np.asarray(all_success)<0.) or np.any(np.asarray(all_success)>1.):raise ValueError('Conditional chain diagnostics incomplete')
        obs=write_pair_blocks(t,ref_meta['basis'],pair,rho,spatial,origins,dest,extra)
        if conditional:obs.update(conditional_pair_trace=all_trace,conditional_pair_success=all_success,
                                  sc_pair_removals_per_sample=ref_meta['pair_removals'],sc_rho_removals_per_sample=ref_meta['rho_removals'])
        result=dict(ref_meta);result.update(obs)
        result.update(identity=ident,source_theta_sha256=c['parameter_sha256'],independent_shards=refs,
                    sc_samples=ref_meta['samples'],sc_origins_per_sample=origin_count,
                    sc_status='finite_size_only',physical_projection=physical,computed_projection_images=len(sec.coeff),pair_blocks_sha256=file_digest(dest/'pair_blocks.npz'))
        write_json(dest/'config.json',dict(ref_meta,identity=ident,independent_shards=refs));write_json(dest/'pair_order.json',result);write_json(dest/'summary.json',result)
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
    for k,v in dict(samples=16384,chains=32,shards=4,origins=2,threads=3,micro=248,thin=2,burn=96,raw_burn=64,correction_span=2,rng_seed=848915,max_mib=8192,chunk_samples=0,max_chunks=0).items():q.add_argument('--'+k.replace('_','-'),type=int,default=v)
    q.add_argument('--global-probability',type=float,default=.01);q.add_argument('--balanced-probability',type=float,default=.4)
    q.add_argument('--estimator',choices=['local','conditional_psd'],default='local',help='Conditional PSD is optional, same expectation but different per-frame estimator')
    q.add_argument('--pair-removals',type=int,default=1);q.add_argument('--rho-removals',type=int,default=1)
    q.add_argument('--conditional-density-diagonal',choices=['psd','direct'],default='psd')
    q=sub.add_parser('merge');q.add_argument('--plan',type=Path,required=True);q.add_argument('--output',type=Path,required=True);q.add_argument('--index',type=int,required=True);q.add_argument('--shards',type=int,default=4);q.add_argument('--tag',default='default');q.add_argument('--max-mib',type=int,default=8192)
    q=sub.add_parser('collect');q.add_argument('--output',type=Path,required=True);q.add_argument('--tag',default='default')
    a=p.parse_args()
    if a.command=='run':run(a)
    elif a.command=='merge':
        if a.shards<1 or a.max_mib<1:p.error('Invalid merge settings')
        merge(a)
    else:collect(a)
if __name__=='__main__':main()
