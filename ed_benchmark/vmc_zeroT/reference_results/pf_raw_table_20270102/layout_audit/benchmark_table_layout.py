"""Fixed-stream actual raw and projected comparisons of cache layouts."""
import os,sys,time,json,argparse,hashlib
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('output',type=Path);p.add_argument('--samples',type=int,default=8192);p.add_argument('--projected-samples',type=int,default=96)
a=p.parse_args();sys.path.insert(0,str(a.repo.resolve()/'ed_benchmark'/'vmc_zeroT'))
import numpy as np
from types import SimpleNamespace
import run_unrestricted_vmc as r
import fullpf_projected_sampler as sampler_module
import fullpf_projected as projected_module
from fullpf_periodic_projection import periodic_trial,lift
from fullpf_symmetry import projectors,momentum_vector
from fullpf_gauge_symmetry import gauge_projectors,little_irreps
from fullpf_kernels import image_table
from run_fullpf_vap import sampler
cfg=dict(geometry='fullpf72',L1=2,L2=2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',pf_threads=3,random_kind='mixed')
g,nf=r.geometry(cfg);t=r.make_trial(g,nf,cfg);p=periodic_trial(t,cfg);rng=np.random.default_rng(41)
tp=p.initialize('lc_opposite',.09,.01,2026);tp[-2*p.nb:]=rng.normal(0,.03,2*p.nb);tp[2*p.norb:2*p.norb+p.nj]=rng.normal(0,.04,p.nj)
theta=lift(t,p,tp);raw=projectors(g,'off','none')
opts=SimpleNamespace(seed=341,chains=32,micro=120,global_probability=.05,balanced_probability=0.,raw_burn=0,correction_span=1)
sha=lambda x:hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
rows=[];lane_bytes=16*g.Ns*g.Ns
def table_for(layout):
    def generate(s,visits,available=None):
        if layout==0:return image_table(s,0)
        if layout==16:return image_table(s,visits,available)
        budget=layout*lane_bytes
        if available is not None:budget=min(budget,available)
        return image_table(s,visits,budget,partial=layout==11)
    return generate
def draw(layout,samples):
    sampler_module.image_table=table_for(layout)
    c=sampler(t,raw,opts,2);st=time.perf_counter();cpu=time.process_time()
    x,logs,stats=c.draw(theta,samples,6,1)
    wall=time.perf_counter()-st;cost=time.process_time()-cpu
    return dict(phase='raw_draw',layout=layout,wall=wall,cpu=cost,occ=sha(x),logs=sha(logs),rng=repr(c.rng.bit_generator.state),end=sha(c.occ),stats=stats),x
for l in (0,5,11,16):draw(l,64)
ref=None
for l in (16,5,11,11,5,16,16,11,5):
    q,x=draw(l,a.samples)
    key={k:v for k,v in q.items() if k not in ('layout','wall','cpu')}
    if ref is None:ref=key
    assert key==ref,'Raw trajectory changed'
    # Actual occupancy neighborhoods (physical 4 neighbor columns).
    occupied=np.zeros((len(x),g.Ns),bool);np.put_along_axis(occupied,x,True,axis=1)
    codes=np.zeros(x.shape,np.int8)
    for k in range(4):
        codes|=(occupied[np.arange(len(x))[:,None],t.btargets[x,k+1]].astype(np.int8)<<k)
    q['patterns']=np.bincount(codes.ravel(),minlength=16).tolist()
    rows.append(q);a.output.write_text(json.dumps(rows,indent=2));print({k:v for k,v in q.items() if k!='rng'},flush=True)
sampler_module.image_table=table_for(16)
theta=theta+np.random.default_rng(123).normal(0,.005,len(theta))
qname='0,1/2';sec=gauge_projectors(g,qname,little_irreps(g,momentum_vector(g,qname),nf)[0],nf,True)
opts.chains=4;opts.balanced_probability=.4
x,logs,_=sampler(t,sec,opts,2).draw(theta,a.projected_samples,6,1)
for grad in (True,False):
    def evaluate(layout,xx,ll):
        projected_module.image_table=table_for(layout)
        st=time.perf_counter();cpu=time.process_time()
        values=projected_module.evaluate(t,theta,sec,xx,ll,4.,grad,64)
        wall=time.perf_counter()-st;cost=time.process_time()-cpu
        return dict(phase='projected_grad' if grad else 'projected_energy',layout=layout,wall=wall,cpu=cost,hashes=[sha(v) for v in values if v is not None])
    for l in (0,5,11,16):evaluate(l,x[:2],logs[:2])
    ref=None
    for l in (16,5,11,0,0,11,5,16):
        row=evaluate(l,x,logs)
        if ref is None:ref=row['hashes']
        assert row['hashes']==ref,'Projection kernel changed'
        rows.append(row);a.output.write_text(json.dumps(rows,indent=2));print(row,flush=True)
