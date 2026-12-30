import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np, json, argparse, time
from pathlib import Path
from types import SimpleNamespace
import run_unrestricted_vmc as r
from fullpf_periodic_projection import periodic_trial,lift,quotient,release_perturbation
from fullpf_symmetry import projectors,little_irreps,momentum_vector,translations
from fullpf_projected_sampler import image_logs,coherent_logs
from fullpf_projected import ProjectedPool,evaluate,sr_system
from run_fullpf_vap import sampler
from fullpf_kernels import jit

@jit
def key(x,maps,ns):
    nw=(ns+63)//64
    out=np.empty((len(x),nw),np.uint64)
    for i in range(len(x)):
        best=np.full(nw,np.uint64(0xffffffffffffffff),np.uint64)
        words=np.empty(nw,np.uint64)
        for g in range(len(maps)):
            words.fill(0)
            for a in range(x.shape[1]):
                site=maps[g,x[i,a]]
                words[site//64] |= np.uint64(1) << np.uint64(site%64)
            less=False
            for q in range(nw):
                if words[q]<best[q]:
                    less=True;break
                if words[q]>best[q]:break
            if less:best[:]=words
        out[i]=best
    return out
def rel(a,b):
    return float(np.max(np.abs(a-b))/max(1.,np.max(np.abs(a)),np.max(np.abs(b))))
def invariance(trial,theta,p,sec,maps,pool,v):
    # One trial state plus actual symmetry partners. Fermionic parity is
    # incorporated automatically in projected amplitudes on sorted roots.
    x=pool.occ[:min(3,len(pool.occ))]
    partner=np.stack([np.sort(m[xi]) for xi in x for m in maps[:min(3,len(maps))]])
    roots=np.repeat(x,min(3,len(maps)),axis=0)
    lp=image_logs(trial.prepare(theta),sec,roots)
    lq=image_logs(trial.prepare(theta),sec,partner)
    a,za,ja=evaluate(trial,theta,sec,roots,lp,v,True,32,8192,restriction=p)
    b,zb,jb=evaluate(trial,theta,sec,partner,lq,v,True,32,8192,restriction=p)
    psi=coherent_logs(lp,sec); psj=coherent_logs(lq,sec)
    # For a fixed 1D irrep g, |psi(gx)|=|psi(x)| and ratio phase is
    # character times the permutation parity, independent of parameters.
    return dict(el=rel(a,b),z=rel(za,zb),j=rel(ja.real if sec.real else ja,jb.real if sec.real else jb),
                logabs=float(np.max(abs(psi.real-psj.real))))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--sites',type=int,nargs='+',default=[72,144,288])
    parser.add_argument('--samples',type=int,default=8192)
    parser.add_argument('--micro',type=int,default=124)
    parser.add_argument('--phases',nargs='+',default=['raw','quotient','release'])
    parser.add_argument('--seeds',nargs='+',default=['lc_opposite','ps_co_even'])
    parser.add_argument('--output',required=True,type=Path)
    a=parser.parse_args()
    key(np.array([[0,2]],np.int64),np.arange(4,dtype=np.int64)[None],4)
    results=[]
    for ns in a.sites:
        l1,l2={72:(1,1),144:(2,1),288:(2,2)}[ns]
        cfg=dict(geometry='fullpf72',L1=l1,L2=l2,t=1.,t1=-.5,t2=.5,nf=None,filling='11/36',
                 ansatz='pfaffian',backflow='bond',jastrow_shells=4,trial_kind='fullpf_only',
                 pf_engine='fused',kernel_backend='numba',pf_threads=3,random_kind='mixed')
        g,nf=r.geometry(cfg); t=r.make_trial(g,nf,cfg); p=periodic_trial(t,cfg)
        for seed in a.seeds:
            tp=p.initialize(seed,.09,.01,2026)
            rng=np.random.default_rng(41)
            tp[-2*p.nb:]=rng.normal(0,.03,2*p.nb)
            tp[2*p.norb:2*p.norb+p.nj]=rng.normal(0,.04,p.nj)
            theta=lift(t,p,tp)
            q={72:'K',144:'0,1/2',288:'K'}[ns] if seed=='lc_opposite' else 'gamma'
            point= ('lg_A2' if ns!=144 else 'lg_A1') if seed=='lc_opposite' else 'lg_A1'
            tr=q in ('gamma','0,1/2')
            spatial=projectors(g,q,point,tr)
            rawsec=projectors(g,'off','none')
            opts=SimpleNamespace(seed=341,chains=32,micro=a.micro,global_probability=.05,
                                 balanced_probability=0.,raw_burn=0,correction_span=1)
            for phase in a.phases:
                if phase=='raw': sec=rawsec; restriction=p; th=theta
                elif phase=='quotient':sec=quotient(p,spatial);restriction=p;th=theta
                else:
                    sec=spatial;restriction=None
                    th,_=release_perturbation(t,p,theta,.005,123)
                chain=sampler(t,sec,opts,2)
                start=time.perf_counter();occ,logs,stats=chain.draw(th,a.samples,6,1); samp=time.perf_counter()-start
                start=time.perf_counter(); pool=ProjectedPool(sec,occ,logs); unique_time=time.perf_counter()-start
                # raw translations are NOT scalar physical symmetries;
                # count their *geometric* overlap for context only.
                if phase=='raw':
                    maps=np.asarray(translations(g))
                else:
                    maps=spatial.forward if spatial.one_dimensional else translations(g)
                start=time.perf_counter();k=key(pool.occ,maps,ns)
                _, inverse, counts=np.unique(k,axis=0,return_inverse=True,return_counts=True)
                extra=len(pool.occ)-len(counts); canon_time=time.perf_counter()-start
                err=None if phase=='raw' else invariance(t,th,restriction,sec,maps,pool,4.)
                row=dict(ns=ns,nf=nf,seed=seed,phase=phase,point=point,q=q,tr=tr,images=len(sec.coeff),samples=a.samples,
                         unique=len(pool.occ),orbit_unique=len(counts),extra=extra,additional_fraction=extra/len(pool.occ),
                         canon_time=canon_time,unique_time=unique_time,sample_time=samp,invariance=err)
                results.append(row);print(json.dumps(row),flush=True)
                a.output.write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
