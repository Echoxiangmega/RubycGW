#!/usr/bin/env python3
"""Independent full-H replay of the CV's exact Markov pool."""
import argparse,hashlib,json,time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from remeasure_vmc_commuted_cv import setup,sampler,full_local,read,interaction_counts
from fullpf_projected import ProjectedPool
from fullpf_stats import energy_diagnostics

def run(dest,out,save_values=None):
    cfg=read(dest/'config.json');c=cfg['candidate'];a=SimpleNamespace(**cfg)
    t,theta,sec,P,chart=setup(c,a.threads);V=c['model']['V'];Ns=t.g.Ns
    index=int(dest.name.split('_')[-1]);seedbase=int.from_bytes(hashlib.sha256(f'CV:{a.rng_seed}:{c["parameter_sha256"]}:{index}'.encode()).digest()[:8],'little')
    seeds=np.random.SeedSequence(seedbase).generate_state(3,dtype=np.uint64)
    ch=sampler(t,sec,a,int(seeds[1]),a.balanced_probability)
    with np.load(dest/'checkpoint.npz',allow_pickle=False) as z:
        cv=z['values'];cheap=z['cheap_values'];last=z['occ'];oldrng=json.loads(z['rng'].item())
        counts=z['interaction_counts'] if a.with_v_slope else None;cv_times=z['times'];cv_counts=z['work_counts']
    vals=[];inter=[];roots=0
    wall0,cpu0=time.perf_counter(),time.process_time();sample_cpu=H_cpu=0.
    for i in range(0,len(cv),a.chunk_samples):
        size=min(a.chunk_samples,len(cv)-i);st=time.process_time()
        x,logs,_=ch.draw(theta,size,a.burn if i==0 else 0,a.thin)
        sample_cpu+=time.process_time()-st;st=time.process_time()
        pool=ProjectedPool(sec,x,logs)
        vals.append(full_local(t,theta,sec,pool.occ,pool.logs,V,a.batch)[pool.index]);roots+=len(pool.occ)
        H_cpu+=time.process_time()-st
        if a.with_v_slope:inter.append(interaction_counts(x))
        print(f'audit complete {i+size}/{len(cv)}',flush=True)
    cpu=time.process_time()-cpu0;wall=time.perf_counter()-wall0
    np.testing.assert_array_equal(last,ch.occ);assert oldrng==ch.rng.bit_generator.state
    if counts is not None:np.testing.assert_array_equal(counts,np.concatenate(inter))
    full=np.concatenate(vals);data={}
    for name,v in [('full',full),('cv',cv),('cheap',cheap),('paired_cv_minus_full',cv-full),('paired_cheap_minus_full',cheap-full)]:
        st=energy_diagnostics(v,a.chains);data[name]=dict(E_per_site=float(v.mean().real/Ns),SE=float(st['energy_chain_error']/Ns),ESS=st['energy_ess_estimate'],Rhat=st['energy_split_rhat'])
    data.update(Ns=Ns,Nf=t.nf,ansatz=c['ansatz'],images=len(sec.coeff),samples=len(cv),exact_same_rng_endpoint=True,
        exact_same_interaction_counts=counts is not None,full_cpu=cpu,full_wall=wall,full_sample_cpu=sample_cpu,full_H_cpu=H_cpu,full_roots=roots,
        CV_cpu=float(cv_times[1]),CV_wall=float(cv_times[0]),CV_exact_roots=int(cv_counts[0]),CV_cheap_roots=int(cv_counts[1]),
        measured_cpu_speedup=float(cpu/cv_times[1]),measured_CPU_efficiency_ratio=float(cpu/cv_times[1]*(data['full']['SE']/data['cv']['SE'])**2))
    if save_values is not None:np.savez_compressed(save_values,full=full,chains=a.chains,endpoint=last)
    out.write_text(json.dumps(data,indent=2)+'\n');print(json.dumps(data,indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('candidate',type=Path);p.add_argument('output',type=Path);p.add_argument('--save-values',type=Path,help='Optional local full-H replay pool for independent audit');a=p.parse_args();run(a.candidate,a.output,a.save_values)
