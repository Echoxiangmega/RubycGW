"""Matched exact raw proposal replay from actual frozen LC/CO PF trial states."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare
from fullpf_kernels import _chain,_map,proposals,balance_choices,parameters
from fullpf_projected_sampler import ProjectedSampler
from fullpf_symmetry import projectors

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('sources',nargs='+',type=Path);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--threads',type=int,default=2);ap.add_argument('--chains',type=int,default=32)
    ap.add_argument('--samples',type=int,default=8192);ap.add_argument('--micro',type=int,default=124)
    a=ap.parse_args();rows=[]
    for path in a.sources:
        rep=json.loads((path/'summary.json').read_text())
        c=source(dict(run_dir=str(path),V=rep['V'],E_per_site=rep['E_per_site']))
        t,theta,sec,phys=prepare(c,a.threads);
        if c['ansatz']=='slater':
            from slater_correlations import embedded
            t,theta=embedded(t,theta);t.pf_threads=a.threads
        s=parameters(t.prepare(theta))
        for balprob in (0.,.4):
            init=ProjectedSampler(t,projectors(t.g,'off','none'),2026,a.chains,a.micro,False,.01,balprob).draw(theta,a.chains,32,1)[0]
            num=a.samples//a.chains
            r=np.random.default_rng(125)
            steps=(6+num)*a.micro
            slots,empty,glob,repl,logu=proposals(r,a.chains,steps,t.g.Ns,t.nf,.01)
            bal=balance_choices(r,slots.shape,balprob,.01)
            def run(lazy):
                return _map(lambda i:_chain(s,init[i],slots[i],empty[i],glob[i],repl,logu[i],a.micro,6,1,num,False,bal[i],False,False,lazy),list(range(a.chains)),a.threads)
            # Warm both routes on just a few chains, not measured.
            for lazy in (False,True):
                _chain(s,init[0],slots[0,:a.micro*8],empty[0,:a.micro*8],glob[0,:a.micro*8],repl,logu[0,:a.micro*8],a.micro,6,1,2,False,bal[0,:a.micro*8],False,False,lazy)
            times={0:[],1:[]};cpu={0:[],1:[]};ref=None
            for rep in range(2):
                for lazy in (False,True) if rep==0 else (True,False):
                    start,proc=time.perf_counter(),time.process_time();res=run(lazy)
                    times[int(lazy)].append(time.perf_counter()-start);cpu[int(lazy)].append(time.process_time()-proc)
                    if ref is None:ref=res
                    else:
                        for o,n in zip(ref,res):
                            np.testing.assert_array_equal(o[0],n[0]);np.testing.assert_array_equal(o[1],n[1])
                            assert o[2:]==n[2:],(o[2:],n[2:])
            row=dict(Ns=t.g.Ns,Nf=t.nf,seed=c['seed'],samples=a.samples,threads=a.threads,micro=a.micro,balanced=balprob,
                theta_sha=hashlib.sha256(theta.tobytes()).hexdigest(),endpoint_sha=hashlib.sha256(np.stack([x[1] for x in ref]).tobytes()).hexdigest(),
                identical_draws=True,times=times,cpu=cpu,acceptance=sum(x[2] for x in ref)/(a.chains*steps),
                speedup=float(np.median(times[0])/np.median(times[1])),cpu_speedup=float(np.median(cpu[0])/np.median(cpu[1])))
            rows.append(row);print(json.dumps(row),flush=True);a.output.write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
