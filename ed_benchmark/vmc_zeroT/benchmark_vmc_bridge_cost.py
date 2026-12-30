#!/usr/bin/env python3
"""Matched frozen pool wall cost: independent versus bridge cross evaluation."""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from remeasure_vmc_pair_bridge import state,draw,prepare_state,eval_prepared,eval_state,jackknife_pair

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--index-a',type=int,default=0)
    p.add_argument('--index-b',type=int,default=1);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=512);p.add_argument('--chains',type=int,default=32)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--micro',type=int,default=124)
    p.add_argument('--burn',type=int,default=64);p.add_argument('--raw-burn',type=int,default=32)
    p.add_argument('--thin',type=int,default=2);p.add_argument('--repeats',type=int,default=2)
    a=p.parse_args()
    if min(a.samples,a.chains,a.threads,a.repeats)<1 or a.samples%a.chains:p.error('Invalid sample frames')
    cs=json.loads(a.plan.read_text())['candidates']
    s0=state(cs[a.index_a],a.threads);s1=state(cs[a.index_b],a.threads)
    assert s0[0]['model']==s1[0]['model']
    o=SimpleNamespace(**dict(vars(a),global_probability=.01,pf_balanced_probability=.4,correction_span=1))
    start=time.perf_counter();x0=draw(s0,o,2026);x1=draw(s1,o,2027);sampling=time.perf_counter()-start
    x=np.concatenate([x0,x1]);n=a.samples;Ns=s0[0]['model']['Ns']
    for st,xx in ((s0,x0[:8]),(s1,x1[:8])):eval_state(st,xx)
    records=[]
    for repeat in range(a.repeats):
        out={}
        for mode in (('native','bridge') if repeat%2==0 else ('bridge','native')):
            st,cpu=time.perf_counter(),time.process_time()
            if mode=='native':
                _,e0,_=eval_state(s0,x0);_,e1,_=eval_state(s1,x1)
            else:
                l0,f0,_=eval_state(s0,x);l1,f1,_=eval_state(s1,x)
                e0,e1=f0[:n],f1[n:]
            elapsed=time.perf_counter()-st
            rec=dict(mode=mode,repeat=repeat,Ns=Ns,samples_per_state=n,threads=a.threads,
                sampling_seconds=sampling,evaluation_seconds=elapsed,cpu_seconds=time.process_time()-cpu,
                total_with_same_sampling=sampling+elapsed)
            out[mode]=(e0,e1,rec)
            records.append(rec);print(json.dumps(rec),flush=True)
        for i in (0,1):np.testing.assert_allclose(out['native'][i],out['bridge'][i],atol=1e-10,rtol=1e-11)
        x=records[-2];y=records[-1]
        native=out['native'][2];bridge=out['bridge'][2]
        summary=dict(repeat=repeat,energy_arrays_match=True,evaluation_cost_factor=bridge['evaluation_seconds']/native['evaluation_seconds'],
                total_cost_factor=bridge['total_with_same_sampling']/native['total_with_same_sampling'])
        records.append(summary);print(json.dumps(summary),flush=True)
        x=np.concatenate([x0,x1]) # full fixed raw pool for subsequent replay
    # Same pool also gives the bridge covariance estimate.
    b=jackknife_pair(l1-l0,f0/Ns,f1/Ns,n,a.chains)
    records.append(dict(bridge=b));a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
