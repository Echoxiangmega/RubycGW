#!/usr/bin/env python3
"""Frozen projected-state chain-count/ESS diagnostic (not a phase test).

Only diagonal density/triangle-pair proxies are used; the LC two-current
observable has to be measured separately. Same determinant and mathematical
PF embedding, same number of samples and per-chain burn/sweep.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare,read
from slater_correlations import embedded
from slater_projected import SlaterSampler
from fullpf_projected_sampler import ProjectedSampler
from fullpf_stats import energy_diagnostics

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--chain-counts',type=int,nargs='+',default=[16,32,64,128])
    for k,v in dict(samples=4096,threads=1,micro=124,thin=1,burn=64,raw_burn=16,seed=27591).items():p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--ansatz',nargs='+',choices=['slater','pfaffian'],default=['slater','pfaffian'])
    a=p.parse_args()
    if any(a.samples%c or a.samples<4*c or c<4 for c in a.chain_counts):p.error('Complete chain frames required')
    rep=read(a.source/'summary.json');c=source(dict(run_dir=str(a.source),V=rep['V'],E_per_site=rep['E_per_site']))
    if c['ansatz']!='slater':p.error('Use a Slater source for matched exact embedding')
    t,u,sec,physical=prepare(c,a.threads);pf,phi=embedded(t,u);pf.pf_threads=a.threads
    model_by_ansatz={'slater':(t,u),'pfaffian':(pf,phi)}
    N=t.g.Ns;nc=N//6
    qs={'gamma':(0.,0.),'COmax':rep.get('competition_CO_full_intertriangle_q',[0.,0.]),'CDWmax':rep.get('competition_CDW_full_intertriangle_q',[0.,0.])}
    phase={k:np.exp(-2j*np.pi*np.asarray(t.g.reps)@np.asarray(q)) for k,q in qs.items()}
    def proxies(x):
        n=np.zeros((len(x),N),float);np.put_along_axis(n,x,1.,axis=1)
        n=n.reshape(len(x),nc,2,3);cnt=n.sum(-1)
        tx=(2*n[:,:,:,0]-n[:,:,:,1]-n[:,:,:,2])/np.sqrt(6)
        ty=(n[:,:,:,1]-n[:,:,:,2])/np.sqrt(2);ty[:,:,1]*=-1
        out={'pairs_per_triangle':(cnt*(cnt-1)).sum((1,2))/(4*nc)}
        for k,ph in phase.items():
            for sign,label in [(1,'even'),(-1,'odd')]:
                X=(tx[:,:,0]+sign*tx[:,:,1])@ph
                Y=(ty[:,:,0]+sign*ty[:,:,1])@ph
                out[f'CO_{label}_{k}']=(abs(X)**2+abs(Y)**2)/nc**2
            out[f'CDW_odd_{k}']=abs((cnt[:,:,0]-cnt[:,:,1])@ph)**2/nc**2
        return out
    rows=[]
    for ans in a.ansatz:
        m,v=model_by_ansatz[ans]
        # Warm all call signatures before timing.
        for count in a.chain_counts:
            def chain(seed):
                if ans=='slater':return SlaterSampler(m,sec,seed,count,a.micro,.01,1,a.raw_burn)
                m.global_probability=.01;m.balanced_probability=.4
                return ProjectedSampler(m,sec,seed,count,a.micro,False,.01,.4,a.raw_burn,1)
            chain(a.seed-1).draw(v,count,1,1)
            st,tc=time.perf_counter(),time.process_time();x,logs,stats=chain(a.seed).draw(v,a.samples,a.burn,a.thin)
            sec_wall,sec_cpu=time.perf_counter()-st,time.process_time()-tc
            result=dict(ansatz=ans,Ns=N,Nf=t.nf,seed=c['seed'],source=str(a.source),projection=physical,images=len(sec.coeff),chains=count,
                        samples=a.samples,micro=a.micro,thin=a.thin,burn=a.burn,raw_burn=a.raw_burn,sampling_wall=sec_wall,sampling_cpu=sec_cpu,
                        unique_fraction=float(len(np.unique(x,axis=0))/len(x)),sampler=stats,diagonal_proxies={})
            for k,z in proxies(x).items():
                stat=energy_diagnostics(z,count);ess=stat.get('energy_ess_estimate')
                result['diagonal_proxies'][k]=dict(value=float(z.mean()),ess=ess,rhat=stat.get('energy_split_rhat'),
                     ess_per_sampling_second=None if ess is None else float(ess/sec_wall),chain_error=stat.get('energy_chain_error'))
            rows.append(result);print(json.dumps(result),flush=True);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
