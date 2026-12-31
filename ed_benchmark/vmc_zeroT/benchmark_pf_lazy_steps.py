"""Matched production VAP steps before/after deferred proposal contractions."""
import argparse,json,time,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from remeasure_vmc_competitors import source,prepare
from fullpf_symmetry import projectors
from run_fullpf_vap import step,sampler
from fullpf_periodic_projection import periodic_trial,restrict,quotient

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sources',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=8192);p.add_argument('--chains',type=int,default=32)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--micro',type=int,default=124)
    p.add_argument('--modes',nargs='+',choices=['raw','projected'],default=['raw','projected'])
    p.add_argument('--repeats',type=int,default=1)
    a=p.parse_args();records=[]
    for src in a.sources:
        rep=json.loads((src/'summary.json').read_text());cfg=json.loads((src/'config.json').read_text())
        c=source(dict(run_dir=str(src),V=rep['V'],E_per_site=rep['E_per_site']))
        t,theta,sec,phys=prepare(c,a.threads);V=c['model']['V']
        chart=None
        if c['ansatz']=='slater':
            from slater_correlations import embedded
            t,theta=embedded(t,theta);t.pf_threads=a.threads
            physical=projectors(t.g,'K','lg_A1') if c['seed']=='lc_opposite' else projectors(t.g,'gamma','lg_A1')
            chart=periodic_trial(t,dict(cfg,ansatz='pfaffian',trial_kind='fullpf_only'))
            theta=restrict(t,chart,theta);sec=quotient(chart,physical)
            phys=physical.description()
        opts=SimpleNamespace(seed=2026,chains=a.chains,micro=a.micro,samples=a.samples,batch=64,max_mib=8192,
            probes=0,full_from=0,thin=1,burn=6,global_probability=.01,balanced_probability=.4,raw_burn=0,
            correction_span=1,sr_blas_threads=a.threads,sr_scratch_dir=None,shift=.05,lr=.01,max_norm=.25,radius=.1,
            max_backtracks=5,min_ess=.6,control='energy',cg_tol=1e-6,cg_maxiter=100,dual_rows=2048,sr_precondition_rank=64,
            global_filter=False,local_filter=False)
        for mode in a.modes:
            target=projectors(t.g,'off','none') if mode=='raw' else sec
            opts.balanced_probability=0. if mode=='raw' else .4
            warm=SimpleNamespace(**dict(vars(opts),samples=2*a.chains))
            for lazy in (False,True):
                t.pf_lazy_moves=lazy
                step(t,theta.copy(),sampler(t,target,warm,3),V,warm,2,1,restriction=chart)
            reference=None
            for r in range(a.repeats):
                for lazy in (False,True) if r%2==0 else (True,False):
                    t.pf_lazy_moves=lazy;ch=sampler(t,target,opts,2)
                    start,cpu=time.perf_counter(),time.process_time()
                    u,row=step(t,theta.copy(),ch,V,opts,opts.burn,1,restriction=chart)
                    elapsed,pcpu=time.perf_counter()-start,time.process_time()-cpu
                    if reference is None:reference=(ch.occ.copy(),u.copy(),dict(row))
                    else:
                        np.testing.assert_array_equal(reference[0],ch.occ)
                        np.testing.assert_allclose(reference[1],u,rtol=1.e-9,atol=1.e-10)
                        np.testing.assert_allclose(reference[2]['E_per_site'],row['E_per_site'],rtol=1.e-10,atol=1.e-11)
                    row.update(Ns=t.g.Ns,Nf=t.nf,seed=c['seed'],images=len(target.coeff),mode=mode,lazy=lazy,
                               samples=a.samples,threads=a.threads,micro=a.micro,wall_seconds=elapsed,cpu_seconds=pcpu,
                               endpoint_sha=hashlib.sha256(ch.occ.tobytes()).hexdigest(),
                               theta_max_delta=float(np.max(abs(reference[1]-u))))
                    records.append(row);print(json.dumps(row,default=lambda v:v.item()),flush=True)
                    a.output.write_text(json.dumps(records,indent=2,default=lambda v:v.item())+'\n')
if __name__=='__main__':main()
