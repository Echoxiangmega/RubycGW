#!/usr/bin/env python3
"""Same mature determinant, same physical sector/sampling budget, one production SR step.

Slater and Pfaffian tangent dimensions and SR tolerances differ; this is
a cost and initial-state equivalence benchmark, not the same optimizer
direction or a finite-step variational ranking.
"""
import argparse,json,time,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import run_slater_symmetry_vscan as d
import run_fullpf_vap as vap
from remeasure_vmc_competitors import source,prepare,read
from slater_correlations import embedded
from slater_periodic_chart import Chart
from slater_projected import SlaterSampler,screen
from fullpf_periodic_projection import periodic_trial,restrict,quotient
from fullpf_sector_search import enumerate_sectors,select_shortlist
from fullpf_symmetry import projectors

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=('raw','projected'),default='projected')
    p.add_argument('--full',action='store_true')
    p.add_argument('--momentum');p.add_argument('--point')
    p.add_argument('--gauge-sectors',action='store_true');p.add_argument('--control-subset-samples',type=int,default=0)
    for k,v in dict(samples=8192,chains=32,threads=3,micro=124,burn=6,screen_samples=1024,seed=2026).items():p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    a=p.parse_args()
    if any(n%a.chains for n in (a.samples,a.screen_samples)):p.error('Incomplete sample frames')
    if a.control_subset_samples and not (4*a.chains<=a.control_subset_samples<a.samples and a.control_subset_samples%a.chains==0):p.error('Invalid control subset')
    rep=read(a.source/'summary.json');cfg=read(a.source/'config.json')
    c=source(dict(run_dir=str(a.source),V=rep['V'],E_per_site=rep['E_per_site']))
    assert c['ansatz']=='slater' and c['projection'] is None
    t,u,raw,physical=prepare(c,a.threads);V=c['model']['V']
    pf,phi=embedded(t,u);pf.pf_threads=a.threads
    chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']) if c['restricted_chart'] and not a.full else None
    cs=None;tp=phi
    if chart is not None:
        cs=periodic_trial(pf,dict(cfg,ansatz='pfaffian',trial_kind='fullpf_only'))
        try:tp=restrict(pf,cs,phi)
        except ValueError:
            # Different chart sizes not a matched-restriction comparison.
            raise ValueError('Determinant embedding not in invariant Pf chart; run --full')
    if a.mode=='projected':
        if bool(a.momentum)!=bool(a.point):p.error('Specify both --momentum and --point to bypass screen')
        if a.momentum:physical=projectors(t.g,a.momentum,a.point)
        else:
            rows=screen(t,u,enumerate_sectors(t.g,a.gauge_sectors,t.nf),V,a.screen_samples,SlaterSampler(t,raw,311,a.chains,55),8,1,chart)
            choice=select_shortlist(rows['sectors'],1)[0]
            physical=projectors(t.g,choice['momentum'],choice['point'])
    else:physical=projectors(t.g,'off','none')
    ss=physical if chart is None else chart.quotient(physical);ps=physical if cs is None else quotient(cs,physical)
    st=u if chart is None else chart.restrict(u)
    # Common initial nonnode configurations for the two equivalent amplitudes.
    init=SlaterSampler(t,ss,a.seed+333,a.chains,a.micro).draw(u,a.chains,4,1)[0]
    o=d.parser().parse_args(['--chains',str(a.chains),'--threads',str(a.threads),'--sr-blas-threads',str(a.threads),
         '--micro',str(a.micro),'--raw-burn','0','--balanced-probability','0'])
    opts=SimpleNamespace(seed=a.seed,chains=a.chains,micro=a.micro,samples=a.samples,batch=64,max_mib=8192,
        probes=0,full_from=0,thin=1,burn=a.burn,global_probability=.01,balanced_probability=0.,raw_burn=0,
        correction_span=1,sr_blas_threads=a.threads,sr_scratch_dir=None,shift=.05,lr=.01,max_norm=.25,radius=.1,
        max_backtracks=5,min_ess=.6,control='energy',cg_tol=1e-6,cg_maxiter=100,dual_rows=2048,sr_precondition_rank=64,
        global_filter=False,local_filter=False)
    o.control_subset_samples=a.control_subset_samples;opts.control_subset_samples=a.control_subset_samples
    # Warm both methods before timing. Preserve the same sampling RNG seed.
    c0=d.chain(t,ss,o,a.seed+777,0);d.step(t,st.copy(),c0,V,o,2*a.chains,o.lr,o.shift,1,chart)
    wo=SimpleNamespace(**dict(vars(opts),samples=2*a.chains))
    vap.step(pf,tp.copy(),vap.sampler(pf,ps,wo,777),V,wo,1,1,restriction=cs)
    records=[];ends=[]
    for kind in ('slater','pfaffian'):
        if kind=='slater':
            ch=d.chain(t,ss,o,a.seed,0);ch.occ=init.copy();start,cpu=time.perf_counter(),time.process_time()
            _,row=d.step(t,st.copy(),ch,V,o,a.samples,o.lr,o.shift,a.burn,chart)
            params=len(st);images=len(ss.coeff)
        else:
            ch=vap.sampler(pf,ps,opts,0)
            # Use identical NumPy RNG initial state as determinant chain.
            ch.rng=np.random.default_rng(a.seed);ch.occ=init.copy();start,cpu=time.perf_counter(),time.process_time()
            _,row=vap.step(pf,tp.copy(),ch,V,opts,a.burn,1,restriction=cs)
            params=len(tp);images=len(ps.coeff)
        row.update(ansatz=kind,Ns=t.g.Ns,Nf=t.nf,seed=c['seed'],source=str(a.source),
            physical_projection=physical.description(),mode=a.mode,full=a.full,parameters=params,images=images,
            threads=a.threads,micro=a.micro,subset_control_samples=a.control_subset_samples,wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
            endpoint_sha256=hashlib.sha256(ch.occ.tobytes()).hexdigest())
        records.append(row);ends.append(ch.occ.copy());print(json.dumps(row,default=lambda v:v.item()),flush=True)
    same=np.array_equal(ends[0],ends[1]);summary=dict(endpoint_exact=bool(same),
          endpoint_equal_fraction=float(np.mean(np.all(ends[0]==ends[1],axis=1))),
          initial_energy_difference=records[1]['E_per_site']-records[0]['E_per_site'],
          PF_over_Slater_step_cost=records[1]['wall_seconds']/records[0]['wall_seconds'])
    if same:np.testing.assert_allclose(records[0]['E_per_site'],records[1]['E_per_site'],atol=1e-10)
    records.append(summary);print(json.dumps(summary),flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(records,indent=2,default=lambda v:v.item())+'\n')
if __name__=='__main__':main()
