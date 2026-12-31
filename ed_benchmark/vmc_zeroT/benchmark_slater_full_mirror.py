import argparse,json,time
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare,read
from slater_projected import SlaterSampler,image_logs
from fullpf_kernels import parameters
from unrestricted_observables import OrderAccumulator
from fullpf_projected_correlations import plans
import slater_correlations_native as base
from fullpf_symmetry import projectors
from slater_periodic_chart import Chart
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--samples',type=int,default=64);p.add_argument('--threads',type=int,default=1);p.add_argument('--repeats',type=int,default=3);p.add_argument('--output',type=Path,required=True);p.add_argument('--momentum');p.add_argument('--point');p.add_argument('--full-orders',action='store_true');a=p.parse_args()
rep=read(a.source/'summary.json');c=source(dict(run_dir=str(a.source),V=rep['V'],E_per_site=rep['E_per_site']))
t,u,sec,physical=prepare(c,a.threads);V=c['model']['V'];cfg=read(a.source/'config.json')
if a.momentum:
 sec=projectors(t.g,a.momentum,a.point)
 if c['restricted_chart']:sec=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts']).quotient(sec)
x,ll,_=SlaterSampler(t,sec,503,8,124,raw_burn=32).draw(u,a.samples,32,2)
unique,first,count=np.unique(x,axis=0,return_index=True,return_counts=True);logs=ll[first];weights=count/len(x)
prep=t.prepare(u);s=parameters(prep);acc=OrderAccumulator(t,weights)
sites,op,anchors,perms=plans(t,acc,sec.q is not None,None);edges=np.asarray([(e.i,e.j) for e in t.g.edges],np.int64) if a.full_orders else np.empty((0,2),np.int64)
args=(s,unique,logs,sec.inverse,sec.coeff,sec.real,prep.jconstant,sites,op,anchors,edges,weights,not a.full_orders,getattr(sec,'gauge_mask',None))
ee=[base._corr(*args,mirror) for mirror in (False,True)]
errors=[]
for z,y in zip(*ee):
 err=float(np.max(abs(z-y))) if z.size else 0.;errors.append(err);np.testing.assert_allclose(z,y,rtol=1e-8,atol=1e-8)
w=[[],[]];cpu=[[],[]]
for i in range(a.repeats):
 for j in (range(2) if i%2==0 else (1,0)):
  st,c0=time.perf_counter(),time.process_time();base._corr(*args,bool(j));w[j].append(time.perf_counter()-st);cpu[j].append(time.process_time()-c0)
d=dict(Ns=t.g.Ns,Nf=t.nf,images=len(sec.coeff),samples=a.samples,unique=len(unique),anchors=len(anchors),mode='full orders' if a.full_orders else 'LC only',errors=errors,
 wall=w,cpu=cpu,wall_speedup=float(np.median(w[0])/np.median(w[1])),cpu_speedup=float(np.median(cpu[0])/np.median(cpu[1])))
a.output.write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d),flush=True)
