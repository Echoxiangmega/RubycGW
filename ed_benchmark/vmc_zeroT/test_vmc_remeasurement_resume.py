import json
from types import SimpleNamespace
from plan_vmc_remeasurement_resume import select,compact
def test():
 a=SimpleNamespace(separate_ansatz=False,z=4.,alpha=.01,margin=0.,keep_per_group=1,sector_winners=False,protect_seed=['lc_opposite','ps_co_even'])
 def row(i,e,seed='',ready=True,complete=False,V=4,point='lg_A1'):
  return dict(index=i,ansatz='slater',seed=seed,Ns=144,Nf=44,t=1,t1=-.5,t2=.5,V=V,projection=json.dumps(dict(q=[0,.5],point=point)),energy=e,se=.0001,reliable=ready,complete=complete)
 rr=[row(0,-.351,complete=True),row(1,-.3509),row(2,-.34),row(3,-.34,'lc_opposite'),row(4,-.33,V=3.9)]
 out=select(rr,a);assert [r['index'] for r in out if r['resume']]==[1,3,4]
 out=select([row(0,-.35),row(1,-.32),row(2,None,ready=False)],a);assert all(r['retain'] for r in out)
 a.sector_winners=True
 out=select([row(0,-.35),row(1,-.32,point='lg_A2'),row(2,-.32)],a);assert [r['index'] for r in out if r['retain']]==[0,1]
 assert compact([0,1,2,4,6,7])=='0-2,4,6-7'
 print('PASS missing/unreliable group blocks pruning; protected seeds, sector and V scope; compact resume indices')
if __name__=='__main__':test()
