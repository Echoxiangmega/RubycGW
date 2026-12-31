from pathlib import Path
from tempfile import TemporaryDirectory
import csv,json
from report_vmc_runtime import trace_steps,summarize_stage,aggregate_seed_v
def run_test():
    with TemporaryDirectory() as tmp:
        p=Path(tmp);trace=p/'trace.csv'
        with trace.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['step','stage','samples','control','total_seconds']);w.writeheader()
            w.writerows([dict(step=i,stage='early',samples=1024,control='energy',total_seconds=2+i) for i in (1,2)])
        c=dict(steps=8,ansatz='slater',level='raw',raw_schedule=dict(phase_names=['early','middle','late'],phase_samples=[1024,1024,8192],phase_switches=[3,5]))
        rows=trace_steps(trace);r,_=summarize_stage(p,c,rows,10)
        assert r['done_steps']==2 and r['remaining_steps']==6
        assert r['unknown_remaining_steps']==3 and r['estimated_known_remaining_s']==10.5 and r['estimated_remaining_s'] is None
        # Already initialized projected stage uses its actual rate.
        r,_=summarize_stage(p,dict(steps=5,ansatz='pfaffian',projection={'q':[0,.5],'point':'lg_A1'}),rows,10)
        assert r['estimated_remaining_s']==10.5 and r['unknown_remaining_steps']==0
        total=aggregate_seed_v([r,dict(r,run_dir='other')])[0]
        assert total['initialized_stages']==2 and total['sum_training_seconds']==14. and total['sum_estimated_remaining_training_seconds']==21.
        total2=aggregate_seed_v([r,dict(r,run_dir='other',estimated_remaining_s=None,unknown_remaining_steps=1)])[0]
        assert total2['sum_estimated_remaining_training_seconds'] is None
        with trace.open('a') as f:f.write('4,early,1024,energy,2\n')
        assert trace_steps(trace)==[]
    print('PASS same-budget remaining estimate, unseen phases and noncontiguous live trace')
if __name__=='__main__':run_test()
