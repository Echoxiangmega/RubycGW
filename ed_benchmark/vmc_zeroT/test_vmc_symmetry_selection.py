"""No complex/raw state is silently labeled fully TR-restored."""
import json,tempfile
from pathlib import Path
from vmc_symmetry_selection import full_symmetry_selection,completed_selection

def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        def row(name,E,q,point,tr):
            p=root/name;p.mkdir();(p/'config.json').write_text(json.dumps(dict(projection=dict(q=q,point=point,time_reversal=tr))))
            return dict(state=str(p),E_per_site=E)
        s=dict(q=[0.,.5],point='sg_A1',real_sector=True)
        c=row('complex',-1.,s['q'],s['point'],False);a=row('real0',-.9,s['q'],s['point'],True);b=row('real1',-.95,s['q'],s['point'],True)
        wrong=row('wrong',-2.,s['q'],'sg_B1',True);wrongq=row('wrongq',-3.,[0.,0.],s['point'],True)
        r,tag=full_symmetry_selection(s,[c,a,b,wrong,wrongq]);assert r==b and tag=='real_TR'
        assert full_symmetry_selection(s,[c])[0] is None
        k=dict(q=[1/3,1/3],point='lg_A1',real_sector=False);c2=row('complex_k',-.8,k['q'],k['point'],False)
        assert full_symmetry_selection(k,[c2])==(c2,'complex_TR_pair')
        assert completed_selection(dict(complete=True,spec=dict(sector=s),results=[c,a,b]))==(b,'real_TR')
        assert completed_selection(dict(complete=False,spec=dict(sector=s),results=[c,a,b]))[0] is None
    print('PASS real TR strict winner, distinct TR partner, legacy completed sectors and wrong q/irrep rejection')
if __name__=='__main__':main()
