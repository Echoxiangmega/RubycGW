"""Coverage summary must not turn missing/pending into optimized labels."""
from vmc_sector_coverage_summary import summarize

def row(seed,point,status,scheduled=False,**kw):
    return dict(V=4.,Ns=144,Nf=44,t1=-.5,t2=.5,ansatz='slater',projector_family='signed',
                momentum='0,1/2',point=point,seed=seed,raw=f'raw_{seed}',optimization_status=status,scheduled=scheduled,**kw)

def test_summary():
    rows=[
      row('s0','sg_A1','complete',True,full_symmetry_status='real_TR',best_full_symmetry_E_per_site=-.35,best_full_symmetry_state='a',weight=.3),
      row('s0','sg_B1','not_selected',weight=.5,pav_E_per_site=-.349),
      row('s1','sg_A1','not_selected',weight=.2),
      row('s1','sg_B1','pending',True,weight=.4),
      row('s2','sg_A2','TR_equivalent_not_independently_optimized',False,best_E_per_site=-.351,best_state='tr',weight=.1),
      dict(row('s3','sg_B1','complete',True,full_symmetry_status='real_TR',best_full_symmetry_E_per_site=-.22,best_full_symmetry_state='other'),Nf=46),
      dict(row('s4','sg_B1','complete',True,full_symmetry_status='real_TR',best_full_symmetry_E_per_site=-.33,best_full_symmetry_state='ordinary'),projector_family='ordinary'),
    ]
    a,b=summarize(rows)
    signed=[r for r in a if r['Nf']==44 and r['projector_family']=='signed']
    assert len(signed)==3
    out={r['point']:r for r in signed}
    assert out['sg_A1']['strict_covered'] and out['sg_A1']['independently_optimized']==1
    assert out['sg_A2']['strict_covered'] and out['sg_A2']['exact_TR_partners']==1 and out['sg_A2']['independently_optimized']==0
    assert out['sg_B1']['status']=='pending' and not out['sg_B1']['strict_covered'] and out['sg_B1']['strongest_raw_seed']=='s0'
    r=next(r for r in b if r['Nf']==44 and r['projector_family']=='signed')
    assert r['screened_physical_labels']==3 and r['strict_covered_labels']==2 and r['missing_strict_labels']==1
    assert len(b)==3
    print('PASS distinct model/projector families, strict/TR partner, pending and missing sector labels')
if __name__=='__main__':test_summary()
