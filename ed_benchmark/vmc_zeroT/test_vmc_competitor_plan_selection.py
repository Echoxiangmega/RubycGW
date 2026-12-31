"""Remeasurement selection must retain close and competing actual order states."""
from remeasure_vmc_competitors import select_candidate_rows,model_group,row_energy_error
LC='competition_LC_opposite_intertriangle_qmax'
CO='competition_CO_full_intertriangle_qmax'
def row(name,e,seed,sec,lc,co,error=None):
    return dict(run_dir=name,E_per_site=e,seed=seed,sector_id=sec,level='sector_vap',
                **{LC:lc,CO:co,'chain_error_per_site':error})
def test_selector():
    rows=[
       row('best',-.35,'random0','s0',.03,.03,.0001),
       row('close',-.34992,'random1','s1',.04,.02,.0001),
       row('LC_low',-.3497,'random2','s0',.8,.02,.00008),
       row('LC_strongest',-.348,'random2','s0',1.,.02,.0001),
       row('CO_low',-.3495,'random3','s2',.02,.75,.0001),
       row('CO_strongest',-.347,'random4','s2',.01,1.,.0001),
       row('sector_only',-.346,'random5','s3',.02,.02,None),
    ]
    picks={r['run_dir']:why for r,why in select_candidate_rows(rows,1,[],within_sigma=2,within_gap=.0001,order_window=.7,sector_winners=True)}
    assert 'within_combined_SE' in picks['close']
    assert 'lowest_high_LC' in picks['LC_low']
    assert 'lowest_high_CO' in picks['CO_low']
    assert 'strongest_CO' in picks['CO_strongest']
    assert 'lowest_observed_physical_sector' in picks['sector_only']
    # Existing selection defaults still collapse to lowest for each seed/sector.
    old={r['run_dir'] for r,_ in select_candidate_rows(rows,1,[])}
    assert 'LC_strongest' not in old and 'close' not in old
    x={'V':'4.0','Ns':'144','Nf':'44','t':'1.0','t1':'-0.5','t2':'0.5','backflow':'bond','jastrow_shells':'4'}
    y=dict(x,V='4',t='1',Ns='144.0')
    assert model_group(x,'slater')==model_group(y,'slater')
    assert row_energy_error({'chain_error_per_site':'','E_per_site_error':'0.0002'})==.0002
    paired=[dict(row('parent',-.349,'lc','s0',.4,.02,.001),refinement_pair_id='pair0',refinement_role='frozen_parent'),
            dict(row('update',-.350,'lc','s0',.41,.02,.001),refinement_pair_id='pair0',refinement_role='refined')]
    chosen={r['run_dir']:why for r,why in select_candidate_rows(paired,1,[])}
    assert set(chosen)=={'parent','update'}
    assert 'retained_refinement_pair_frozen_parent' in chosen['parent']
    print('PASS selected same-V refinements retain BOTH immutable candidates')
    print('PASS optional gap/combined SE/actual-order/physical-sector selectors and numeric model grouping')
if __name__=='__main__':test_selector()
