from compare_vmc_ansatz_promotions import compare,needs_real_tr
import run_unrestricted_vmc
from geometry import make_ring3_supercell
def test():
 model=('fullpf72',2,1,144,44,1.,-.5,.5,4.,'bond',4)
 def c(name,ans,E,sec=((0.,.5),'sg_A1'),group=model,lc=.4,co=.02,embedding=None):
    return dict(run_dir=name,ansatz=ans,prior_E_per_site=E,prior_error_per_site=.0001,seed=name,parameter_sha256=name,
                geometry=group[:3],group=group,sector=sec,self_conjugate=True,LC=lc,CO=co,exact_embedding_source_hash=embedding)
 rr=[c('s','slater',-.35),c('p','pfaffian',-.349),c('p-other','pfaffian',-.36,sec=((0.,0.),'lg_A1')),
     c('s-other','slater',-.355,sec=((0.,0.),'lg_A2')),c('other-model','pfaffian',-.9,group=('fullpf72',1,2)+model[3:])]
 rows,plan=compare(rr,3.,.002,.8,True)
 assert any(r['slater_state']=='s' and r['status']=='pf_observed_higher' for r in rows)
 assert any(r['slater_state']=='s-other' and r['status']=='pf_sector_missing' for r in rows)
 assert len(plan)==1 and plan[0]['run_dir']=='s-other'
 rows,plan=compare([c('s','slater',-.35),c('p','pfaffian',-.35,embedding='s')],3.,.002,.8,False)
 assert rows[0]['status']=='exact_embedded_same_wavefunction' and rows[0]['combined_SE'] is None
 odd=('fullpf72',2,1,144,43,1.,-.5,.5,4.,'bond',4)
 rows,plan=compare([c('s-odd','slater',-.35,group=odd)],3.,.002,.8,True)
 assert not plan and not rows[0]['promotion_eligible_even_Nf']
 g=make_ring3_supercell(1,1,1.,-.5,.5)
 assert needs_real_tr(g,2,dict(q=[0.,0.],point='c3'))
 assert not needs_real_tr(g,2,dict(q=[0.,0.],point='c3+'))
 print('PASS torus/sector, missing coverage, exact embedding, and complex little-group TR eligibility')
if __name__=='__main__':test()
