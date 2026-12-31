import numpy as np
from fullpf_sector_search import enumerate_sectors,select_explicit_sectors,conjugate_sector_pairs
import run_unrestricted_vmc
from geometry import make_ring3_supercell
def test():
 g=make_ring3_supercell(1,1,1.,-.5,.5);g._vmc_particle_number=2
 for gauge in (False,True):
    rows=enumerate_sectors(g,gauge,2);partners=conjugate_sector_pairs(rows)
    for r in rows:
        picked=select_explicit_sectors(rows,[r['id'],f"{r['momentum']}:{r['point']}"])
        assert len(picked)==1 and picked[0]['id']==r['id'] and picked[0]['tr_partner']==partners[r['id']]
        assert picked[0]['selection_reason']=='explicit_coverage_fill'
    try:select_explicit_sectors(rows,['not-a-sector'])
    except ValueError:pass
    else:raise AssertionError('Unrecognized label silently accepted')
    print('PASS every physical label exact and TR partner',gauge,len(rows))
if __name__=='__main__':test()
