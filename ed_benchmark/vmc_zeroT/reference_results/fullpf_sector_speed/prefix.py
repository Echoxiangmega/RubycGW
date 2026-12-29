"""Recompute shortlist choices on nested frames of one exact screen."""
import argparse
import json
from pathlib import Path

import numpy as np
import fullpf_sector_search as search
import run_fullpf_sector_search as run
from run_fullpf_vap import read_start


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path)
    parser.add_argument('screen',type=Path)
    a=parser.parse_args()
    ref=json.loads(a.screen.read_text())
    t,theta,cfg,sha=read_start(a.raw,3)
    ident=ref['identity']
    options=dict(ident,**ref['context']['sampling'],batch=64)
    rows=ident['rows']
    assert ident['raw_sha']==sha
    original=search.chain_estimate
    frames=[]
    def estimate(w,h,c):
        frames.append((w.copy(),h.copy()))
        return original(w,h,c)
    search.chain_estimate=estimate
    try:
        data=search.overlap_screen(t,theta,cfg,rows,options,ident['samples'],run.seed_for(sha,'sector-screen'))
    finally:
        search.chain_estimate=original
    np.testing.assert_allclose([r['weight'] for r in data['sectors']],[r['weight'] for r in ref['sectors']],rtol=1e-10,atol=1e-12)
    for n in (512,1024,2048,4096,8192):
        if n>ident['samples']:break
        it=iter(frames)
        cut=[]
        for r in data['sectors']:
            item=r.copy()
            if item['status']!='zero_by_supercell':
                w,h=next(it)
                item.update(original(w[:n],h[:n],ident['chains']))
            cut.append(item)
        short=search.select_shortlist(cut,2)
        print(n,[(r['id'],r['weight'],r['weight_error'],r['pav_E_per_site'],r['pav_E_per_site_error']) for r in short],flush=True)

if __name__=='__main__':main()
