#!/usr/bin/env python3
"""Collect independent cross-V continued states; keep source V/physical Q."""
import argparse,json
from pathlib import Path
import run_unrestricted_vmc as r
from remeasure_vmc_competitors import source,read

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    a=p.parse_args();rows=[]
    for f in sorted(a.root.glob('**/result.json')):
        x=read(f)
        if not {'source_V','target_V','run_dir','projection','source_parameter_sha256'}.issubset(x):continue
        state=read(Path(x['run_dir'])/'summary.json')
        c=source(dict(run_dir=x['run_dir'],V=x['target_V'],E_per_site=x['E_per_site'],
                       parameter_sha256=x['final_parameter_sha256']))
        if c['projection']!=x['projection']:raise ValueError('Saved continuation projector differs')
        rows.append(dict(**c['model'],seed=c['seed'],ansatz=c['ansatz'],source_V=x['source_V'],
              level='cross_V_continuation',run_dir=x['run_dir'],source_run=x['source_run'],
              projection=json.dumps(x['projection']),parameter_sha256=x['final_parameter_sha256'],
              E_per_site=x['E_per_site'],chain_error_per_site=x['chain_error_per_site'],
              E_per_site_error=x['chain_error_per_site'],initial_target_E_per_site=x.get('initial_target_E_per_site'),
              delta_E_per_site=x.get('delta_E_per_site'),delta_E_combined_error=x.get('delta_E_combined_error'),
              competition_LC_opposite_intertriangle_qmax=x.get('competition_LC_opposite_intertriangle_qmax'),
              competition_CO_full_intertriangle_qmax=x.get('competition_CO_full_intertriangle_qmax'),
              competition_CDW_full_intertriangle_qmax=state.get('competition_CDW_full_intertriangle_qmax'),
              competition_LC_opposite_intertriangle_qmax_error=state.get('competition_LC_opposite_intertriangle_qmax_error'),
              competition_CO_full_intertriangle_qmax_error=state.get('competition_CO_full_intertriangle_qmax_error')))
    if rows:r.write_csv(a.root/'continuation_scan.csv',sorted(rows,key=lambda x:(x['V'],x['E_per_site'])))
    print(f'{len(rows)} verified continued states; compare to independent raw route, not a complete sector search')
if __name__=='__main__':main()
