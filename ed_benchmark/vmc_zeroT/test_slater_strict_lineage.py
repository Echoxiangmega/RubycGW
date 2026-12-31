import json,tempfile
from pathlib import Path
from analyze_slater_symmetry_scan import strict_lineage
def test_actual_parent():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);rows=[]
        for name,level,parent in [('raw','raw',None),('complex','sector_vap','raw'),('real0','time_reversal','complex'),('real1','time_reversal','complex'),('release','release','real1')]:
            d=root/name;d.mkdir()
            (d/'config.json').write_text(json.dumps(dict(source_run=None if parent is None else str(root/parent))))
            rows.append(dict(run_dir=str(d),level=level,seed='LC',E_per_site=-.36 if name=='real0' else -.35))
        path,missing=strict_lineage(rows,rows[-1])
        assert [Path(r['run_dir']).name for r in path]==['raw','complex','real1','release'] and not missing
        path,missing=strict_lineage(rows,rows[1])
        assert [Path(r['run_dir']).name for r in path]==['raw','complex'] and not missing
        path,missing=strict_lineage([r for r in rows if Path(r['run_dir']).name!='real1'],rows[-1])
        assert [Path(r['run_dir']).name for r in path]==['release'] and missing
    print('PASS actual strict winner parent lineage, no substitute lower-energy sibling')
if __name__=='__main__':test_actual_parent()
