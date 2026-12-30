"""Read-only import of completed old Slater72 raw checkpoints."""
from pathlib import Path
import json,hashlib
import numpy as np
import run_unrestricted_vmc as runner
from slater_periodic_chart import Chart

def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()

def load_legacy(full,cfg,root,chart_mode):
    root=Path(root).resolve()
    if root.is_file():root=root.parent
    candidates=[root] if (root/'config.json').is_file() else [p.parent for p in root.rglob('final_params.npz')]
    match=[]
    for p in candidates:
        if not (p/'config.json').exists() or not (p/'summary.json').exists():continue
        old=json.loads((p/'config.json').read_text())
        if old.get('trial_kind')=='slater72' and old.get('ansatz')=='slater' and old.get('seed')==cfg['seed'] and abs(old.get('V',1e9)-cfg['V'])<1e-10:
            match.append((p,old))
    if len(match)!=1:raise ValueError(f'Need one completed legacy Slater72 source for {cfg["seed"]}, V={cfg["V"]}; found {len(match)} under {root}')
    p,old=match[0];summary=json.loads((p/'summary.json').read_text())
    if summary.get('steps_completed',-1)<old['steps']:raise ValueError('Legacy checkpoint incomplete')
    for k in ('t','t1','t2','V','backflow','jastrow_shells'):
        if old.get(k)!=cfg.get(k):raise ValueError(f'Legacy physical setting mismatch: {k}')
    g,nf=runner.geometry(old)
    if nf!=full.nf or not np.array_equal(g.M,full.g.M) or not np.array_equal(g.reps,full.g.reps) or not np.allclose(g.positions,full.g.positions):
        raise ValueError('Legacy geometry/site indexing or filling mismatch')
    source=runner.make_trial(g,nf,old)
    theta=np.load(p/'final_params.npz',allow_pickle=False)['theta']
    if digest(theta)!=summary['final_parameter_sha256'] or theta.shape!=(source.nparam,):
        raise ValueError('Legacy final checkpoint hash/layout mismatch')
    if not np.array_equal(source.jmats,full.jmats) or not np.array_equal(source.bmats,full.bmats):
        raise ValueError('Legacy correlator channel mismatch')
    q,v,eta=source.unpack(theta)
    u=full.pack(q,v,eta)
    chart=None
    if chart_mode=='bloch72':
        chart=Chart(full,cfg['L1'],cfg['L2'],old['slater_occupations']);u=chart.pack(q,v,eta)
    # Original old random seeds fixed only supercell momenta, not physical
    # q/irrep target. Do not attach a new, unrelated target label.
    provenance=dict(legacy_source=str(p),legacy_source_sha256=digest(theta),
                    legacy_occupations=old['slater_occupations'],legacy_steps=summary['steps_completed'])
    return chart,u,p,provenance
