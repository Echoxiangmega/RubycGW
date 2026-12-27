"""Screen momentum and ordinary C3v weights in a raw unrestricted checkpoint.

Every sample uses all orbit amplitudes once. Conditioning on the orbit
makes the individual probabilities nonnegative and bounded even for a
small sector. --energy adds shared raw local energies and exact node terms.
"""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import run_unrestricted_vmc as runner
from run_fullpf_vap import read_start
from fullpf_symmetry import projectors
from fullpf_projected_sampler import image_logs


def plan(g, point=True):
    # A1 lists all operations, including mirrors, in translation-major order.
    orbit = projectors(g,'gamma','A1' if point else 'none')
    nt = len(g.reps)
    ops = orbit.forward.reshape(nt,-1,g.Ns)
    translations = ops[:,0]
    zero = next(i for i,p in enumerate(translations) if np.array_equal(p,np.arange(g.Ns)))
    rotations = ops[zero]
    lookup = {tuple(p):i for i,p in enumerate(orbit.forward)}
    # F_p(q) = <x|U_p P_q|psi>. Rearrange T_R p into p T_R.
    order = np.array([[lookup[tuple(p[t])] for t in translations] for p in rotations])
    q = np.array(g.permitted_momenta())
    q = np.linalg.solve(g.M.T,np.rint(g.M.T@q.T)).T
    c = np.exp(2j*np.pi*(np.asarray(g.reps)@q.T))/nt
    little = np.ones(nt,bool)
    for p in rotations[1:]:
        pinv = np.argsort(p)
        idx = [lookup[tuple(p[t[pinv]])]//len(rotations) for t in translations]
        little &= np.max(abs(c[idx]-c),axis=0)<1.e-11
    return orbit,order,q,c,little


def orbit_weights(analysis,logs):
    orbit,order,q,c,little = analysis
    a = np.exp(logs-logs.real.max(axis=1,keepdims=True))
    a /= np.sqrt(np.mean(abs(a)**2,axis=1))[:,None]
    f = a[:,order]@c
    momenta = np.mean(abs(f)**2,axis=1)
    data = {}
    for i,k in enumerate(q):
        data[(i,'none')] = (momenta[:,i],None)
        if len(order)==6 and little[i]:
            sym = f[:,:3,i].mean(axis=1)
            ref = f[:,3:,i].mean(axis=1)
            for label,amp in (('A1',.5*(sym+ref)),('A2',.5*(sym-ref))):
                data[(i,label)] = abs(amp)**2,amp
            # Complement in the q subspace of the two one-dimensional irreps.
            data[(i,'E')] = (np.mean(abs(f[:,:,i] -
                np.stack([sym]*3+[ref]*3,axis=1))**2,axis=1),None)
    if not np.allclose(momenta.sum(axis=1),1.,rtol=0.,atol=1.e-10):
        raise FloatingPointError('Orbit probability sum failed')
    return data


def report(analysis,logs,chains,energy=None):
    q = analysis[2]
    rows = []
    for (i,point),(w,amp) in orbit_weights(analysis,logs).items():
        err = w.reshape(-1,chains).mean(axis=0).std(ddof=1)/np.sqrt(chains)
        row = dict(q1=q[i,0],q2=q[i,1],point=point,weight=w.mean(),chain_error=err)
        if amp is not None and np.allclose(2*q[i],np.rint(2*q[i]),rtol=0,atol=1.e-10):
            # Maximize ||Re(exp(i phase) P psi)||^2 over the global phase.
            b = np.mean(amp**2)
            row.update(tr_phase=-.5*np.angle(b),tr_weight_max=.5*(w.mean()+abs(b)))
        if energy is not None:
            from fullpf_sector_energy import ratio_report
            values,local,sites = energy
            row.update(ratio_report(w,values[i,point],local,chains,sites))
        rows.append(row)
    return sorted(rows,key=lambda a:-a['weight'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--initial',action='store_true')
    p.add_argument('--energy',action='store_true',help='Estimate all PAV energies with chain jackknife errors')
    p.add_argument('--point',action='store_true',help='Include C3v at compatible q')
    for name,value in (('samples',1024),('burn',96),('thin',2),('threads',1),
                       ('chains',16),('seed',704211)):
        p.add_argument('--'+name,type=int,default=value)
    a = p.parse_args(argv)
    if (a.chains < 2 or a.samples % a.chains or a.samples < a.chains
            or min(a.thin,a.threads)<1 or a.burn<0):
        p.error('Use complete frames, at least two chains and positive strides')
    t,theta,cfg,digest = read_start(a.run,a.threads,a.initial)
    analysis = plan(t.g,a.point)
    start = perf_counter()
    sampler = runner.Metropolis(t,theta,a.seed,a.chains)
    x,rate = sampler.draw(theta,a.samples,a.burn,a.thin)
    split = perf_counter()
    logs = image_logs(t.prepare(theta),analysis[0],x)
    energy = None
    if a.energy:
        from fullpf_sector_energy import orbit_action
        local = t.local_energies(x,theta,cfg['V'],32)
        energy = (orbit_action(t,theta,cfg['V'],analysis,x,logs,local),local,t.g.Ns)
    rows = report(analysis,logs,a.chains,energy)
    elapsed = perf_counter()-split
    for row in rows:
        row.update(Ns=t.g.Ns,Nf=t.nf,V=cfg['V'],samples=a.samples,chains=a.chains,
                   seed=a.seed,source_sha256=digest)
    runner.write_csv(a.output,rows)
    print(f"raw {split-start:.2f}s, acceptance {rate:.3g}, images + reduction {elapsed:.2f}s")
    for r in rows[:8]:
        detail = ''
        if r.get('PAV_E_per_site') is not None:
            detail = (f"  E/N {r['PAV_E_per_site']:.7g} +/- {r['PAV_chain_error']:.3g}"
                      f"  {r['PAV_status']}")
        print(f"({r['q1']:.6g},{r['q2']:.6g}) {r['point']:<5s}  "
              f"{r['weight']:.6g} +/- {r['chain_error']:.3g}"+detail,flush=True)


if __name__ == '__main__':
    main()
