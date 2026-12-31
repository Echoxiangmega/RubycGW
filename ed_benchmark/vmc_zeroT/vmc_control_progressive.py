"""Optional two-look, two-estimator line-search guard. Default paired solver unchanged."""
import numpy as np
from vmc_control_subset import frame_subset,paired_decision


def fullold_decision(pool,w,old_unique,selected,new_unique,chains,threshold,sigma=4.,min_ess=.6):
    """Estimate full candidate minus old energy with a cheap exact-pool term.

    E_new-E_old = [E_reweighted(old local energy)-E_old]
                    + E_reweighted(new local energy-old local energy).
    The first bracket uses every chain frame, the second the chosen subset.
    This is algebraically the original full finite-sample energy when all
    roots are evaluated. The delete-chain jackknife retains covariance.
    """
    full=pool.index.reshape(-1,chains)
    old=np.asarray(old_unique).real
    ratio=np.asarray(w)/pool.weights
    rf=ratio[full];ef=old[full]
    rs=ratio[selected];es=old[selected];ns=np.asarray(new_unique)[selected].real
    residual=np.zeros_like(rs)
    live=rs>0;residual[live]=rs[live]*(ns[live]-es[live])
    if (not np.isfinite(ef).all() or not np.isfinite(residual).all()
            or not np.isfinite(rf).all() or np.any(rf<0)):
        return dict(accept=False,delta=None,error=None,ess_fraction=0.,reason='nonfinite_or_no_weight')
    W=rf.sum(axis=0);A=(rf*ef).sum(axis=0);O=ef.sum(axis=0)
    Ws=rs.sum(axis=0);R=residual.sum(axis=0)
    sw,sa,so,sws,sr=W.sum(),A.sum(),O.sum(),Ws.sum(),R.sum()
    if sw<=0 or sws<=0 or np.any(sw-W<=0) or np.any(sws-Ws<=0):
        return dict(accept=False,delta=None,error=None,ess_fraction=0.,reason='nonfinite_or_no_weight')
    known=sa/sw-so/full.size
    remaining=sr/sws
    delta=known+remaining
    jk=(sa-A)/(sw-W)-(so-O)/(full.size-full.shape[0])+(sr-R)/(sws-Ws)
    error=float(np.sqrt((chains-1)/chains*np.sum((jk-jk.mean())**2)))
    ess=float(sws**2/(selected.size*np.sum(rs**2)))
    accept=bool(np.isfinite(delta+error) and ess>=min_ess and delta+sigma*error<threshold)
    return dict(accept=accept,delta=float(delta),error=error,ess_fraction=ess,
                cheap_full_pool_delta=float(known),subset_local_change=float(remaining),
                reason='fullold_subset_clear_decrease' if accept else 'full_check_required')


def expanded_frames(nframes,initial_count,final_count):
    """Nested evenly distributed indices; never discard earlier evaluated frames."""
    if not 1<=initial_count<final_count<=nframes:raise ValueError('Invalid progressive budgets')
    chosen=set(np.linspace(0,nframes-1,initial_count,dtype=np.int64).tolist())
    # Split the largest currently unrepresented gap; deterministic tie order.
    while len(chosen)<final_count:
        ordered=sorted(chosen)
        candidates=[(right-left,left,right) for left,right in zip(ordered[:-1],ordered[1:]) if right-left>1]
        if not candidates:raise ValueError('Unable to expand complete frames')
        _,left,right=max(candidates,key=lambda q:(q[0],-q[1]))
        chosen.add((left+right)//2)
    return np.asarray(sorted(chosen),np.int64)


def progressive_gate(pool,w,el,chains,budget,threshold,evaluator,sigma=4.,min_ess=.6):
    """Optional two-look gate; exact fallback and reuse every evaluated root.

    The extra 0.75-sigma guard is a conservative heuristic for up to four tests,
    and not a claimed confidence guarantee for autocorrelated MCMC.
    """
    selected=frame_subset(pool,chains,budget)
    full=pool.index.reshape(-1,chains)
    values=np.full(len(pool.occ),np.nan+1j*np.nan)
    visited=np.zeros(len(pool.occ),bool)
    history=[]
    target=min(len(full)-1,2*selected.shape[0])
    stages=[selected]
    if target>selected.shape[0]:
        stages.append(full[expanded_frames(len(full),selected.shape[0],target)])
    guard=sigma+.75 if len(stages)>1 else sigma+.5
    for selected in stages:
        ids=np.unique(selected)
        live=ids[w[ids]>0]
        new_ids=live[~visited[live]]
        if len(new_ids):
            values[new_ids]=evaluator(new_ids);visited[new_ids]=True
        cheap=fullold_decision(pool,w,el,selected,values,chains,threshold,guard,min_ess)
        paired=paired_decision(el,w/pool.weights,selected,values,chains,threshold,guard,min_ess)
        candidates=[(name,x) for name,x in [('fullold',cheap),('paired',paired)] if x['delta'] is not None and x['error'] is not None]
        strong=[(name,x) for name,x in candidates if x['accept']]
        # If both estimators give significantly contradictory directions,
        # require full-pool evaluation rather than picking the favorable one.
        contradiction=bool(strong and any(x['delta']-guard*x['error']>threshold for _,x in candidates))
        if strong and not contradiction:
            name,chosen=min(strong,key=lambda item:item[1]['delta']+guard*item[1]['error'])
        elif candidates:
            name,chosen=min(candidates,key=lambda item:item[1]['delta']+guard*item[1]['error'])
        else:name,chosen='fullold',cheap
        report=dict(chosen,accept=bool(strong and not contradiction),chosen_estimator=name,
                    paired_estimator=paired,fullold_estimator=cheap,contradictory=contradiction)
        if contradiction:report['reason']='contradictory_estimates_full_check'
        if len(live)<max(4*chains,selected.size//4):
            report.update(accept=False,reason='insufficient_distinct_roots_full_check')
        report.update(samples=int(selected.size),unique_evaluated=int(visited.sum()),sigma_effective=guard)
        history.append(report.copy())
        if report['accept']:
            report.update(looks=history,mode='fullold_progressive')
            return report,ids,values
    remaining=np.flatnonzero((w>0)&~visited)
    if len(remaining):values[remaining]=evaluator(remaining)
    report.update(looks=history,mode='fullold_progressive')
    return report,ids,values
