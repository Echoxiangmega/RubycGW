#!/usr/bin/env python3
"""Research only: compare conditional HT correction variance on *fixed*
projected pools. Pilot and held-out chains are disjoint, not split frames.
No extra physical approximation, no production integration.
"""
import argparse,json
from pathlib import Path
import numpy as np

def partitions(feature,strata):
    return [np.asarray(v,int) for v in np.array_split(np.argsort(feature,kind='stable'),strata)]

def allocation(counts,variances,total):
    m=np.ones(len(counts),int)
    if total<len(counts) or total>sum(counts):raise ValueError('Insufficient budget for strata')
    while sum(m)<total:
        gain=np.where(m<counts,counts**2*variances/(m*(m+1)),-np.inf)
        m[np.argmax(gain)]+=1
    return m

def conditional_var(res,groups,m):
    var=0.
    for ix,k in zip(groups,m):
        n=len(ix)
        if n>1 and k<n:var+=n*n*(1-k/n)*np.var(res[ix],ddof=1)/k
    return var

def stats(full,cheap,leak,fraction=.25,strata=4):
    F,C=full.shape;m=int(round(F*fraction));train=np.arange(C)%2==0;test=~train
    results=[]
    for fold in (0,1):
        if fold:train,test=test,train
        # Optimize an affine control scaling on independent chains; a
        # constant cancels because the correction count in each stratum is fixed.
        A=full[:,train]-full[:,train].mean(0);B=cheap[:,train]-cheap[:,train].mean(0)
        alpha=float(np.clip((A*B).sum()/max(1e-300,(B*B).sum()),.5,1.5))
        for scaled in (False,True):
            a=alpha if scaled else 1.;res=full-a*cheap
            testids=np.flatnonzero(test);trainids=np.flatnonzero(train)
            baseline=sum(conditional_var(res[:,j],[np.arange(F)],[m]) for j in testids)/(F*len(testids))**2
            basefull=np.var(full[:,test].mean(0),ddof=1)/len(testids)
            for label in ('leak','abs_cheap','combined'):
                def feature(j):
                    e=np.abs(cheap[:,j]-np.median(cheap[:,j]))
                    if label=='leak':return leak[:,j]
                    if label=='abs_cheap':return e
                    # Rank-only combination; no unknown residual enters.
                    return np.argsort(np.argsort(leak[:,j],kind='stable'),kind='stable')+np.argsort(np.argsort(e,kind='stable'),kind='stable')
                train_parts=[partitions(feature(j),strata) for j in trainids]
                poolvar=np.mean([[np.var(res[ix,j],ddof=1) if len(ix)>1 else 0. for ix in pp] for j,pp in zip(trainids,train_parts)],axis=0)
                counts=np.array([len(ix) for ix in train_parts[0]])
                ms=allocation(counts,poolvar,m)
                test_parts=[partitions(feature(j),strata) for j in testids]
                v=sum(conditional_var(res[:,j],pp,ms) for j,pp in zip(testids,test_parts))/(F*len(testids))**2
                results.append(dict(fold=fold,scaled=scaled,alpha=a,feature=label,allocation=ms.tolist(),counts=counts.tolist(),
                    uniform_correction_var=baseline,stratified_correction_var=v,full_chain_var=basefull,
                    correction_variance_reduction=baseline/max(v,1e-300),total_variance_reduction=(basefull+baseline)/(basefull+v)))
    return results

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('pool',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--fraction',type=float,default=.25);p.add_argument('--strata',type=int,default=4);a=p.parse_args()
 with np.load(a.pool,allow_pickle=False) as z:
    ch=int(z['chains']);full=z['full'].real.reshape(-1,ch);cheap=z['cheap'].real.reshape(-1,ch);leak=z['leak'].reshape(-1,ch)
 out=stats(full,cheap,leak,a.fraction,a.strata);a.output.write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
