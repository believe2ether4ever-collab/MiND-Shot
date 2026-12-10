"""Round 7: longer historical training, direction-specific models and regime filters.
Research only. The original validation and holdout calendar dates are unchanged.
"""
from __future__ import annotations
from itertools import product
import json
import math
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import optimize_futures_15m as archive
from optimize_15m import TRAIN,VALID,TEST,N,features,simulate,qualifies
from optimize_mtf_15m import higher
from optimize_ml_15m import vector,outcome
from mind_shot_15m import ASSETS,STEP

EXTRA=90*N
EXITS=((2.5,1.,16),(3.5,.75,16))
THRESHOLDS=(.50,.55,.60,.65,.70)
SCOPES=[(s,) for s in ASSETS]+[tuple(ASSETS)]
FIT_END=TRAIN[1]+EXTRA-10*N
CAL=(FIT_END,TRAIN[1]+EXTRA)
VAL=tuple(x+EXTRA for x in VALID)
LOCK=tuple(x+EXTRA for x in TEST)
FITS=(("35d",TRAIN[0]+EXTRA),("125d",TRAIN[0]))
COST=archive.COST
STRESS=archive.STRESS

def key(mode,s,d):
    return () if mode=="pooled" else (d,) if mode=="side" else (s,d)

def extras(f,ctx,d):
    a,z,r,atr,vwap,r14,zp,rp,r14p,e50,e200,o,h,l,p,v,hi,lo,prev=f
    oi,oi1,ratio,taker,fund=ctx
    # Candle/OI proxies only: not actual liquidation observations.
    wick=(min(o,p)-l if d==1 else h-max(o,p))/atr
    sweep=(max(0.,lo-l) if d==1 else max(0.,h-hi))/atr
    reclaim=(d*(p-(lo if d==1 else hi)))/atr
    return [wick,sweep,max(-10.,min(10.,reclaim)),d*math.log(ratio)*oi1*100,
            d*(p-prev)/atr*oi*100,math.log(taker)*d*oi*100]

class Calibrated:
    def fit(self,fit,cal,extended):
        self.extended=extended
        x,y=self.arr(fit);xc,yc=self.arr(cal)
        if min(len(y),len(yc))<200 or min(len(set(y)),len(set(yc)))<2:return None
        self.scale=StandardScaler().fit(x)
        self.model=LogisticRegression(C=.05,max_iter=500,random_state=27).fit(self.scale.transform(x),y)
        raw=self.model.decision_function(self.scale.transform(xc)).reshape(-1,1)
        self.cal=LogisticRegression(C=1.,max_iter=500,random_state=27).fit(raw,yc)
        return self
    def arr(self,items):
        return np.asarray([a if self.extended else a[:27] for a,y in items]),np.asarray([y for a,y in items])
    def predict(self,x):
        if not self.extended:x=x[:,:27]
        return self.cal.predict_proba(self.model.decision_function(self.scale.transform(x)).reshape(-1,1))[:,1]

def main():
    archive.BEGIN-=EXTRA*STEP
    data={};cs={}
    for s in ASSETS:
        rows=archive.get_prices(s);fs=features(rows)
        data[s]=(rows,fs)
        h1=higher(rows,3600);h4=higher(rows,14400)
        ctx=archive.context(rows,archive.get_metrics(s),archive.get_funding(s))
        windows=((TRAIN[0],FIT_END),CAL,VAL,LOCK)
        cov=[round(100*sum(c is not None for c in ctx[a:b])/(b-a),2) for a,b in windows]
        print("COVERAGE",s,len(rows),cov,flush=True)
        if min(cov)<85:raise RuntimeError("Insufficient extended historical futures coverage")
        if len(rows)!=LOCK[1]:raise RuntimeError("Calendar alignment mismatch")
        items=[]
        for i,f in enumerate(fs[:-1]):
            for d in (1,-1):
                x=vector(f,h1[i],h4[i],ctx[i],d,s)
                if x is None:continue
                ex=extras(f,ctx[i],d)
                if not all(math.isfinite(z) for z in ex):continue
                # Causal volatility: normalized ATR and crowd pressure.
                items.append((i+1,d,f[3],x+ex,f[3]/f[14],d*math.log(ctx[i][2]),d*ctx[i][4]))
        cs[s]=items
    def labels(window,exit_cfg,mode):
        a,b=window;sl,rr,hold=exit_cfg;out={}
        for s,items in cs.items():
            for i,d,atr,x,vol,crowd,fund in items:
                if i<a or i+hold>b:continue
                y=outcome(data[s][0],i,d,atr,sl,rr,hold)
                if y is not None:out.setdefault(key(mode,s,d),[]).append((x,y))
        return out
    def scores(models,mode,window,hold):
        a,b=window;out={}
        for s,items in cs.items():
            groups={}
            for i,d,atr,x,vol,crowd,fund in items:
                if a<=i and i+hold<=b:groups.setdefault(key(mode,s,d),[]).append((i,d,atr,x,vol,crowd,fund))
            out[s]=[]
            for k,sub in groups.items():
                model=models.get(k)
                if model is None:continue
                pp=model.predict(np.asarray([x for i,d,atr,x,vol,crowd,fund in sub]))
                out[s].extend((i,d,atr,float(p),vol,crowd,fund) for (i,d,atr,x,vol,crowd,fund),p in zip(sub,pp))
        return out
    def events(scored,threshold,regime):
        out={}
        for s,items in scored.items():
            best={}
            for i,d,atr,p,vol,crowd,fund in items:
                if p<threshold:continue
                if regime=="volatility" and not .002<=vol<=.012:continue
                if regime=="crowd_veto" and (crowd>math.log(1.5) or fund>.0003):continue
                if i not in best or p>best[i][0]:best[i]=(p,d,atr)
            out[s]=[(i,d,atr) for i,(p,d,atr) in sorted(best.items())]
        return out
    ranked=[]
    for exit_cfg,mode,(length,fit_start),extended in product(EXITS,("pooled","side","asset_side"),FITS,(False,True)):
        sl,rr,hold=exit_cfg
        tr=labels((fit_start,FIT_END),exit_cfg,mode);ca=labels(CAL,exit_cfg,mode)
        models={}
        for k,items in tr.items():
            if k not in ca:continue
            m=Calibrated().fit(items,ca[k],extended)
            if m is not None:models[k]=m
        if not models:continue
        scored=scores(models,mode,VAL,hold)
        for threshold,regime,scope in product(THRESHOLDS,("none","volatility","crowd_veto"),SCOPES):
            va=simulate(data,events(scored,threshold,regime),scope,VAL,sl,rr,hold,cost=COST)
            c=dict(exit=exit_cfg,mode=mode,history=length,extended=extended,threshold=threshold,regime=regime,scope=scope,
                   fit_n=sum(len(tr[k]) for k in models),cal_n=sum(len(ca[k]) for k in models))
            ranked.append((c,va,models))
    ranked.sort(key=lambda t:(qualifies(t[1],30),t[1]["n"]>=30,t[1]["net"]>0,t[1]["win"],t[1]["net"]),reverse=True)
    viable=[t for t in ranked if qualifies(t[1],30)]
    print("SWEEP7",json.dumps(dict(configurations=len(ranked),validation_pass=len(viable))),flush=True)
    print("TOP_VALIDATION7",json.dumps([dict(config=c,validation=m) for c,m,_ in ranked[:5]]),flush=True)
    if not viable:
        print("DECISION NO_PASS: untouched holdout not inspected",flush=True);return
    c,m,models=max(viable,key=lambda t:(t[1]["net"],t[1]["wilson_low"]))
    sl,rr,hold=c["exit"]
    ev=events(scores(models,c["mode"],LOCK,hold),c["threshold"],c["regime"])
    args=(data,ev,c["scope"],LOCK,sl,rr,hold)
    te=simulate(*args,cost=COST);stress=simulate(*args,cost=STRESS)
    passed=qualifies(te,40) and stress["net"]>0 and stress["pf"]>=1.
    print("LOCKED_RESULT7",json.dumps(dict(config=c,validation=m,holdout=te,stress=stress,passed=passed)),flush=True)
    print("DECISION "+("RESEARCH_PASS_ONLY" if passed else "NO_PASS: independent holdout failed"),flush=True)

if __name__=="__main__":
    main()
