"""Round 4: causal supervised trade filtering; research only, no alerts/orders."""
from __future__ import annotations
from itertools import product
import json
import math
import random

from optimize_15m import TRAIN, VALID, TEST, N, features, simulate, qualifies
from optimize_futures_15m import get_prices, get_metrics, get_funding, context, COST, STRESS
from optimize_mtf_15m import higher
from mind_shot_15m import ASSETS

# Predeclared model choices; the final holdout is never used for fitting or selection.
EXITS=((1.5,1.5,8),(2.5,1.,16),(3.5,.75,16),(2.5,1.5,24))
REG=(.001,.02)
THRESHOLDS=(.50,.55,.60,.65,.70,.75)
FIT_END=TRAIN[1]-10*N
CAL=(FIT_END,TRAIN[1])
SCOPES=[(s,) for s in ASSETS]+[tuple(ASSETS)]

def vector(f,h1,h4,ctx,d,symbol):
    if any(x is None for x in (f,h1,h4,ctx)): return None
    a,z,r,atr,vwap,r14,zp,rp,r14p,e50,e200,o,h,l,p,v,hi,lo,prev=f
    oi,oi1,ratio,taker,fund=ctx
    if min(p,atr,v,ratio,taker)<=0:return None
    x=[float(symbol=="ETHUSDT"),float(d),a/25,atr/p*100,
       d*z,d*(z-zp),d*(r-50)/50,d*(r14-50)/50,d*(r-rp)/50,
       d*(r14-r14p)/20,d*(p-vwap)/atr,d*(p-e50)/atr,
       d*(e50-e200)/atr,d*(p-o)/atr,(h-l)/atr,math.log(v),
       d*(p-prev)/atr,d*(p-(hi if d==1 else lo))/atr,
       d*h1[0],d*h4[0],d*(p-h1[1])/atr,d*(p-h4[1])/atr,
       oi*100,oi1*100,d*math.log(ratio),d*math.log(taker),d*fund*10000]
    return [max(-20.,min(20.,a)) for a in x] if all(math.isfinite(a) for a in x) else None

def outcome(rows,i,d,atr,sl_atr,rr,hold):
    # Labels use the same next-open bracket, gap-stop, stop-first rule and fees
    # as the portfolio simulator. Full label horizon must fit inside the split.
    entry=rows[i][1];dist=sl_atr*atr
    if not .001<=dist/entry<=.05 or rr*dist/entry<=COST*1.25:return None
    sl=entry-d*dist;tp=entry+d*dist*rr
    price=rows[i+hold-1][4]
    for j in range(i,i+hold):
        _,o,h,l,c,_=rows[j]
        if (d==1 and l<=sl) or (d==-1 and h>=sl):
            price=min(o,sl) if d==1 else max(o,sl);break
        if (d==1 and h>=tp) or (d==-1 and l<=tp):
            price=tp;break
    return int(d*(price-entry)/entry-COST>0)

def logistic(t):
    return 1/(1+math.exp(-max(-35.,min(35.,t))))

class Model:
    def fit(self, examples, reg):
        n=len(examples);k=len(examples[0][0])
        self.mean=[sum(x[j] for x,y in examples)/n for j in range(k)]
        self.sd=[max(.001,math.sqrt(sum((x[j]-self.mean[j])**2 for x,y in examples)/n)) for j in range(k)]
        data=[(self.scale(x),y) for x,y in examples]
        self.w=[0.]*k;self.b=0.
        rng=random.Random(27)
        for epoch in range(18):
            rng.shuffle(data)
            lr=.025/(1+epoch*.2)
            for x,y in data:
                err=logistic(self.b+sum(w*v for w,v in zip(self.w,x)))-y
                self.b-=lr*err
                self.w=[w-lr*(err*v+reg*w) for w,v in zip(self.w,x)]
        return self
    def scale(self,x):
        return [max(-6.,min(6.,(v-m)/s)) for v,m,s in zip(x,self.mean,self.sd)]
    def score(self,x):
        return self.b+sum(w*v for w,v in zip(self.w,self.scale(x)))

def calibrate(model, examples):
    # Platt scaling using a separate chronological calibration segment.
    raw=[(model.score(x),y) for x,y in examples]
    a=1.;b=0.
    for _ in range(150):
        errors=[(logistic(a*s+b)-y,s) for s,y in raw]
        a-=.1*sum(e*s for e,s in errors)/len(raw)
        b-=.1*sum(e for e,s in errors)/len(raw)
    return a,b

def main():
    data={};all_candidates={}
    for s in ASSETS:
        rows=get_prices(s);fs=features(rows)
        data[s]=(rows,fs)
        h1=higher(rows,3600);h4=higher(rows,14400)
        ctx=context(rows,get_metrics(s),get_funding(s))
        cov=[round(100*sum(c is not None for c in ctx[a:b])/(b-a),2) for a,b in (TRAIN,VALID,TEST)]
        print("COVERAGE",s,cov,flush=True)
        if min(cov)<85:raise RuntimeError("Insufficient derivatives coverage")
        all_candidates[s]=[(i+1,d,f[3],x) for i,f in enumerate(fs[:-1])
                          for d in (1,-1) if (x:=vector(f,h1[i],h4[i],ctx[i],d,s)) is not None]
    def labeled(window,exit_cfg):
        start,end=window;sl,rr,hold=exit_cfg
        return [(x,y) for s,rows in all_candidates.items() for i,d,atr,x in rows
                if start<=i and i+hold<=end and
                (y:=outcome(data[s][0],i,d,atr,sl,rr,hold)) is not None]
    def events(model,cal,threshold,window,hold):
        start,end=window;a,b=cal
        result={}
        for s,cs in all_candidates.items():
            best={}
            for i,d,atr,x in cs:
                if not start<=i or i+hold>end:continue
                score=logistic(a*model.score(x)+b)
                if score<threshold:continue
                if i not in best or score>best[i][0]:best[i]=(score,d,atr)
            result[s]=[(i,d,atr) for i,(_,d,atr) in sorted(best.items())]
        return result
    ranked=[];count=0
    for exit_cfg in EXITS:
        sl,rr,hold=exit_cfg
        fit=labeled((TRAIN[0],FIT_END),exit_cfg)
        calibration=labeled(CAL,exit_cfg)
        if min(len(fit),len(calibration))<200 or len({y for x,y in fit})<2 or len({y for x,y in calibration})<2:
            print("INSUFFICIENT_LABELS",exit_cfg,len(fit),len(calibration),flush=True);continue
        for reg in REG:
            model=Model().fit(fit,reg)
            cal=calibrate(model,calibration)
            for threshold in THRESHOLDS:
                ev=events(model,cal,threshold,VALID,hold)
                for scope in SCOPES:
                    count+=1
                    m=simulate(data,ev,scope,VALID,sl,rr,hold,cost=COST)
                    cfg=dict(exit=exit_cfg,reg=reg,threshold=threshold,scope=scope,fit_n=len(fit),cal_n=len(calibration))
                    ranked.append((cfg,m,model,cal))
    ranked.sort(key=lambda t:(qualifies(t[1],30),t[1]["n"]>=30,t[1]["net"]>0,t[1]["win"],t[1]["net"]),reverse=True)
    print("SWEEP4",json.dumps(dict(configurations=count,validation_pass=sum(qualifies(t[1],30) for t in ranked))),flush=True)
    print("TOP_VALIDATION4",json.dumps([dict(config=c,validation=m) for c,m,_,_ in ranked[:5]]),flush=True)
    viable=[t for t in ranked if qualifies(t[1],30)]
    if not viable:
        print("DECISION NO_PASS: untouched holdout not inspected",flush=True);return
    c,m,model,cal=max(viable,key=lambda t:(t[1]["net"],t[1]["wilson_low"]))
    sl,rr,hold=c["exit"]
    ev=events(model,cal,c["threshold"],TEST,hold)
    args=(data,ev,c["scope"],TEST,sl,rr,hold)
    te=simulate(*args,cost=COST);stress=simulate(*args,cost=STRESS)
    passed=qualifies(te,40) and stress["net"]>0 and stress["pf"]>=1.0
    print("LOCKED_RESULT4",json.dumps(dict(config=c,validation=m,holdout=te,stress=stress,passed=passed)),flush=True)
    print("DECISION "+("RESEARCH_PASS_ONLY" if passed else "NO_PASS: independent holdout failed"),flush=True)

if __name__=="__main__":
    main()
