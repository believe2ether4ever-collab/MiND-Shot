"""Round 5: nonlinear models and ensemble; research only, no alerts/orders."""
from __future__ import annotations
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from optimize_ml_15m import EXITS, THRESHOLDS, FIT_END, CAL, SCOPES, vector, outcome
from optimize_15m import TRAIN, VALID, TEST, features, simulate, qualifies
from optimize_futures_15m import get_prices, get_metrics, get_funding, context, COST, STRESS
from optimize_mtf_15m import higher
from mind_shot_15m import ASSETS

MODELS=("rf_shallow","hgb_shallow","hgb_medium","ensemble")

class Model:
    def fit(self, examples, kind):
        x=np.asarray([a for a,y in examples],dtype=float)
        y=np.asarray([y for a,y in examples],dtype=int)
        rf=lambda: RandomForestClassifier(n_estimators=200,max_depth=5,min_samples_leaf=80,max_features=.7,random_state=27,n_jobs=2)
        hgb=lambda depth: HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=2**depth,max_depth=depth,min_samples_leaf=100,l2_regularization=3.,learning_rate=.04,early_stopping=False,random_state=27)
        self.models=([rf()] if kind=="rf_shallow" else [hgb(3)] if kind=="hgb_shallow" else [hgb(5)] if kind=="hgb_medium" else [rf(),hgb(3)])
        for m in self.models:m.fit(x,y)
        return self
    def scores(self,x):
        p=np.mean([m.predict_proba(x)[:,1] for m in self.models],axis=0)
        p=np.clip(p,1e-6,1-1e-6)
        return np.log(p/(1-p)).reshape(-1,1)

def calibrate(model, examples):
    x=np.asarray([a for a,y in examples],dtype=float)
    y=np.asarray([y for a,y in examples],dtype=int)
    return LogisticRegression(C=1.,max_iter=500,random_state=27).fit(model.scores(x),y)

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
    def scores(model,cal,window,hold):
        start,end=window; result={}
        for s,cs in all_candidates.items():
            subset=[(i,d,atr,x) for i,d,atr,x in cs if start<=i and i+hold<=end]
            if not subset:
                result[s]=[];continue
            p=cal.predict_proba(model.scores(np.asarray([x for i,d,atr,x in subset])))[:,1]
            best={}
            for (i,d,atr,x),score in zip(subset,p):
                if i not in best or score>best[i][0]:best[i]=(float(score),d,atr)
            result[s]=[(i,score,d,atr) for i,(score,d,atr) in sorted(best.items())]
        return result
    def events(scored,threshold):
        return {s:[(i,d,atr) for i,score,d,atr in rows if score>=threshold] for s,rows in scored.items()}
    ranked=[];count=0
    for exit_cfg in EXITS:
        sl,rr,hold=exit_cfg
        fit=labeled((TRAIN[0],FIT_END),exit_cfg)
        calibration=labeled(CAL,exit_cfg)
        if min(len(fit),len(calibration))<200 or len({y for x,y in fit})<2 or len({y for x,y in calibration})<2:
            print("INSUFFICIENT_LABELS",exit_cfg,len(fit),len(calibration),flush=True);continue
        for kind in MODELS:
            model=Model().fit(fit,kind)
            cal=calibrate(model,calibration)
            scored=scores(model,cal,VALID,hold)
            for threshold in THRESHOLDS:
                ev=events(scored,threshold)
                for scope in SCOPES:
                    count+=1
                    m=simulate(data,ev,scope,VALID,sl,rr,hold,cost=COST)
                    cfg=dict(exit=exit_cfg,model=kind,threshold=threshold,scope=scope,fit_n=len(fit),cal_n=len(calibration))
                    ranked.append((cfg,m,model,cal))
    ranked.sort(key=lambda t:(qualifies(t[1],30),t[1]["n"]>=30,t[1]["net"]>0,t[1]["win"],t[1]["net"]),reverse=True)
    print("SWEEP5",json.dumps(dict(configurations=count,validation_pass=sum(qualifies(t[1],30) for t in ranked))),flush=True)
    print("TOP_VALIDATION5",json.dumps([dict(config=c,validation=m) for c,m,_,_ in ranked[:5]]),flush=True)
    viable=[t for t in ranked if qualifies(t[1],30)]
    if not viable:
        print("DECISION NO_PASS: untouched holdout not inspected",flush=True);return
    c,m,model,cal=max(viable,key=lambda t:(t[1]["net"],t[1]["wilson_low"]))
    sl,rr,hold=c["exit"]
    ev=events(scores(model,cal,TEST,hold),c["threshold"])
    args=(data,ev,c["scope"],TEST,sl,rr,hold)
    te=simulate(*args,cost=COST);stress=simulate(*args,cost=STRESS)
    passed=qualifies(te,40) and stress["net"]>0 and stress["pf"]>=1.0
    print("LOCKED_RESULT5",json.dumps(dict(config=c,validation=m,holdout=te,stress=stress,passed=passed)),flush=True)
    print("DECISION "+("RESEARCH_PASS_ONLY" if passed else "NO_PASS: independent holdout failed"),flush=True)

if __name__=="__main__":
    main()
