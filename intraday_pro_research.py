"""Round 8: bounded Optuna / LightGBM walk-forward research.
Binance archive only for training; no signals/orders, no holdout evaluation.
CCXT Bitget connectivity is tested separately, never mixed into backtest.
"""
from __future__ import annotations
import json
import math
from collections import defaultdict
from datetime import datetime,timezone
import numpy as np
import optuna
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
import optimize_futures_15m as archive
from optimize_15m import TRAIN,VALID,TEST,N,features,simulate
from optimize_mtf_15m import higher
from optimize_ml_15m import vector,outcome
from mind_shot_15m import ASSETS,STEP

EXTRA=90*N
START=TRAIN[0]
# Three expanding chronological fit/calibration/validation folds.
# Last 25 days remain untouched for a separate, one-time locked evaluation.
FOLDS=[((START,START+(day-10)*N),(START+(day-10)*N,START+day*N),
        (START+day*N,START+(day+20)*N)) for day in (75,105,135)]
HOLDOUT=(TEST[0]+EXTRA,TEST[1]+EXTRA)
COST=archive.COST
STRESS=archive.STRESS
TRIALS=60

def minute_features(s,rows):
    # Three fully closed five-minute bars of the signal's 15m interval.
    # No future entry-bar information. Exact timestamps, no fill-forward.
    five={}
    for month in archive.month_keys():
        path=f"monthly/klines/{s}/5m/{s}-5m-{month}.zip"
        for r in archive.archive(path):
            try:
                t=archive.stamp(r[0]);v=tuple(map(float,r[1:6]))
                if archive.BEGIN<=t<archive.END and min(v[:4])>0 and v[4]>=0 and all(math.isfinite(x) for x in v):
                    five[t]=v
            except (ValueError,IndexError):continue
    out=[]
    for t,*_ in rows:
        a,b,c=(five.get(t+i*300) for i in range(3))
        if a is None or b is None or c is None:
            out.append(None);continue
        out.append((math.log(c[3]/b[3]),math.log(c[3]/a[0]),
                    (c[3]-c[0])/c[0],c[4]/max(a[4]+b[4]+c[4],1e-12)))
    return out

def load():
    archive.BEGIN-=EXTRA*STEP
    data={};cs={}
    for s in ASSETS:
        rows=archive.get_prices(s);fs=features(rows)
        data[s]=(rows,fs)
        h1=higher(rows,3600);h4=higher(rows,14400)
        ctx=archive.context(rows,archive.get_metrics(s),archive.get_funding(s))
        micro=minute_features(s,rows)
        a,b=START,HOLDOUT[0]
        cov=[round(100*sum(x is not None for x in q[a:b])/(b-a),2) for q in (ctx,micro)]
        print("COVERAGE8",s,len(rows),cov,flush=True)
        if min(cov)<85 or len(rows)!=HOLDOUT[1]:raise RuntimeError("Insufficient aligned archive coverage")
        items=[]
        for i in range(0,HOLDOUT[0]-1):
            f=fs[i];m=micro[i]
            if m is None:continue
            for d in (1,-1):
                x=vector(f,h1[i],h4[i],ctx[i],d,s)
                if x is None:continue
                oi,oi1,ratio,taker,fund=ctx[i]
                a,z,r,atr,vwap,r14,zp,rp,r14p,e50,e200,o,h,l,p,v,hi,lo,prev=f
                x+= [100*d*m[0],100*d*m[1],100*d*m[2],m[3],
                     max(0.,lo-l)/atr if d==1 else max(0.,h-hi)/atr,
                     d*math.log(ratio)*oi1*100,
                     d*(p-prev)/atr*oi*100,
                     math.sin(2*math.pi*(rows[i][0]%86400)/86400),
                     math.cos(2*math.pi*(rows[i][0]%86400)/86400)]
                items.append((i+1,d,atr,x,abs(atr/p),d*math.log(ratio),d*fund))
        cs[s]=items
    return data,cs

def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data,cs=load()
    cache={}
    def labeled(window,exit_cfg):
        k=(window,exit_cfg)
        if k not in cache:
            a,b=window;sl,rr,hold=exit_cfg
            x=[];y=[]
            for s,items in cs.items():
                for i,d,atr,v,*_ in items:
                    if not a<=i or i+hold>b:continue
                    label=outcome(data[s][0],i,d,atr,sl,rr,hold)
                    if label is not None:x.append(v);y.append(label)
            cache[k]=(np.asarray(x,dtype=np.float32),np.asarray(y,dtype=np.int8))
        return cache[k]
    def scored(model,cal,window,hold,threshold,regime):
        a,b=window;ev={}
        for s,items in cs.items():
            items=[it for it in items if a<=it[0] and it[0]+hold<=b]
            if not items:ev[s]=[];continue
            x=np.asarray([it[3] for it in items],dtype=np.float32)
            p=cal.predict_proba(model.predict(x,raw_score=True).reshape(-1,1))[:,1]
            best={}
            for (i,d,atr,_,vol,crowd,fund),score in zip(items,p):
                if score<threshold:continue
                if regime=="crowd" and (crowd>math.log(1.5) or fund>.0003):continue
                if regime=="vol" and not .002<=vol<=.012:continue
                if i not in best or score>best[i][0]:best[i]=(float(score),d,atr)
            ev[s]=[(i,d,atr) for i,(_,d,atr) in sorted(best.items())]
        return ev
    def objective(t):
        sl=t.suggest_categorical("sl_atr",[2.,2.5,3.5])
        rr=t.suggest_categorical("rr",[.75,1.,1.5])
        hold=t.suggest_categorical("hold",[8,12])
        threshold=t.suggest_float("threshold",.50,.70,step=.025)
        regime=t.suggest_categorical("regime",["none","crowd","vol"])
        leaves=t.suggest_categorical("leaves",[7,15])
        leaf=t.suggest_categorical("min_leaf",[100,250,500])
        reg=t.suggest_categorical("reg",[1.,5.,15.])
        scope_name=t.suggest_categorical("scope",["BTC","ETH","both"])
        scope=tuple(ASSETS) if scope_name=="both" else (scope_name+"USDT",)
        cfg=(sl,rr,hold)
        results=[];stresses=[]
        for step,(fit,calw,val) in enumerate(FOLDS):
            x,y=labeled(fit,cfg);xc,yc=labeled(calw,cfg)
            if min(len(y),len(yc))<200 or min(len(set(y)),len(set(yc)))<2:
                raise RuntimeError("Insufficient labeled examples")
            model=lgb.LGBMClassifier(n_estimators=100,learning_rate=.03,num_leaves=leaves,
                  max_depth=4,min_child_samples=leaf,reg_lambda=reg,verbosity=-1,
                  n_jobs=2,random_state=27,deterministic=True,force_col_wise=True)
            model.fit(x,y)
            cal=LogisticRegression(C=1.,max_iter=500).fit(model.predict(xc,raw_score=True).reshape(-1,1),yc)
            ev=scored(model,cal,val,hold,threshold,regime)
            m=simulate(data,ev,scope,val,sl,rr,hold,cost=COST)
            stress=simulate(data,ev,scope,val,sl,rr,hold,cost=STRESS)
            results.append(m);stresses.append(stress)
            # Fixed bounded search; do not prune on a favorable single fold.
        n=sum(m["n"] for m in results);wins=sum(m["wins"] for m in results)
        win=100*wins/max(n,1)
        net=sum(m["net"] for m in results)
        # Each fold restarts at 1000; sum net is a diagnostic, not compounded equity.
        good=(n>=90 and win>=70 and all(m["n"]>=30 and m["win"]>=60 and
              m["net"]>0 and m["pf"]>=1.5 and m["dd"]<=10 for m in results)
              and all(m["net"]>0 for m in stresses))
        t.set_user_attr("folds",results);t.set_user_attr("stress",stresses)
        t.set_user_attr("win",round(win,2));t.set_user_attr("n",n)
        t.set_user_attr("net_sum",round(net,2));t.set_user_attr("pass",good)
        score=net/10+win-min(30,max(0,90-n)) - sum(max(0,30-m["n"])*.5 for m in results)
        score-=sum(max(0,1.5-m["pf"])*10+max(0,m["dd"]-10) for m in results)
        if good:score+=1000
        print("TRIAL8",t.number,"win",round(win,2),"n",n,"net",round(net,2),"pass",good,flush=True)
        return score
    study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=27,n_startup_trials=12))
    study.optimize(objective,n_trials=TRIALS,timeout=900)
    complete=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]
    best=sorted(complete,key=lambda t:t.value,reverse=True)
    passing=[t for t in best if t.user_attrs["pass"]]
    report=dict(completed=len(complete),requested=TRIALS,validation_pass=len(passing),
                top=[dict(params=t.params,metrics=t.user_attrs) for t in best[:5]],
                holdout="NOT EVALUATED")
    print("REPORT8",json.dumps(report),flush=True)
    with open("intraday_pro_report.json","w") as f:json.dump(report,f,indent=2)
    if passing:
        print("DECISION CANDIDATE_ONLY: freeze best parameters for one-time independent test; no alerts",flush=True)
    else:
        print("DECISION NO_PASS: no qualified walk-forward candidate; no holdout evaluation",flush=True)

if __name__=="__main__":main()
