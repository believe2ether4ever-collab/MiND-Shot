"""Round 9: net 2R/3R brackets, isolated margin stress research only.
Leverage is a hypothetical sizing/liquidation constraint, not an exchange quote.
No real orders, no alerts, no holdout inspection.
"""
import json
import math
from itertools import product
import numpy as np
import lightgbm as lgb
from intraday_pro_research import load,FOLDS,COST,STRESS
from mind_shot_15m import ASSETS,CAPITAL

# Deliberately conservative illustrative maintenance and mark-price buffer.
# Actual risk tiers, mark prices and liquidation charges are not available here.
MM=.005
BUFFER=.001
LEV=(50,100)
RATIOS=(2,3)
HOLDS=(8,12)
STOPS=(.75,1.25)
THRESHOLDS=(0.,.05,.15)
RISK=(.01,.025,1/30,.05)

def bracket(rows,i,d,atr,cfg,cost):
    lev,rr,hold,sl_atr=cfg
    entry=rows[i][1]
    dist=sl_atr*atr/entry
    liq=1/lev-MM
    if not .0005<=dist<liq-BUFFER:return None
    risk=dist+cost
    target=rr*risk+cost
    sl=entry*(1-d*dist);tp=entry*(1+d*target)
    liquidation=entry*(1-d*liq)
    last=i+hold-1;price=rows[last][4];reason="TIME"
    for j in range(i,last+1):
        _,o,h,l,c,_=rows[j]
        # OHLC cannot resolve mark-price or intra-bar sequence.
        # Worst-case liquidation if stop and proxy liquidation both touched.
        if (d==1 and l<=liquidation) or (d==-1 and h>=liquidation):
            return (-1/lev-cost,risk,j,"LIQ_PROXY")
        if (d==1 and l<=sl) or (d==-1 and h>=sl):
            price=min(o,sl) if d==1 else max(o,sl);reason="SL";last=j;break
        if (d==1 and h>=tp) or (d==-1 and l<=tp):
            price=tp;reason="TP";last=j;break
    return (d*(price-entry)/entry-cost,risk,last,reason)

def portfolio(data,events,window,cfg,cost,risk_pct):
    a,b=window;lev,rr,hold,sl=cfg
    candidates=sorted((i,s,d,atr) for s,items in events.items() for i,d,atr in items if a<=i and i+hold<=b)
    balance=peak=CAPITAL;dd=0.;skip=a;cool={};daily={};trades=[];margins=[];liqs=0;tp=0
    for i,s,d,atr in candidates:
        rows=data[s][0]
        if i<skip or i<cool.get(s,0) or balance<=0 or daily.get(rows[i][0]//86400,0)<=-CAPITAL*.03:continue
        outcome=bracket(rows,i,d,atr,cfg,cost)
        if outcome is None:continue
        ret,risk,last,reason=outcome
        # Reserve estimated round-trip friction separately from isolated margin.
        notional=min(balance*risk_pct/risk,min(balance,CAPITAL)/(1/lev+cost))
        margin=notional/lev
        net=ret*notional
        balance+=net;peak=max(peak,balance);dd=max(dd,(peak-balance)/peak)
        trades.append(net);margins.append(margin);liqs+=reason=="LIQ_PROXY";tp+=reason=="TP"
        skip=last+1;day=rows[last][0]//86400;daily[day]=daily.get(day,0)+net
        if reason in ("SL","LIQ_PROXY"):cool[s]=last+5
    n=len(trades);wins=sum(x>0 for x in trades);gp=sum(x for x in trades if x>0);gl=-sum(x for x in trades if x<0)
    return dict(n=n,wins=wins,win=round(100*wins/max(n,1),2),net=round(balance-CAPITAL,2),
                pf=round(gp/gl,3) if gl else (999 if gp else 0),dd=round(dd*100,2),liq_proxy=liqs,
                tp=tp,avg_margin=round(sum(margins)/max(n,1),2),
                wins_50=sum(x>=50 for x in trades),wins_100=sum(x>=100 for x in trades),
                avg_win=round(gp/max(wins,1),2))

def main():
    data,cs=load();ranked=[]
    def labels(window,cfg):
        a,b=window;hold=cfg[2];x=[];y=[]
        for s,items in cs.items():
            for i,d,atr,v,*_ in items:
                if i<a or i+hold>b:continue
                result=bracket(data[s][0],i,d,atr,cfg,COST)
                if result is None:continue
                ret,risk,_,_=result
                x.append(v);y.append(ret/risk)
        return np.asarray(x,dtype=np.float32),np.asarray(y,dtype=np.float32)
    for cfg in product(LEV,RATIOS,HOLDS,STOPS):
        all_scores=[]
        for fit,cal,val in FOLDS:
            # Regression predicts realized net R, including timed exits and proxy liquidations.
            x,y=labels(fit,cfg)
            if len(y)<300:
                all_scores=[];break
            model=lgb.LGBMRegressor(n_estimators=100,learning_rate=.03,num_leaves=7,
                  max_depth=3,min_child_samples=150,reg_lambda=5.,verbosity=-1,n_jobs=2,
                  deterministic=True,force_col_wise=True,random_state=27)
            model.fit(x,y)
            xc,yc=labels(cal,cfg)
            if len(yc)<100:
                all_scores=[];break
            # Calibration only on prior segment; offset corrects mean bias.
            bias=float(np.mean(yc-model.predict(xc)))
            a,b=val;scored={}
            for s,items in cs.items():
                items=[it for it in items if a<=it[0] and it[0]+cfg[2]<=b]
                if not items:scored[s]=[];continue
                pred=model.predict(np.asarray([it[3] for it in items],dtype=np.float32))+bias
                scored[s]=[(i,d,atr,float(p)) for (i,d,atr,*_),p in zip(items,pred)]
            all_scores.append((val,scored))
        if len(all_scores)!=len(FOLDS):
            print("SKIP9",cfg,"insufficient eligible labels",flush=True);continue
        for threshold in THRESHOLDS:
            folds=[];stress=[];risk_diagnostics={str(r):[] for r in RISK[1:]}
            for val,scored in all_scores:
                ev={}
                for s,items in scored.items():
                    best={}
                    for i,d,atr,p in items:
                        if p>=threshold and (i not in best or p>best[i][0]):best[i]=(p,d,atr)
                    ev[s]=[(i,d,atr) for i,(_,d,atr) in sorted(best.items())]
                folds.append(portfolio(data,ev,val,cfg,COST,RISK[0]))
                stress.append(portfolio(data,ev,val,cfg,STRESS,RISK[0]))
                for r in RISK[1:]:risk_diagnostics[str(r)].append(portfolio(data,ev,val,cfg,COST,r))
            n=sum(m["n"] for m in folds);w=sum(m["wins"] for m in folds);win=100*w/max(n,1)
            net=sum(m["net"] for m in folds)
            passed=n>=90 and win>=70 and all(m["n"]>=30 and m["net"]>0 and m["pf"]>=1.5 and m["dd"]<=10 and m["liq_proxy"]==0 for m in folds) and all(m["net"]>0 and m["liq_proxy"]==0 for m in stress)
            item=dict(cfg=cfg,threshold=threshold,n=n,win=round(win,2),net_sum=round(net,2),passed=passed,folds=folds,stress=stress,higher_risk_diagnostics=risk_diagnostics)
            ranked.append(item)
            print("TRIAL9",cfg,threshold,n,round(win,2),round(net,2),passed,flush=True)
    ranked.sort(key=lambda t:(t["passed"],t["n"]>=90,all(m["n"]>=30 and m["net"]>0 for m in t["folds"]),t["net_sum"],t["win"]),reverse=True)
    report=dict(tested=len(ranked),qualified=sum(t["passed"] for t in ranked),top=ranked[:5],holdout="NOT EVALUATED",
                assumptions=dict(maintenance=MM,buffer=BUFFER,base_cost=COST,stress_cost=STRESS,risk_selection=.01))
    print("REPORT9",json.dumps(report),flush=True)
    with open("intraday_crv_report.json","w") as f:json.dump(report,f,indent=2)
    print("DECISION CANDIDATE_ONLY" if report["qualified"] else "DECISION NO_PASS",flush=True)

if __name__=="__main__":main()
