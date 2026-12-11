"""Round 9 frozen last-fold LightGBM, experimental Bitget PAPER alerts only.
No exchange credentials/order endpoints. Binance backtest result is not live evidence.
"""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import lightgbm as lgb
from mind_shot_15m import api,ASSETS,CAPITAL,STEP,contiguous
from paper_telegram import notify
from optimize_15m import features
from optimize_mtf_15m import higher
from optimize_ml_15m import vector
from intraday_pro_research import load,FOLDS,COST
from intraday_crv_research import bracket,portfolio,MM,BUFFER

MODEL=Path("state/r9_frozen.json")
STATE=Path("state/r9_bitget_paper.json")
CFG=(50,3,8,1.25)
LEV,RR,HOLD,SL=CFG
RISK=.01
ORIGINAL_REFERENCE={"n":10,"wins":6,"win":60.,"net":45.01,"pf":2.088,"dd":2.97}
VERSION="r9-last-fold-reproducible-v2"
# Fixed configuration; no parameter selection on replay results.
# This is a new frozen reconstruction, not recovered original model weights.
import hashlib

def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def train():
    data,cs=load()
    fit,cal,val=FOLDS[-1]
    def labeled(window):
        a,b=window;xx=[];yy=[]
        for s,items in cs.items():
            for i,d,atr,v,*_ in items:
                if i<a or i+HOLD>b:continue
                result=bracket(data[s][0],i,d,atr,CFG,COST)
                if result is None:continue
                ret,risk,_,_=result
                xx.append(v);yy.append(ret/risk)
        return np.asarray(xx,dtype=np.float32),np.asarray(yy,dtype=np.float32)
    x,y=labeled(fit);xc,yc=labeled(cal)
    if len(y)<300 or len(yc)<100 or x.shape[1]!=36 or xc.shape[1]!=36:
        raise RuntimeError("Insufficient frozen training data")
    if not all(np.isfinite(v).all() for v in (x,y,xc,yc)):
        raise RuntimeError("Nonfinite training inputs")
    fingerprint=hashlib.sha256()
    for arr in (x,y,xc,yc):fingerprint.update(arr.tobytes())
    print("R9_TRAINING",len(y),len(yc),fingerprint.hexdigest(),flush=True)
    def fit_once():
        model=lgb.LGBMRegressor(n_estimators=100,learning_rate=.03,num_leaves=7,max_depth=3,
             min_child_samples=150,reg_lambda=5.,verbosity=-1,n_jobs=1,deterministic=True,force_col_wise=True,random_state=27)
        model.fit(x,y)
        bias=float(np.mean(yc-model.predict(xc,num_threads=1)))
        return model.booster_,bias
    def replay(model,bias):
        a,b=val;ev={};prediction_hash=hashlib.sha256()
        for s,items in cs.items():
            seq=[it for it in items if a<=it[0] and it[0]+HOLD<=b]
            if not seq:ev[s]=[];continue
            scores=model.predict(np.asarray([it[3] for it in seq],dtype=np.float32),num_threads=1)+bias
            if not np.isfinite(scores).all():raise RuntimeError("Nonfinite predictions")
            prediction_hash.update(np.asarray(scores,dtype=np.float64).tobytes())
            best={}
            for (i,d,atr,*_),p in zip(seq,scores):
                if p>=0 and (i not in best or p>best[i][0]):best[i]=(float(p),d,atr)
            ev[s]=[(i,d,atr) for i,(_,d,atr) in sorted(best.items())]
        return portfolio(data,ev,val,CFG,COST,RISK),prediction_hash.hexdigest()
    model,bias=fit_once();second,b2=fit_once()
    metrics,pred_hash=replay(model,bias)
    second_metrics,second_hash=replay(second,b2)
    if metrics!=second_metrics or pred_hash!=second_hash or bias!=b2:
        raise RuntimeError("Independent deterministic fits disagree; no alerts")
    serialized=model.model_to_string()
    restored=lgb.Booster(model_str=serialized)
    if restored.num_feature()!=36 or replay(restored,bias)!=(metrics,pred_hash):
        raise RuntimeError("Serialized model replay mismatch; no alerts")
    print("R9_REPEATABILITY_OK",pred_hash,flush=True)
    print("R9_REBUILT_REFERENCE",json.dumps(metrics),flush=True)
    print("R9_ORIGINAL_MATCH",all(metrics[k]==v for k,v in ORIGINAL_REFERENCE.items()),flush=True)
    # A pass verifies reproducibility and serialization, NOT trading performance.
    # No holdout was evaluated, no performance claim or real-trade authorization.
    put(MODEL,dict(version=VERSION,bias=bias,booster=serialized,sha256=digest(serialized),
                   reference=metrics,original_reference=ORIGINAL_REFERENCE,
                   training_sha256=fingerprint.hexdigest(),prediction_sha256=pred_hash,
                   verification="two deterministic fits and serialized replay identical"))
    return restored,bias

def load_model():
    if not MODEL.exists():return train()
    x=json.loads(MODEL.read_text())
    if x["version"]!=VERSION or x.get("sha256")!=digest(x["booster"]) or x.get("verification")!="two deterministic fits and serialized replay identical":
        raise RuntimeError("Unexpected frozen model")
    model=lgb.Booster(model_str=x["booster"])
    if model.num_feature()!=36 or not math.isfinite(float(x["bias"])):
        raise RuntimeError("Invalid frozen model schema")
    return model,float(x["bias"])


def candles(s,tf,now):
    step={"1m":60,"5m":300,"15m":900}[tf]
    raw=api("candles",category="USDT-FUTURES",symbol=s,interval=tf,limit=1000)
    rows=sorted({int(r[0])//1000:(int(r[0])//1000,*map(float,r[1:6])) for r in raw}.values())
    rows=[r for r in rows if r[0]+step<=now]
    if not rows or not contiguous(rows,step) or any(not all(math.isfinite(x) for x in r) or min(r[1:5])<=0 or r[5]<0 for r in rows):
        raise RuntimeError("Invalid closed candles")
    return rows

def context(s,t):
    oi={int(r["timestamp"])//1000:float(r["openInterest"]) for r in api("open-interest-history",symbol=s,period="5m")["list"]}
    ratio={int(r["ts"])//1000:float(r["longShortRatio"]) for r in api("futures-long-short",symbol=s,period="5m")}
    taker={int(r["ts"])//1000:float(r["buyVolume"])/float(r["sellVolume"]) for r in api("futures-active-buy-sell",symbol=s,period="5m") if float(r["sellVolume"])>0}
    funding=api("history-fund-rate",category="USDT-FUTURES",symbol=s,limit=10)["resultList"]
    rates=sorted((int(r["fundingRateTimestamp"])//1000,float(r["fundingRate"])) for r in funding if int(r["fundingRateTimestamp"])//1000<=t)
    if not rates or t-rates[-1][0]>86400:raise RuntimeError("Funding stale")
    v=(oi[t],oi[t-900],oi[t-3600],ratio[t],taker[t])
    if not all(math.isfinite(x) and x>0 for x in v) or not math.isfinite(rates[-1][1]):raise RuntimeError("Invalid derivatives")
    return v[0]/v[1]-1,v[0]/v[2]-1,v[3],v[4],rates[-1][1]

def market_features(s,now):
    rows=candles(s,"15m",now)
    if len(rows)<900 or now-rows[-1][0]-STEP>720:raise RuntimeError("Insufficient/stale 15m data")
    t=rows[-1][0];f=features(rows)[-1];h1=higher(rows,3600)[-1];h4=higher(rows,14400)[-1]
    ctx=context(s,t+STEP-600)
    five={r[0]:r[1:] for r in candles(s,"5m",now)}
    a,b,c=(five[t+k*300] for k in range(3))
    micro=(math.log(c[3]/b[3]),math.log(c[3]/a[0]),(c[3]-c[0])/c[0],c[4]/max(a[4]+b[4]+c[4],1e-12))
    oi,oi1,ratio,taker,fund=ctx
    adx,z,r,atr,vwap,r14,zp,rp,r14p,e50,e200,o,h,l,p,v,hi,lo,prev=f
    scores=[]
    for d in (1,-1):
        x=vector(f,h1,h4,ctx,d,s)
        if x is None:continue
        x += [100*d*micro[0],100*d*micro[1],100*d*micro[2],micro[3],
              max(0.,lo-l)/atr if d==1 else max(0.,h-hi)/atr,d*math.log(ratio)*oi1*100,
              d*(p-prev)/atr*oi*100,math.sin(2*math.pi*(t%86400)/86400),math.cos(2*math.pi*(t%86400)/86400)]
        if len(x)==36 and all(math.isfinite(q) for q in x):scores.append((d,x))
    if len(scores)!=2:raise RuntimeError("Feature mismatch")
    return t,p,atr,scores

def state():
    return json.loads(STATE.read_text()) if STATE.exists() else dict(balance=CAPITAL,position=None,seen={},trades=[],outbox=[],started=False)

def emit(st,msg):
    st["outbox"].append("MiND-Shot | RUNDE 9 | BITGET PAPER (experimentell)\n"+msg)
    put(STATE,st)
    print(msg,flush=True)

def stats(st):
    n=len(st["trades"]);w=sum(t["net"]>0 for t in st["trades"])
    return f"Paper: {w}/{n} Gewinne, Saldo {st['balance']:.2f} EUR-equivalent"

def levels(entry,atr,d,balance):
    dist=SL*atr/entry;liq=1/LEV-MM
    if not .0005<=dist<liq-BUFFER:return None
    risk=dist+COST;target=RR*risk+COST
    size=min(balance*RISK/risk,min(balance,CAPITAL)/(1/LEV+COST))
    return dict(entry=entry,sl=entry*(1-d*dist),tp=entry*(1+d*target),lp=entry*(1-d*liq),notional=size,risk=size*risk)

def update(st,now):
    p=st["position"];d=p["side"]
    pending=[r for r in candles(p["symbol"],"1m",now) if r[0]>=p["next"]]
    if not pending:return
    if pending[0][0]!=p["next"]:raise RuntimeError("Paper position frozen: missing minute bars")
    for ts,o,h,l,c,v in pending:
        if p["entry"] is None:
            lv=levels(o,p["atr"],d,st["balance"])
            if lv is None:
                st["position"]=None;emit(st,"PAPER CANCEL: Stop zu nah an Liquidationsgrenze.");return
            p.update(lv,started=ts)
            emit(st,f"PAPER FILLED | {p['symbol']} {'LONG' if d==1 else 'SHORT'}\nEntry {o:.2f} | TP {p['tp']:.2f} | SL {p['sl']:.2f}\n50x simuliert | Margin {p['notional']/LEV:.2f} | Risiko {p['risk']:.2f} EUR-equivalent | Netto-Ziel 3R")
        ret=None;reason=None
        if (d==1 and l<=p["lp"]) or (d==-1 and h>=p["lp"]):ret=-1/LEV-COST;reason="LIQ_PROXY"
        elif (d==1 and l<=p["sl"]) or (d==-1 and h>=p["sl"]):ret=d*((min(o,p["sl"]) if d==1 else max(o,p["sl"]))-p["entry"])/p["entry"]-COST;reason="SL"
        elif (d==1 and h>=p["tp"]) or (d==-1 and l<=p["tp"]):ret=d*(p["tp"]-p["entry"])/p["entry"]-COST;reason="TP"
        elif ts+60>=p["started"]+HOLD*STEP:ret=d*(c-p["entry"])/p["entry"]-COST;reason="TIME"
        p["next"]=ts+60
        if reason:
            net=p["notional"]*ret;st["balance"]+=net
            st["trades"].append(dict(symbol=p["symbol"],side=d,reason=reason,closed=ts+60,net=net))
            st["position"]=None;emit(st,f"PAPER EXIT | {p['symbol']} | {reason}\nNetto {net:+.2f}\n{stats(st)}");return
        put(STATE,st)

def poll(model,bias):
    st=state();now=int(time.time())
    if st["position"]:update(st,now);return
    if st["balance"]<=0 or sum(t["net"] for t in st["trades"] if t["closed"]//86400==now//86400)<=-CAPITAL*.03:return
    if not st["started"]:
        st["started"]=True
        ref=json.loads(MODEL.read_text())["reference"]
        emit(st,f"Verifizierter Modell-Replay: {ref['wins']}/{ref['n']} Gewinne, {ref['win']:.2f}%, Netto {ref['net']:+.2f} EUR-equivalent. Historische Auswahl, kein unabhängiger Test.")
        emit(st,"Runde 9 bereit: BTC/ETH 15m, 50x simuliert, Netto-CRV 1:3, max. 2h, 1% Risiko. Neues reproduzierbares Modell, gleiche Strategieparameter. Keine unabhängige Bestätigung. Bitget-Transfer ungetestet. Keine echten Trades.")
    for s in ASSETS:
        if any(t["symbol"]==s and t["reason"] in ("SL","LIQ_PROXY") and now-t["closed"]<4500 for t in st["trades"]):continue
        try:
            t,ref,atr,xx=market_features(s,now)
            if st["seen"].get(s)==t:continue
            pp=model.predict(np.asarray([x for d,x in xx],dtype=np.float32),num_threads=1)+bias
            score,d=max((float(p),d) for (d,x),p in zip(xx,pp))
            st["seen"][s]=t;put(STATE,st)
            print("R9_SCORE",s,d,round(score,4),flush=True)
            lv=levels(ref,atr,d,st["balance"])
            if score<0 or lv is None:continue
            st["position"]=dict(symbol=s,side=d,atr=atr,score=score,entry=None,next=(int(time.time())//60+1)*60)
            emit(st,f"PAPER IDEA | {s} {'LONG' if d==1 else 'SHORT'}\nReferenz {ref:.2f} | TP ca. {lv['tp']:.2f} | SL ca. {lv['sl']:.2f}\n50x simuliert | Netto-CRV 1:3 | Modellscore {score:+.3f} R (keine Trefferwahrscheinlichkeit)\nAusführung nächste volle Minute; keine echten Orders. Rekonstruiertes Modell, nicht unabhängig validiert.")
            return
        except Exception as e:print("R9_NO_SIGNAL",s,type(e).__name__,str(e),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--check",action="store_true");p.add_argument("--deliver",action="store_true");args=p.parse_args()
    if args.deliver:
        st=state()
        while st["outbox"]:
            if not notify(st["outbox"][0],"event",strategy="r9_bitget_paper"):
                raise RuntimeError("Telegram delivery failed; queued")
            st["outbox"].pop(0);put(STATE,st)
        print("R9_DELIVERY_DONE",flush=True);return
    model,bias=load_model()
    if args.check:
        for s in ASSETS:
            _,_,_,xx=market_features(s,int(time.time()))
            score=model.predict(np.asarray([x for d,x in xx],dtype=np.float32),num_threads=2)+bias
            print("R9_FEATURES_OK",s,len(xx[0][1]),list(map(float,score)),flush=True)
        return
    poll(model,bias)

if __name__=="__main__":main()
