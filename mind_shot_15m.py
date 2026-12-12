"""Experimental 15m perpetual paper signals. No exchange orders."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen, Request

from mind_shot.strategies import compute_series
from mind_shot.indicators import ema

ASSETS = ("BTCUSDT", "ETHUSDT")
STATE = Path("state/paper_15m.json")
CAPITAL = 1000.0  # EUR-equivalent virtual accounting, not converted exchange balance
RISK = .01
LEVERAGE = 10
COST = .0015  # estimated round-trip fees/slippage, excluding funding
STEP = 900
RR = 1.5

def api(endpoint, **params):
    url = "https://api.bitget.com/api/v3/market/" + endpoint + "?" + urlencode(params)
    with urlopen(Request(url, headers={"User-Agent": "MiND-Shot-15m/1.0"}), timeout=15) as response:
        obj = json.load(response)
    if obj.get("code") != "00000":
        raise RuntimeError("Bitget " + endpoint + ": " + str(obj.get("code")))
    return obj["data"]

def candles(symbol, interval="15m", limit=600):
    rows = api("candles", category="USDT-FUTURES", symbol=symbol, interval=interval, limit=limit)
    out = {}
    for r in rows:
        c = (int(r[0]) // 1000, *map(float, r[1:6]))
        if all(math.isfinite(x) for x in c) and c[0] > 0 and min(c[1:5]) > 0 and c[5] >= 0:
            out[c[0]] = c
    return sorted(out.values())

def closed(rows, step, now):
    return [c for c in rows if c[0] + step <= now]

def contiguous(rows, step):
    return all(b[0]-a[0] == step for a,b in zip(rows, rows[1:]))

def context(symbol, now):
    oi = api("open-interest-history", symbol=symbol, period="15m")["list"]
    oi = sorted((int(x["timestamp"])//1000, float(x["openInterest"])) for x in oi)
    oi = [x for x in oi if x[0] <= now]
    ratio = api("futures-long-short", symbol=symbol, period="15m")
    ratio = sorted((int(x["ts"])//1000, float(x["longShortRatio"])) for x in ratio)
    ratio = [x for x in ratio if x[0] <= now]
    fund = api("current-fund-rate", category="USDT-FUTURES", symbol=symbol)
    f = float(next(x["fundingRate"] for x in fund if x["symbol"] == symbol))
    if len(oi)<2 or not ratio or oi[-2][1]<=0 or oi[-1][0]-oi[-2][0]!=STEP or now-oi[-1][0]>1800 or now-ratio[-1][0]>1800:
        raise ValueError("Missing or stale derivatives history")
    delta = oi[-1][1]/oi[-2][1]-1
    r = ratio[-1][1]
    if not all(math.isfinite(x) for x in (delta, f, r)) or r<=0:
        raise ValueError("Invalid derivatives data")
    return {"oi":delta,"fund":f,"ratio":r}

def setup(rows, s, e50, e200, i):
    if i<220:
        return None
    a,z,r,atr,vwap = (s[k][i] for k in ("adx","vwap_z","rsi2","atr","vwap"))
    prevz, prevr = s["vwap_z"][i-1],s["rsi2"][i-1]
    if any(v is None or not math.isfinite(v) for v in (a,z,r,atr,vwap,prevz,prevr,e50[i],e200[i])) or atr<=0 or a>=25:
        return None
    p=rows[i][4]
    avg=sum(c[5] for c in rows[i-20:i])/20
    if avg<=0 or rows[i][5]<avg*.8:
        return None
    # Require exhaustion plus a reversal candle, not an extreme alone.
    long=(prevz<=-1.5 or prevr<=10) and z>prevz and r>prevr and p>rows[i][1]
    short=(prevz>=1.5 or prevr>=90) and z<prevz and r<prevr and p<rows[i][1]
    # Avoid strongly trending against the trade; neutral EMA spread is allowed.
    spread=(e50[i]-e200[i])/p
    if long and not short and spread>=-.005:
        side=1
    elif short and not long and spread<=.005:
        side=-1
    else:
        return None
    return {"side":side,"atr":atr,"adx":a,"z":z,"rsi":r,"vwap":vwap,"vol":rows[i][5]/avg,"ema50":e50[i],"ema200":e200[i]}

def indicators(rows):
    s=compute_series(rows)
    return s,ema(s["closes"],50),ema(s["closes"],200)

def derivative_gate(sig, ctx):
    d=sig["side"]
    # OI alone is not directional. Avoid rising OI with a crowded same-side trade.
    if d*ctx["fund"]>.0003:
        return False
    if ctx["oi"]>.005 and ((d==1 and ctx["ratio"]>1.5) or (d==-1 and ctx["ratio"]<.67)):
        return False
    return True

def position(sig, entry, balance, started):
    d=sig["side"]
    distance=1.5*sig["atr"]
    if balance<=0 or entry<=0 or distance/entry<.001 or distance/entry>.05:
        return None
    # Cost budget included in sizing; cap notional at 15% wallet margin x 10.
    notional=min(balance*RISK/(distance/entry+COST),balance*.15*LEVERAGE)
    return dict(side=d,entry=entry,sl=entry-d*distance,tp=entry+d*distance*RR,
                notional=notional,started=started,last=started-60,
                risk=notional*(distance/entry+COST))

def exit_on_bar(t, c):
    _,o,h,l,cl,_=c
    d=t["side"]
    # Conservative stop-first rule if both levels are reached within a candle.
    if (d==1 and l<=t["sl"]) or (d==-1 and h>=t["sl"]):
        return "SL",min(o,t["sl"]) if d==1 else max(o,t["sl"])
    if (d==1 and h>=t["tp"]) or (d==-1 and l<=t["tp"]):
        return "TP",t["tp"]
    if c[0]>=t["started"]+12*STEP:
        return "TIME",cl
    return None

def pnl(t, price):
    return t["notional"]*(t["side"]*(price-t["entry"])/t["entry"]-COST)

def stats(trades):
    n=len(trades)
    wins=sum(t["pnl"]>0 for t in trades)
    return f"{n} closed | win rate {100*wins/n:.1f}%" if n else "0 closed | win rate unavailable"

def notify(text, kind, **fields):
    # Existing credentials, no secret values logged or committed.
    webhook=os.getenv("WEBHOOK_URL","").strip()
    token=os.getenv("TG_TOKEN","").strip()
    chat=os.getenv("TG_CHAT_ID","").strip()
    if not webhook and not (token and chat):
        print(text)
        return True
    payload={"type":kind,"tf":"15m","text":text,**fields} if webhook else {"chat_id":chat,"text":text}
    url=webhook or "https://api.telegram.org/bot"+token+"/sendMessage"
    try:
        req=Request(url,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
        with urlopen(req,timeout=15) as response:
            result=json.load(response) if not webhook else None
            return 200<=response.status<300 and (webhook or result.get("ok",False))
    except Exception:
        print("Notification failed (credentials not logged)")
        return False

def load():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"balance":CAPITAL,"open":{},"trades":[],"seen":{},"outbox":[]}

def save(state):
    STATE.parent.mkdir(exist_ok=True)
    tmp=STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state,indent=2,allow_nan=False))
    tmp.replace(STATE)

def flush(state):
    while state["outbox"]:
        event=state["outbox"][0]
        if not notify(**event):
            break
        state["outbox"].pop(0)
        save(state)

def poll():
    state=load()
    now=int(time.time())
    flush(state)
    for symbol in ASSETS:
        try:
            rows=closed(candles(symbol),STEP,now)
            if len(rows)<250 or not contiguous(rows,STEP) or now-(rows[-1][0]+STEP)>180:
                print(symbol,"no fresh continuous 15m data")
                # Existing positions are still checked below using 1m candles.
                fresh=False
            else:
                fresh=True
            t=state["open"].get(symbol)
            if t:
                minute=closed(candles(symbol,"1m",1000),60,now)
                pending=[c for c in minute if c[0]>t["last"]]
                if pending and (pending[0][0]!=t["last"]+60 or not contiguous(pending,60)):
                    print(symbol,"missing exit data; position frozen for review")
                    continue
                for c in pending:
                    t["last"]=c[0]
                    result=exit_on_bar(t,c)
                    if result:
                        kind,price=result
                        net=pnl(t,price)
                        state["balance"]+=net
                        state["trades"].append({**t,"symbol":symbol,"exit":price,"reason":kind,"pnl":net,"closed":c[0]})
                        del state["open"][symbol]
                        msg=f"MiND-Shot 15M PAPER | {kind} | {symbol}\nExit {price:.2f} | Net {net:+.2f} EUR-equivalent\n{stats(state['trades'])}"
                        state["outbox"].append(dict(text=msg,kind="event",asset=symbol[:-4],event=kind,price=price,pnl_usd=None))
                        break
                save(state)
                flush(state)
                # No immediate re-entry on a closing poll.
                continue
            if not fresh or state["open"] or state["seen"].get(symbol)==rows[-1][0]:
                continue
            today=datetime.fromtimestamp(now,timezone.utc).date()
            daily=sum(x["pnl"] for x in state["trades"] if datetime.fromtimestamp(x["closed"],timezone.utc).date()==today)
            if daily<=-CAPITAL*.03:
                continue
            recent=[x for x in state["trades"] if x["symbol"]==symbol and x["reason"]=="SL"]
            if recent and now-recent[-1]["closed"]<3600:
                continue
            sig=setup(rows,*indicators(rows),len(rows)-1)
            if not sig:
                state["seen"][symbol]=rows[-1][0]
                save(state)
                continue
            ctx=context(symbol,now)
            if not derivative_gate(sig,ctx):
                state["seen"][symbol]=rows[-1][0]
                save(state)
                continue
            # Quote at poll time; paper tracking starts next full minute to
            # avoid using pre-entry high/low. No fabricated next-open fill.
            quote=candles(symbol,"1m",5)
            quote_now=int(time.time())
            if not quote or quote_now-quote[-1][0]>90:
                continue
            t=position(sig,quote[-1][4],state["balance"],(quote_now//60+1)*60)
            state["seen"][symbol]=rows[-1][0]
            if t:
                state["open"][symbol]=t
                side="LONG" if t["side"]==1 else "SHORT"
                msg=(f"MiND-Shot 15M PAPER | {side} | {symbol}\n"
                     f"Entry {t['entry']:.2f} | SL {t['sl']:.2f} | TP {t['tp']:.2f}\n"
                     f"Estimated risk {t['risk']:.2f} EUR-equivalent | Notional {t['notional']:.2f} | 10x sizing\n"
                     f"ADX {sig['adx']:.1f} | VWAP z {sig['z']:.2f} | RSI2 {sig['rsi']:.1f} | Volume {sig['vol']:.2f}x\n"
                     f"EMA50 {sig['ema50']:.2f} | EMA200 {sig['ema200']:.2f}\n"
                     f"OI 15m {ctx['oi']:+.2%} | Funding {ctx['fund']:+.4%} | L/S {ctx['ratio']:.2f}\n"
                     f"{stats(state['trades'])} | No validated ML odds.")
                state["outbox"].append(dict(text=msg,kind="entry",asset=symbol[:-4],side=side,entry=t["entry"],sl=t["sl"],tp=t["tp"],strategy="15m_experimental"))
            save(state)
            flush(state)
        except Exception as exc:
            print(symbol,"poll failed:",type(exc).__name__)
            # Fail closed on missing market inputs; never substitute zero.
    save(state)

def backtest(symbol, rows):
    # Price-only baseline: derivatives are deliberately NOT inferred from today.
    if len(rows)<250 or not contiguous(rows,STEP):
        raise ValueError("Insufficient continuous history")
    s,e50,e200=indicators(rows)
    balance=CAPITAL
    trades=[]
    t=None
    for i in range(221,len(rows)):
        c=rows[i]
        if t is None:
            sig=setup(rows,s,e50,e200,i-1)
            if sig:
                t=position(sig,c[1],balance,c[0])
        if t:
            outcome=exit_on_bar(t,c)
            if outcome:
                reason,price=outcome
                net=pnl(t,price)
                balance+=net
                trades.append({"pnl":net,"reason":reason})
                t=None
    print(symbol,"PRICE-ONLY baseline (not full live strategy)",stats(trades),
          f"closed P&L {balance-CAPITAL:+.2f} EUR-equivalent; open trade excluded={t is not None}")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--backtest",action="store_true")
    parser.add_argument("--test-alert",action="store_true")
    args=parser.parse_args()
    if args.test_alert:
        if not notify("MiND-Shot 15M PAPER test only — no trade","test"):
            raise SystemExit(1)
    elif args.backtest:
        for symbol in ASSETS:
            backtest(symbol,closed(candles(symbol,limit=1000),STEP,int(time.time())))
    else:
        poll()

if __name__=="__main__":
    main()
