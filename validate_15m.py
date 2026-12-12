"""Read-only historical validation. No Telegram, no state writes, no orders."""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone

from mind_shot_15m import (
    ASSETS, CAPITAL, COST, STEP, api, closed, candles, context,
    contiguous, derivative_gate, indicators, setup, position, exit_on_bar, pnl,
)

DAYS = 30
WARMUP = 250

def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()

def history(symbol, end, bars):
    start = end - bars * STEP
    result = {}
    cursor = end
    while cursor > start:
        # Official history endpoint allows only 100 candles per request.
        lower = max(start, cursor - 100 * STEP)
        for attempt in range(3):
            try:
                raw = api("history-candles", category="USDT-FUTURES",
                          symbol=symbol, interval="15m", limit=100,
                          startTime=lower*1000, endTime=cursor*1000)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        for r in raw:
            c = (int(r[0])//1000, *map(float,r[1:6]))
            if start <= c[0] < end and all(math.isfinite(v) for v in c) and min(c[1:5])>0 and c[5]>=0:
                result[c[0]] = c
        # Overlap one boundary candle: APIs may exclude start or end.
        cursor = lower + STEP if lower > start else start
        time.sleep(.12)
    rows = sorted(result.values())
    if len(rows) != bars or not contiguous(rows, STEP) or rows[0][0]!=start or rows[-1][0]!=end-STEP:
        missing = [iso(t) for t in range(start,end,STEP) if t not in result]
        raise RuntimeError(f"{symbol}: {len(rows)}/{bars} candles, missing {missing[:5]}")
    return rows

def simulate(series, start, end):
    balance = CAPITAL
    peak = balance
    drawdown = 0.0
    opened = None
    trades = []
    last_sl = {}
    daily = {}
    for i in range(WARMUP, len(next(iter(series.values()))[0])):
        sample=next(iter(series.values()))[0][i]
        t=sample[0]
        if not start<=t<end:
            continue
        if opened is not None:
            symbol, trade=opened
            row=series[symbol][0][i]
            result=exit_on_bar(trade,row)
            if result:
                reason, price=result
                net=pnl(trade,price)
                balance+=net
                peak=max(peak,balance)
                drawdown=max(drawdown,(peak-balance)/peak)
                day=t//86400
                daily[day]=daily.get(day,0)+net
                if reason=="SL":
                    last_sl[symbol]=t
                trades.append({"symbol":symbol,"side":trade["side"],"pnl":net,"reason":reason})
                opened=None
            continue
        if daily.get(t//86400,0)<=-CAPITAL*.03:
            continue
        for symbol,(rows,s,e50,e200) in series.items():
            if t-last_sl.get(symbol,-9999999999)<3600:
                continue
            sig=setup(rows,s,e50,e200,i-1)
            if sig is None:
                continue
            trade=position(sig,rows[i][1],balance,t)
            if trade is None:
                continue
            opened=(symbol,trade)
            result=exit_on_bar(trade,rows[i])
            if result:
                reason,price=result
                net=pnl(trade,price)
                balance+=net
                peak=max(peak,balance)
                drawdown=max(drawdown,(peak-balance)/peak)
                daily[t//86400]=daily.get(t//86400,0)+net
                if reason=="SL":
                    last_sl[symbol]=t
                trades.append({"symbol":symbol,"side":trade["side"],"pnl":net,"reason":reason})
                opened=None
            break
    profits=sum(x["pnl"] for x in trades if x["pnl"]>0)
    losses=-sum(x["pnl"] for x in trades if x["pnl"]<0)
    wins=sum(x["pnl"]>0 for x in trades)
    # Mark open trade to market and reserve estimated exit cost.
    unrealized=0.0
    if opened:
        symbol,trade=opened
        last=next(c for c in reversed(series[symbol][0]) if c[0]<end)
        unrealized=pnl(trade,last[4])
    return {"start":iso(start),"end":iso(end),"trades":len(trades),"wins":wins,
            "win_rate_pct":round(100*wins/len(trades),2) if trades else None,
            "longs":sum(x["side"]==1 for x in trades),"shorts":sum(x["side"]==-1 for x in trades),
            "net_closed":round(balance-CAPITAL,2),"net_marked":round(balance-CAPITAL+unrealized,2),
            "profit_factor":round(profits/losses,3) if losses else None,
            "closed_equity_drawdown_pct":round(drawdown*100,2),"open_at_end":bool(opened)}

def main():
    now=int(time.time())
    end=now//STEP*STEP
    start=end-DAYS*86400
    series={}
    for symbol in ASSETS:
        rows=history(symbol,end,DAYS*96+WARMUP)
        series[symbol]=(rows,*indicators(rows))
        print(f"{symbol}: {len(rows)} verified candles",flush=True)
    results={"note":"PRICE-ONLY baseline; no historical derivatives gate, funding payments or validated ML; 0.15% estimated round-trip friction; idealized next-open fills, stop first; not the live implementation.","results":{}}
    for label,selected in [(s,{s:series[s]}) for s in ASSETS]+[("combined",series)]:
        results["results"][label]=simulate(selected,start,end)
    print(json.dumps(results,indent=2),flush=True)
    # Live endpoint smoke test, deliberately no signal or secret use.
    for symbol in ASSETS:
        time.sleep(1.2)
        r=closed(candles(symbol),STEP,int(time.time()))
        assert len(r)>=250 and contiguous(r,STEP)
        ctx=context(symbol,int(time.time()))
        print(symbol,"live endpoint smoke OK",json.dumps(ctx),flush=True)

if __name__=="__main__":
    main()
