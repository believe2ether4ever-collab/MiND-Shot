# MiND-Shot ML 65.22 — paper only

Windows: download the branch ZIP, extract it, install Python 3.11+ if necessary, double-click START_ML6522.bat. No pip dependencies. The first run downloads historical Binance archives, reconstructs the original model and checks the exact reference results before saving the model. Subsequent runs reuse the frozen model. Stop with Ctrl+C. Keep the computer on while monitoring. Do not run two instances simultaneously.

Reference: 30/46 wins, 65.22% on the 20-day strategy-selection window; +19.33 EUR-equivalent on 1000, PF 1.157, drawdown 3.09%. Not an independent holdout result. No guarantees. Settings: regularization .02, threshold .55, stop 2.5 ATR, one TP at 1R, maximum holding 16 15-minute bars, BTC and ETH combined, 1% planned risk with 1.5x notional cap; estimated round-trip friction .17% including funding reserve. Stops can slip beyond planned risk. No TP2 or entry-zone strategy is included: those were different experiments.

Live paper mode uses Binance public market data, no exchange account or order keys. It matches the archived feature definitions as closely as possible, but API data availability and semantics must still be verified, and future minute-open paper entries differ from the historical next-15m-open fill. If Binance access is unavailable, the bot fails closed rather than replacing missing inputs. Local state is stored in state/ml6522_paper.json and model in state/ml6522_frozen.json.

Optional Telegram alerts: open PowerShell in this folder, set $env:PAPER_TG_TOKEN and $env:PAPER_TG_CHAT_ID to your own private paper bot credentials, then run py -3 mind_shot_ml6522_paper.py --telegram. Never share credentials or commit them. Telegram is disabled by default. This is separate from the existing 4H bot.

Commands:
- py -3 mind_shot_ml6522_paper.py --train : reproduce the reference and rebuild frozen model, no signals.
- py -3 mind_shot_ml6522_paper.py --once : one paper poll (may train on first run).
- py -3 mind_shot_ml6522_paper.py : continuously poll public data and simulate trades.

No real trades. No changes to main. No guaranteed 65.22% future win rate.
