#!/usr/bin/env bash
set -euo pipefail
cd /Users/apple/Desktop/bot-trading
PYTHONPATH=/Users/apple/Desktop/bot-trading exec /Users/apple/Desktop/bot-trading/.venv/bin/python /Users/apple/Desktop/bot-trading/scripts/run_mt5_bot.py \
  --mode live \
  --adapter gateway \
  --host 127.0.0.1 \
  --port 18812 \
  --symbol EURUSD \
  --tf-seconds 600 \
  --tf-label M10 \
  --htf-rule 1h,4h \
  --model-path /Users/apple/Desktop/bot-trading/models/eurusd_utc_m10_fx_dual.pkl \
  --signal-mode auto \
  --min-conf 0.35 \
  --min-expected-r 0.0 \
  --daily-loss-pct 0.05 \
  --session-start-utc 7 \
  --session-end-utc 20 \
  --fixed-lot 0.01 \
  --max-risk-usd 0.60 \
  --sl-atr 1.0 \
  --tp-atr 2.0 \
  --max-hold-bars 12 \
  --warmup-bars 1000 \
  --max-spread 1.5 \
  --per-trade-tp-usd 0.10 \
  --keep-awake \
  --auto-reconnect \
  --log-file /Users/apple/Desktop/bot-trading/logs/mt5_live.log
