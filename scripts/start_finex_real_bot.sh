#!/usr/bin/env bash
set -euo pipefail

cd /Users/apple/Desktop/bot-trading
source .venv/bin/activate
export PYTHONPATH=/Users/apple/Desktop/bot-trading

TF="${1:-H1}"                  # H1 (default, OOS terbaik) atau M15
PROFIT_TARGET="${2:-0.50}"     # Target profit USD sebelum auto-close & stop
MIN_CONF="${3:-0.38}"          # Ambang keyakinan ML
RISK_PCT="${4:-0.20}"          # Risiko per trade (untuk modal ~$10 agar >= 0.01 lot)

if [[ "$TF" == "M15" ]]; then
  TF_SECONDS=900
  HTF_RULE="1h"
  MODEL_PATH="models/eurusd_finex_m15_dual.pkl"
else
  TF_SECONDS=3600
  HTF_RULE="4h"
  MODEL_PATH="models/eurusd_finex_h1_dual.pkl"
fi

echo "1) Mengecek koneksi Finex Real (92095119)..."
open-mt5-preflight --host 127.0.0.1 --port 18812 --wait-seconds 10 --symbols EURUSD

echo "2) Menyalakan bot dengan caffeinate -dims (anti-sleep), target profit=\$${PROFIT_TARGET}..."
exec caffeinate -dims python scripts/run_mt5_bot.py \
  --mode live \
  --adapter gateway \
  --host 127.0.0.1 \
  --port 18812 \
  --symbol EURUSD \
  --tf-seconds "$TF_SECONDS" \
  --tf-label "$TF" \
  --htf-rule "$HTF_RULE" \
  --model-path "$MODEL_PATH" \
  --min-conf "$MIN_CONF" \
  --risk-pct "$RISK_PCT" \
  --max-spread 1.5 \
  --profit-target-usd "$PROFIT_TARGET"
